"""Stereo-fused SpatialSoftmax Action-Chunking / Flow-Matching policy with optional Residual RL head.

Pure PyTorch inference/training module; never touches ROS, robot SDK, or hardware.
Input contract is 100% compatible with existing multirate native packets (`omi-a-multirate-bc-v1`),
while strictly forbidding causal-confusion channels (`previous_action_a`, `twist_a`, `tracking_error_a`).
"""
from collections import deque
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..networks import ResNet18
from ..timing import check_host_timing
from . import PERIOD_NS, SCHEMA, STATE_DIM, WINDOW

ARCHITECTURE = 'stereo_spatial_v1'
WRENCH_COLS = (0, 1, 2, 3, 4, 5, 24)  # wrench_a (6) + force_trusted (1)
DEFAULT_FRAME_OFFSETS = (-4, -2, 0)
DEFAULT_CHUNK_K = 6
DEFAULT_RESIDUAL_SCALE = (0.15, 0.15, 0.025, 0.18, 0.18, 0.12)


def augment_stereo_consistent(rgb_float: torch.Tensor, pad: int = 4,
                              wrist_pad_xy: tuple[int, int] | None = None) -> torch.Tensor:
    """Apply stereo-consistent random shift & brightness/contrast jitter on GPU.

    rgb_float: (B, F, 3, 3, H, W) in [0, 1], view order [wrist, head_left, head_right].
    - Wrist (view 0) receives its own spatial shift (optionally wider vertical shift via
      `wrist_pad_xy=(px, py)` to generalize across low/high grasp heights `T_E_A_z`) across all frames F.
    - Head stereo (views 1 & 2) share the EXACT SAME (dx, dy) shift and photometry
      so pixel-level binocular disparity (3D depth) is strictly preserved.
    """
    B, nF, V, C, H, W = rgb_float.shape
    if V != 3:
        raise ValueError('expected 3 camera views [wrist, head_left, head_right]')
    out = []
    for grp in ([0], [1, 2]):
        nv = len(grp)
        sub = rgb_float[:, :, grp]
        x = sub.reshape(B, nF * nv * C, H, W)
        if grp == [0] and wrist_pad_xy is not None:
            pad_x, pad_y = int(wrist_pad_xy[0]), int(wrist_pad_xy[1])
        else:
            pad_x, pad_y = int(pad), int(pad)
        if pad_x > 0 or pad_y > 0:
            x = F.pad(x, (pad_x, pad_x, pad_y, pad_y), mode='replicate')
            eps_y = torch.randint(0, 2 * pad_y + 1, (B,), device=x.device) if pad_y > 0 else torch.zeros(B, dtype=torch.long, device=x.device)
            eps_x = torch.randint(0, 2 * pad_x + 1, (B,), device=x.device) if pad_x > 0 else torch.zeros(B, dtype=torch.long, device=x.device)
            Hp, Wp = H + 2 * pad_y, W + 2 * pad_x
            base_y = torch.arange(H, device=x.device).view(1, H, 1) + eps_y.view(-1, 1, 1)
            base_x = torch.arange(W, device=x.device).view(1, 1, W) + eps_x.view(-1, 1, 1)
            grid_y = (base_y.float() / max(Hp - 1, 1)) * 2.0 - 1.0
            grid_x = (base_x.float() / max(Wp - 1, 1)) * 2.0 - 1.0
            grid = torch.stack([grid_x.expand(-1, H, W), grid_y.expand(-1, H, W)], dim=-1)
            x = F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=True)
        x = x.reshape(B, nF, nv, C, H, W)
        bright = 1.0 + (torch.rand(B, 1, 1, 1, 1, 1, device=x.device) - 0.5) * 0.25
        contrast = 1.0 + (torch.rand(B, 1, 1, 1, 1, 1, device=x.device) - 0.5) * 0.25
        mean = x.mean(dim=(-1, -2), keepdim=True)
        x = (((x - mean) * contrast + mean) * bright).clamp(0.0, 1.0)
        out.append(x)
    return torch.cat(out, dim=2)


class SpatialSoftmax(nn.Module):
    """Differentiable subpixel 2D keypoint coordinate extractor."""

    def __init__(self, height: int, width: int, num_channels: int, temperature: float = 1.0):
        super().__init__()
        pos_x, pos_y = np.meshgrid(
            np.linspace(-1.0, 1.0, width),
            np.linspace(-1.0, 1.0, height),
        )
        self.register_buffer('pos_x', torch.from_numpy(pos_x.reshape(-1)).float())
        self.register_buffer('pos_y', torch.from_numpy(pos_y.reshape(-1)).float())
        self.log_temp = nn.Parameter(torch.full((num_channels, 1), math.log(temperature)))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        N, C, H, W = feat.shape
        flat = feat.reshape(N, C, H * W)
        temp = self.log_temp.exp().clamp(0.05, 10.0)
        attn = F.softmax(flat / temp, dim=-1)
        ex = (attn * self.pos_x).sum(dim=-1)
        ey = (attn * self.pos_y).sum(dim=-1)
        return torch.cat([ex, ey], dim=-1)


class SpatialResNet18Encoder(nn.Module):
    """ResNet-18 truncated at layer3 (8x8) + layer2 skip (16x16) + multi-scale SpatialSoftmax.

    Supports in_ch=3 (monocular wrist) or in_ch=6 (early-fused binocular stereo [left, right]).
    BatchNorm layers stay strictly in eval mode with frozen affine/running stats to prevent
    train-vs-test covariate shift across grasps.
    """

    def __init__(self, in_ch: int = 3, out_kp: int = 64, out_dim: int = 192, backbone_path=None):
        super().__init__()
        r = ResNet18()
        if backbone_path is not None:
            w = torch.load(backbone_path, map_location='cpu', weights_only=True)
            r.load_state_dict({k: v for k, v in w.items() if not k.startswith('fc.')}, strict=True)
        if in_ch == 3:
            self.conv1 = r.conv1
        elif in_ch == 6:
            c1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
            with torch.no_grad():
                c1.weight[:, :3] = 0.5 * r.conv1.weight
                c1.weight[:, 3:] = 0.5 * r.conv1.weight
            self.conv1 = c1
        else:
            raise ValueError(f'unsupported in_ch={in_ch}')
        self.bn1, self.relu, self.maxpool = r.bn1, r.relu, r.maxpool
        self.layer1, self.layer2, self.layer3 = r.layer1, r.layer2, r.layer3
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
        self.skip2 = nn.Sequential(nn.Conv2d(128, 48, 1), nn.SiLU())
        self.ss2 = SpatialSoftmax(16, 16, 48)
        self.conv3 = nn.Sequential(nn.Conv2d(256, out_kp, 1), nn.SiLU())
        self.ss3 = SpatialSoftmax(8, 8, out_kp)
        self.pool3 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(out_kp, 48), nn.SiLU())
        self.proj = nn.Sequential(
            nn.Linear(48 * 2 + out_kp * 2 + 48, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        kp2 = self.ss2(self.skip2(f2))
        c3 = self.conv3(f3)
        kp3 = self.ss3(c3)
        ap3 = self.pool3(c3)
        return self.proj(torch.cat([kp2, kp3, ap3], dim=-1))


class ResidualActorHead(nn.Module):
    """Bounded stochastic/deterministic 6-DoF residual head for Phase 2 online HIL-RL.

    Input: [frozen_latent (256), base_action (6)] -> delta_a in [-residual_scale, +residual_scale].
    Zero-initialized mean layer guarantees exact identity with base policy at update=0.
    """

    def __init__(self, latent_dim: int = 256, hidden_dim: int = 256,
                 residual_scale=DEFAULT_RESIDUAL_SCALE, log_std_min: float = -5.0, log_std_max: float = -1.0):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.body = nn.Sequential(
            nn.Linear(self.latent_dim + 6, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.mean = nn.Linear(self.hidden_dim, 6)
        self.log_std = nn.Linear(self.hidden_dim, 6)
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, min(-2.5, self.log_std_max))
        self.register_buffer('residual_scale', torch.tensor(residual_scale, dtype=torch.float32))

    def distribution(self, latent: torch.Tensor, base_action: torch.Tensor):
        h = self.body(torch.cat([latent, base_action], dim=-1))
        mean = self.mean(h)
        log_std = self.log_std(h).clamp(self.log_std_min, self.log_std_max)
        return torch.distributions.Normal(mean, log_std.exp())

    def forward(self, latent: torch.Tensor, base_action: torch.Tensor, *, deterministic: bool = True):
        dist = self.distribution(latent, base_action)
        if deterministic:
            raw = torch.tanh(dist.loc)
            return raw * self.residual_scale, None
        u = dist.rsample()
        raw = torch.tanh(u)
        logp_per_dim = dist.log_prob(u) - 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        active = (self.residual_scale > 0).to(logp_per_dim.dtype)
        logp = (logp_per_dim * active).sum(dim=-1, keepdim=True)
        return raw * self.residual_scale, logp


class FiLMResBlock(nn.Module):
    """Residual block modulated by [latent, time_emb] via FiLM scale/shift/gate."""

    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.cond_proj = nn.Linear(cond_dim, hidden_dim * 3)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        nn.init.zeros_(self.cond_proj.weight)
        nn.init.zeros_(self.cond_proj.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift, gate = self.cond_proj(cond).chunk(3, dim=-1)
        mod = self.norm(h) * (1.0 + scale) + shift
        return h + torch.sigmoid(gate) * self.ffn(mod)


class FiLMResFlowNet(nn.Module):
    """3-block FiLM-conditioned Residual Flow velocity network for multi-modal contact switching."""

    def __init__(self, act_dim: int, cond_dim: int, hidden_dim: int = 256, n_blocks: int = 3):
        super().__init__()
        self.in_proj = nn.Linear(act_dim, hidden_dim)
        self.blocks = nn.ModuleList([FiLMResBlock(hidden_dim, cond_dim) for _ in range(n_blocks)])
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, act_dim),
        )

    def forward(self, x_t: torch.Tensor, cond_t: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x_t)
        for blk in self.blocks:
            h = blk(h, cond_t)
        return self.out_proj(h)


class ResChunkHead(nn.Module):
    """Expressive 2-block residual action-chunk regression head (zero-iteration fast CPU decoding)."""

    def __init__(self, latent_dim: int, out_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.b1 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.b2 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, out_dim), nn.Tanh())

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(latent)
        h = h + self.b1(h)
        h = h + self.b2(h)
        return self.out(h)


class StereoSpatialPolicy(nn.Module):
    """Multimodal early-fused stereo SpatialSoftmax policy (Chunk6 or Flow Matching + optional Residual)."""

    def __init__(self, *, head_type: str = 'chunk', chunk_k: int = DEFAULT_CHUNK_K,
                 frame_offsets=DEFAULT_FRAME_OFFSETS, backbone_path=None,
                 flow_hidden: int = 256, flow_steps: int = 10, flow_n_samples: int = 1,
                 fuse_type: str = 'mlp', flow_arch: str = 'mlp', flow_solver: str = 'euler',
                 with_residual: bool = False, residual_scale=DEFAULT_RESIDUAL_SCALE,
                 residual_hidden_dim: int = 256, residual_log_std_max: float = -1.2):
        super().__init__()
        if head_type not in ('chunk', 'flow'):
            raise ValueError(f'unsupported head_type={head_type}')
        if fuse_type not in ('mlp', 'gated'):
            raise ValueError(f'unsupported fuse_type={fuse_type}')
        if flow_arch not in ('mlp', 'film_res', 'res_chunk'):
            raise ValueError(f'unsupported flow_arch={flow_arch}')
        if flow_solver not in ('euler', 'heun'):
            raise ValueError(f'unsupported flow_solver={flow_solver}')
        self.head_type = head_type
        self.chunk_k = int(chunk_k)
        self.frame_offsets = tuple(int(o) for o in frame_offsets)
        self.n_frames = len(self.frame_offsets)
        self.flow_hidden = int(flow_hidden)
        self.flow_steps = int(flow_steps)
        self.flow_n_samples = int(flow_n_samples)
        self.fuse_type = fuse_type
        self.flow_arch = flow_arch
        self.flow_solver = flow_solver
        self.latent_dim = 256

        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer('s_mean', torch.zeros(len(WRENCH_COLS)))
        self.register_buffer('s_std', torch.ones(len(WRENCH_COLS)))
        self.register_buffer('t_mean', torch.zeros(2, 5))
        self.register_buffer('t_std', torch.ones(2, 5))

        self.wrist_enc = SpatialResNet18Encoder(in_ch=3, out_kp=64, out_dim=160, backbone_path=backbone_path)
        self.head_enc = SpatialResNet18Encoder(in_ch=6, out_kp=64, out_dim=224, backbone_path=backbone_path)
        self.vis_temp = nn.Sequential(
            nn.Linear(384 * self.n_frames, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.1),
        )

        # 100 Hz wrench_a (6) + force_trusted (1) with explicit causal masks -> 14 channels
        self.wrench_conv = nn.Sequential(
            nn.ConstantPad1d((2, 0), 0), nn.Conv1d(14, 32, 3), nn.SiLU(),
            nn.ConstantPad1d((2, 0), 0), nn.Conv1d(32, 32, 3), nn.SiLU(),
        )
        self.wrench_gru = nn.GRU(64, 64, batch_first=True)

        # Dual-finger tactile encoder (3 chronological subintervals, 2 fingers, 5 channels, 16x24)
        self.touch_cnn = nn.Sequential(
            nn.Conv2d(10, 16, 3, 2, 1), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 3)), nn.Flatten(),
            nn.Linear(192, 32), nn.LayerNorm(32), nn.SiLU(),
        )
        self.touch_gru = nn.GRU(32, 32, batch_first=True)

        self.fuse = nn.Sequential(
            nn.Linear(256 + 64 + 64, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(256, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.SiLU(),
        )
        if fuse_type == 'gated':
            self.ft_gate = nn.Sequential(
                nn.Linear(128, 128),
                nn.SiLU(),
                nn.Linear(128, self.latent_dim),
                nn.Sigmoid(),
            )
            self.ft_skip = nn.Sequential(
                nn.Linear(128, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, self.latent_dim),
            )
            self.fuse_out_ln = nn.LayerNorm(self.latent_dim)

        if head_type == 'chunk':
            if flow_arch == 'res_chunk':
                self.action_head = ResChunkHead(self.latent_dim, self.chunk_k * 6, hidden_dim=self.flow_hidden)
            else:
                self.action_head = nn.Sequential(
                    nn.Linear(self.latent_dim, 128),
                    nn.SiLU(),
                    nn.Linear(128, self.chunk_k * 6),
                    nn.Tanh(),
                )
        else:
            act_dim = self.chunk_k * 6
            self.time_mlp = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 64))
            if flow_arch == 'film_res':
                self.flow_net = FiLMResFlowNet(act_dim, self.latent_dim + 64, hidden_dim=self.flow_hidden, n_blocks=3)
            else:
                self.flow_net = nn.Sequential(
                    nn.Linear(act_dim + self.latent_dim + 64, self.flow_hidden), nn.LayerNorm(self.flow_hidden), nn.SiLU(),
                    nn.Linear(self.flow_hidden, self.flow_hidden), nn.LayerNorm(self.flow_hidden), nn.SiLU(),
                    nn.Linear(self.flow_hidden, self.flow_hidden), nn.LayerNorm(self.flow_hidden), nn.SiLU(),
                    nn.Linear(self.flow_hidden, act_dim),
                )

        self.residual_head = (
            ResidualActorHead(
                self.latent_dim, hidden_dim=residual_hidden_dim,
                residual_scale=residual_scale, log_std_max=residual_log_std_max,
            )
            if with_residual else None
        )

    def attach_residual(self, residual_scale=DEFAULT_RESIDUAL_SCALE, log_std_max: float = -1.0):
        self.residual_head = ResidualActorHead(
            self.latent_dim, residual_scale=residual_scale, log_std_max=log_std_max
        ).to(next(self.parameters()).device)
        return self.residual_head

    def encode_single_frame_vision(self, rgb_u8_single: torch.Tensor) -> torch.Tensor:
        """Encode a single tick of 3-view RGB: (N, 3, 3, 128, 128) uint8 -> (N, 384)."""
        if rgb_u8_single.dtype != torch.uint8 or rgb_u8_single.shape[1:] != (3, 3, 128, 128):
            raise ValueError('expected (N, 3, 3, 128, 128) uint8 wrist/head_left/head_right RGB')
        rgb = rgb_u8_single.float() / 255.0
        rgb_norm = (rgb - self.rgb_mean.unsqueeze(1)) / self.rgb_std.unsqueeze(1)
        N = rgb_norm.shape[0]
        w_in = rgb_norm[:, 0]
        s_in = rgb_norm[:, 1:].reshape(N, 6, 128, 128)
        return torch.cat([self.wrist_enc(w_in), self.head_enc(s_in)], dim=-1)

    def encode_wrench_tick(self, state_7: torch.Tensor, sm_7: torch.Tensor) -> torch.Tensor:
        """Encode per-tick 100 Hz wrench_a+force_trusted: (N, 10, 7) -> (N, 64)."""
        x = torch.where(sm_7, ((state_7 - self.s_mean) / self.s_std).clamp(-10.0, 10.0), 0.0)
        seq = torch.cat([x, sm_7.float()], dim=-1)
        h = self.wrench_conv(seq.transpose(1, 2)).transpose(1, 2)
        valid = sm_7.any(-1, keepdim=True)
        mean = (h * valid).sum(1) / valid.sum(1).clamp_min(1)
        recent = h[:, -1] * valid[:, -1]
        return torch.cat([mean, recent], dim=-1)

    def encode_touch(self, touch: torch.Tensor, tm: torch.Tensor) -> torch.Tensor:
        """Encode dual-finger tactile: (B, 3, 2, 5, 16, 24) -> (B, 64)."""
        B = touch.shape[0]
        norm = (touch - self.t_mean[None, None, :, :, None, None]) / self.t_std[None, None, :, :, None, None]
        m = tm[..., None, None]
        field = torch.cat([torch.where(m, norm.clamp(-10.0, 10.0), 0.0), m.expand_as(touch).float()], dim=3)
        h = self.touch_cnn(field.reshape(B * 6, 10, 16, 24)).reshape(B, 3, 2, 32).transpose(1, 2)
        valid = tm.any(-1).transpose(1, 2).reshape(B * 2, 3, 1).float()
        out, _ = self.touch_gru(h.reshape(B * 2, 3, 32) * valid)
        return (out[:, -1] * valid.any(1).float()).reshape(B, 64)

    def fuse_cached(self, vis_stack: torch.Tensor, wrench_seq: torch.Tensor,
                    wrench_valid: torch.Tensor, touch: torch.Tensor, tm: torch.Tensor) -> torch.Tensor:
        """Fuse pre-encoded frame features for exact batch/streaming parity.

        vis_stack: (B, n_frames, 384)
        wrench_seq: (B, 10, 64), right-aligned with wrench_valid: (B, 10) bool
        """
        B = vis_stack.shape[0]
        v = self.vis_temp(vis_stack.reshape(B, self.n_frames * 384))
        w_in = wrench_seq * wrench_valid.unsqueeze(-1).float()
        w_out, _ = self.wrench_gru(w_in)
        w = w_out[:, -1]
        t = self.encode_touch(touch, tm)
        base = self.fuse(torch.cat([v, w, t], dim=-1))
        if self.fuse_type == 'gated':
            ft = torch.cat([w, t], dim=-1)
            return self.fuse_out_ln(base + self.ft_gate(ft) * self.ft_skip(ft))
        return base

    def encode_batch(self, rgb_u8: torch.Tensor, state_7: torch.Tensor, sm_7: torch.Tensor,
                     hm: torch.Tensor, touch: torch.Tensor, tm: torch.Tensor, augment: bool = False,
                     wrist_pad_xy: tuple[int, int] | None = None, head_pad: int = 4) -> torch.Tensor:
        """Full batch encoding with optional stereo-consistent augmentation."""
        B, nF, V, C, H, W = rgb_u8.shape
        rgb = rgb_u8.float() / 255.0
        if augment:
            rgb = augment_stereo_consistent(rgb, pad=head_pad, wrist_pad_xy=wrist_pad_xy)
        rgb_norm = (rgb - self.rgb_mean.view(1, 1, 1, 3, 1, 1)) / self.rgb_std.view(1, 1, 1, 3, 1, 1)
        w_in = rgb_norm[:, :, 0].reshape(B * nF, C, H, W)
        s_in = rgb_norm[:, :, 1:].reshape(B * nF, 2 * C, H, W)
        vis_stack = torch.cat([
            self.wrist_enc(w_in).reshape(B, nF, 160),
            self.head_enc(s_in).reshape(B, nF, 224),
        ], dim=-1)
        B2, T, S, D = state_7.shape
        w_ticks = self.encode_wrench_tick(state_7.reshape(B2 * T, S, D), sm_7.reshape(B2 * T, S, D)).reshape(B2, T, 64)
        return self.fuse_cached(vis_stack, w_ticks, hm, touch, tm)

    def _time_emb(self, t: torch.Tensor) -> torch.Tensor:
        half = 16
        freqs = torch.exp(torch.arange(half, device=t.device, dtype=t.dtype) * (-math.log(1000.0) / half))
        ang = t * freqs.unsqueeze(0) * (2.0 * math.pi)
        return self.time_mlp(torch.cat([ang.sin(), ang.cos()], dim=-1))

    def flow_velocity(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if self.flow_arch == 'film_res':
            return self.flow_net(x_t, torch.cat([cond, self._time_emb(t)], dim=-1))
        return self.flow_net(torch.cat([x_t, cond, self._time_emb(t)], dim=-1))

    def decode_chunk(self, latent: torch.Tensor, *, flow_steps: int = None, n_samples: int = None) -> torch.Tensor:
        """Decode (B, latent_dim) -> (B, chunk_k, 6) in [-1, 1]."""
        if self.head_type == 'chunk':
            return self.action_head(latent).reshape(-1, self.chunk_k, 6)
        steps = int(flow_steps or self.flow_steps)
        ns = int(n_samples or self.flow_n_samples)
        B = latent.shape[0]
        act_dim = self.chunk_k * 6
        if ns > 1:
            cond = latent.repeat_interleave(ns, dim=0)
            # Always sample on CPU with antithetic pairs (+z, -z) so:
            # 1. CPU live execution and CUDA offline evaluation are strictly bit-equivalent.
            # 2. Sample mean of initial noise x0 is identically zero (no fixed seed directional bias).
            g = torch.Generator(device='cpu').manual_seed(0)
            half = ns // 2
            z_half = torch.randn((B, half, act_dim), device='cpu', dtype=torch.float32, generator=g)
            parts = [z_half, -z_half]
            if ns % 2 == 1:
                parts.append(torch.zeros((B, 1, act_dim), device='cpu', dtype=torch.float32))
            x = torch.cat(parts, dim=1).reshape(B * ns, act_dim).to(device=latent.device, dtype=latent.dtype)
        else:
            cond = latent
            x = torch.zeros((B, act_dim), device=latent.device, dtype=latent.dtype)
        dt = 1.0 / steps
        if self.flow_solver == 'heun':
            for s in range(steps):
                t0 = torch.full((x.shape[0], 1), s * dt, device=x.device, dtype=x.dtype)
                t1 = torch.full((x.shape[0], 1), (s + 1) * dt, device=x.device, dtype=x.dtype)
                v0 = self.flow_velocity(x, t0, cond)
                x_pred = x + dt * v0
                v1 = self.flow_velocity(x_pred, t1, cond)
                x = x + 0.5 * dt * (v0 + v1)
        else:
            for s in range(steps):
                t = torch.full((x.shape[0], 1), (s + 0.5) * dt, device=x.device, dtype=x.dtype)
                x = x + dt * self.flow_velocity(x, t, cond)
        return x.clamp(-1.0, 1.0).reshape(B, ns, self.chunk_k, 6).mean(dim=1)

    def bc_loss(self, rgb_u8, state_7, sm_7, hm, touch, tm, chunk_y, chunk_m, *,
                augment: bool = True, wrist_pad_xy: tuple[int, int] | None = None, head_pad: int = 4):
        latent = self.encode_batch(
            rgb_u8, state_7, sm_7, hm, touch, tm,
            augment=augment, wrist_pad_xy=wrist_pad_xy, head_pad=head_pad,
        )
        y = chunk_y[:, : self.chunk_k]
        m = chunk_m[:, : self.chunk_k]
        if self.head_type == 'chunk':
            pred = self.decode_chunk(latent)
            err = F.smooth_l1_loss(pred, y, beta=0.05, reduction='none') * m.unsqueeze(-1).float()
            hw = torch.tensor([0.85 ** k for k in range(self.chunk_k)], device=pred.device).view(1, -1, 1)
            return (err * hw).sum() / (m.unsqueeze(-1).float() * hw).sum().clamp_min(1.0) / 6.0
        # Flow Matching loss with gentle step-0 weight emphasis
        B = latent.shape[0]
        y_fill = y.clone()
        for k in range(1, self.chunk_k):
            y_fill[:, k] = torch.where(m[:, k:k + 1], y_fill[:, k], y_fill[:, k - 1])
        x1 = y_fill.reshape(B, self.chunk_k * 6)
        x0 = torch.randn_like(x1)
        t = torch.rand(B, 1, device=latent.device)
        x_t = (1.0 - t) * x0 + t * x1
        v_pred = self.flow_velocity(x_t, t, latent)
        hw = torch.tensor([0.85 ** k for k in range(self.chunk_k)], device=latent.device).view(1, -1, 1)
        w_mask = (m.unsqueeze(-1).float() * hw).expand(-1, -1, 6).reshape(B, self.chunk_k * 6)
        return ((v_pred - (x1 - x0)).square() * w_mask).sum() / w_mask.sum().clamp_min(1.0)


class StereoSpatialCachedPolicy:
    """Streaming real-time wrapper matching CachedPolicy's exact contract.

    Caches per-tick vision & wrench encodings so live 10 Hz inference only runs
    ResNet-18 on ONE new frame per tick (< 2–3 ms on RTX 4090).
    """

    def __init__(self, model: StereoSpatialPolicy, device: str = 'cpu', *,
                 temporal_ensemble_k: float = 0.5, use_temporal_ensemble: bool = True,
                 deterministic_residual: bool = True,
                 anti_stall_enabled: bool = False,
                 anti_stall_ticks: int = 16,
                 anti_stall_action_thresh: float = 0.068,
                 anti_stall_force_max_n: float = 3.5,
                 force_guard_enabled: bool = False,
                 force_guard_soft_n: float = 6.5,
                 force_guard_stop_n: float = 8.5,
                 force_guard_max_retreat: float = 0.95,
                 force_guard_slip_thresh: float = 0.18,
                 force_guard_rot_cap_start: float = 0.28):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        # Keep streaming inference in pure FP32 for exact deterministic parity (bs=1 on 4090 is ~2-4ms either way).
        self.use_amp = False
        self.temporal_ensemble_k = float(temporal_ensemble_k)
        self.use_temporal_ensemble = bool(use_temporal_ensemble and model.chunk_k > 1)
        self.deterministic_residual = bool(deterministic_residual)
        self.anti_stall_enabled = bool(anti_stall_enabled)
        self.anti_stall_ticks = max(5, int(anti_stall_ticks))
        self.anti_stall_action_thresh = float(anti_stall_action_thresh)
        self.anti_stall_force_max_n = float(anti_stall_force_max_n)
        self.force_guard_enabled = bool(force_guard_enabled)
        self.force_guard_soft_n = float(force_guard_soft_n)
        self.force_guard_stop_n = float(max(force_guard_soft_n + 0.5, force_guard_stop_n))
        self.force_guard_max_retreat = float(force_guard_max_retreat)
        self.force_guard_slip_thresh = float(force_guard_slip_thresh)
        self.force_guard_rot_cap_start = float(force_guard_rot_cap_start)
        self.max_vis_hist = max(1, -min(model.frame_offsets) + 1)
        self.vis_history = deque(maxlen=self.max_vis_hist)
        self.wrench_history = deque(maxlen=WINDOW)
        self.chunk_history = deque(maxlen=model.chunk_k)
        self.context = None
        self.contract = {}
        self.last = None
        self.version = 0
        self.training_stage = 'stereo_spatial_bc'
        self._stall_ticks = 0
        self._stall_phase = 0.0
        self._stall_ou = np.zeros(3, dtype=np.float32)
        self._stall_rng = np.random.default_rng(1337)
        self.anti_stall_active_ticks = 0
        self._touch_baseline = None
        self._fz_free_bias = 0.0
        self._incage_slide_mm = 0.0
        self._hyst_ticks = 0
        self.force_guard_active_ticks = 0
        self.force_guard_retreat_ticks = 0
        self.hysteresis_unlock_ticks = 0

    @classmethod
    def load(cls, path, device: str = 'cpu', *, deterministic_residual: bool = True,
             anti_stall_enabled: bool = False, force_guard_enabled: bool = False):
        pack = torch.load(path, map_location='cpu', weights_only=True)
        if pack.get('schema') != SCHEMA or pack.get('architecture') != ARCHITECTURE:
            raise ValueError('wrong stereo_spatial policy contract')
        acfg = pack['arch_config']
        model = StereoSpatialPolicy(
            head_type=acfg['head_type'],
            chunk_k=acfg['chunk_k'],
            frame_offsets=acfg['frame_offsets'],
            flow_hidden=acfg.get('flow_hidden', 256),
            flow_steps=acfg.get('flow_steps', 10),
            flow_n_samples=acfg.get('flow_n_samples', 1),
            fuse_type=acfg.get('fuse_type', 'mlp'),
            flow_arch=acfg.get('flow_arch', 'mlp'),
            flow_solver=acfg.get('flow_solver', 'euler'),
            with_residual=bool(acfg.get('with_residual', False)),
            residual_scale=acfg.get('residual_scale', DEFAULT_RESIDUAL_SCALE),
            residual_hidden_dim=acfg.get('residual_hidden_dim', 256),
            residual_log_std_max=acfg.get('residual_log_std_max', -1.2),
        )
        model.load_state_dict(pack['model'], strict=True)
        policy = cls(
            model, device,
            temporal_ensemble_k=acfg.get('temporal_ensemble_k', 0.5),
            use_temporal_ensemble=acfg.get('use_temporal_ensemble', True),
            deterministic_residual=deterministic_residual,
            anti_stall_enabled=anti_stall_enabled,
            force_guard_enabled=force_guard_enabled,
        )
        policy.contract = dict(pack['contract'])
        policy.version = int(pack.get('learner_updates', 0))
        policy.training_stage = str(pack['contract'].get('role', 'stereo_spatial_bc'))
        return policy

    def reset(self):
        self.vis_history.clear()
        self.wrench_history.clear()
        self.chunk_history.clear()
        self.last = None
        self.context = None
        self._stall_ticks = 0
        self._stall_phase = 0.0
        self._stall_ou.fill(0.0)
        self.anti_stall_active_ticks = 0
        self._touch_baseline = None
        self._fz_free_bias = 0.0
        self._incage_slide_mm = 0.0
        self._hyst_ticks = 0
        self.force_guard_active_ticks = 0
        self.force_guard_retreat_ticks = 0
        self.hysteresis_unlock_ticks = 0

    def warm_up(self):
        rgb = np.zeros((3, 3, 128, 128), np.uint8)
        state = np.zeros((10, STATE_DIM), np.float32)
        touch = np.zeros((3, 2, 5, 16, 24), np.float32)
        sm = np.ones(state.shape, bool)
        tm = np.ones(touch.shape[:3], bool)
        try:
            for i in range(1, WINDOW + 1):
                stamp = i * PERIOD_NS
                self.step(('warmup',), stamp, [stamp] * 3, rgb, state, sm, touch, tm)
        finally:
            self.reset()

    def _assemble_vis_stack(self, vis_list) -> torch.Tensor:
        n = len(vis_list)
        frames = [vis_list[max(0, n - 1 + off)] for off in self.model.frame_offsets]
        return torch.stack(frames, dim=0).unsqueeze(0)  # (1, n_frames, 384)

    def _assemble_wrench_seq(self, w_list):
        ln = len(w_list)
        seq = torch.zeros((1, WINDOW, 64), device=self.device, dtype=w_list[0].dtype)
        valid = torch.zeros((1, WINDOW), device=self.device, dtype=torch.bool)
        seq[0, WINDOW - ln:] = torch.stack(w_list, dim=0)
        valid[0, WINDOW - ln:] = True
        return seq, valid

    @torch.inference_mode()
    def step(self, context, anchor, camera_ns, rgb, state, state_mask, touch, touch_mask, *, pitch_deg=None):
        if context != self.context:
            self.reset()
        if self.last is not None and anchor <= self.last:
            raise ValueError('duplicate or out-of-order tick')
        if self.last is not None and abs(anchor - self.last - PERIOD_NS) > PERIOD_NS // 2:
            self.reset()
        if state.shape != (10, STATE_DIM) or touch.shape != (3, 2, 5, 16, 24):
            raise ValueError('invalid native-state or tactile tick shape')
        if state_mask.shape != state.shape or touch_mask.shape != (3, 2, 5):
            raise ValueError('invalid validity masks')
        sm_np = np.asarray(state_mask, bool)
        if not np.isfinite(state[sm_np]).all() or not np.isfinite(touch).all():
            raise ValueError('nonfinite native input')
        slots = np.flatnonzero(sm_np[:, 12:18].all(1))
        if not len(slots):
            raise ValueError('missing tracking feedback')
        feedback_ns = anchor - PERIOD_NS + int(slots[-1]) * 10_000_000
        check_host_timing(
            anchor_ns=anchor, camera_ns=camera_ns, feedback_ns=feedback_ns,
            camera_valid=[True] * 3, grasp_version=context, expected_grasp_version=context,
        )

        w_cols = list(WRENCH_COLS)
        rgb_t = torch.as_tensor(rgb, device=self.device).unsqueeze(0)
        st_t = torch.as_tensor(state[:, w_cols], dtype=torch.float32, device=self.device).unsqueeze(0)
        sm_t = torch.as_tensor(sm_np[:, w_cols], dtype=torch.bool, device=self.device).unsqueeze(0)
        tc_t = torch.as_tensor(touch, dtype=torch.float32, device=self.device).unsqueeze(0)
        tm_t = torch.as_tensor(np.asarray(touch_mask, bool), dtype=torch.bool, device=self.device).unsqueeze(0)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_amp):
            vis_now = self.model.encode_single_frame_vision(rgb_t)[0]
            wrench_now = self.model.encode_wrench_tick(st_t, sm_t)[0]
            vis_list = [*self.vis_history, vis_now][-self.max_vis_hist:]
            w_list = [*self.wrench_history, wrench_now][-WINDOW:]
            vis_stack = self._assemble_vis_stack(vis_list)
            w_seq, w_valid = self._assemble_wrench_seq(w_list)
            latent = self.model.fuse_cached(vis_stack, w_seq, w_valid, tc_t, tm_t)
            chunk = self.model.decode_chunk(latent)[0].float()  # (K, 6)

        chunk_np = chunk.cpu().numpy()
        eff_jam_guard = 0.0
        rel_jam_guard = 0.0
        tez_mm_guard = 0.0
        tey_mm_guard = 0.0
        twz_mms_guard = 0.0
        pre_brake_active = False
        stall_cap_active = False
        flush_chunk_hist = False
        new_fz_free_bias = self._fz_free_bias
        new_touch_baseline = self._touch_baseline
        new_incage_slide_mm = self._incage_slide_mm
        new_hyst_ticks = self._hyst_ticks
        if self.force_guard_enabled:
            valid_f = sm_np[:, :3].all(axis=1)
            if valid_f.any():
                fz_vals = state[valid_f, 2].astype(np.float64)
                fz_mean = float(fz_vals.mean())
                fz_recent = float(fz_vals[-min(3, len(fz_vals)):].mean())
                f_lat_mean = float(math.hypot(float(state[valid_f, 0].mean()), float(state[valid_f, 1].mean())))
            else:
                fz_mean = 0.0
                fz_recent = 0.0
                f_lat_mean = 0.0
            valid_te = sm_np[:, 12:18].all(axis=1)
            if valid_te.any():
                n_te = min(3, int(valid_te.sum()))
                tez_mm_guard = float(state[valid_te, 14][-n_te:].astype(np.float64).mean() * 1000.0)
                tey_mm_guard = float(abs(state[valid_te, 13][-n_te:].astype(np.float64).mean()) * 1000.0)
            valid_tw = sm_np[:, 6:12].all(axis=1)
            if valid_tw.any():
                twz_mms_guard = float(state[valid_tw, 8].astype(np.float64).mean() * 1000.0)
            tm_np = np.asarray(touch_mask, bool)
            if new_touch_baseline is None and tm_np.any() and fz_mean > -3.0:
                new_touch_baseline = np.asarray(touch, dtype=np.float32).copy()
            tc_diff = 0.0
            if new_touch_baseline is not None and tm_np.any():
                diff_abs = np.abs(np.asarray(touch, dtype=np.float32) - new_touch_baseline)
                tm_exp = np.broadcast_to(tm_np[..., None, None], diff_abs.shape)
                tc_diff = float(diff_abs[tm_exp].mean())
            # Track positive free-space Fz drift (typically +1.5..+2.2N while approaching) only when clearly unloaded;
            # cap at 2.2N so static unloaded sensor drift (+3.8N) never inflates gentle rim contact into false hard jams!
            if fz_mean > 0.2 and tc_diff < 0.06:
                new_fz_free_bias = 0.82 * new_fz_free_bias + 0.18 * min(2.2, fz_mean)
            rel_jam_guard = max(0.0, new_fz_free_bias - fz_mean, new_fz_free_bias - fz_recent)
            slip_boost = (
                3.5 * min(1.0, (tc_diff - self.force_guard_slip_thresh) / 0.14)
                if (tc_diff > self.force_guard_slip_thresh and rel_jam_guard > 4.0) else 0.0
            )
            bend_boost = (
                3.0 * min(1.0, (tey_mm_guard - 3.8) / 3.0)
                if (tey_mm_guard > 3.8 and rel_jam_guard > 3.5 and tez_mm_guard > 2.5) else 0.0
            )
            eff_jam_guard = rel_jam_guard + slip_boost + bend_boost
            raw_z0 = float(chunk_np[0, 2])
            # 1) Blocked-motion velocity cap: robot barely moving forward (<4mm/s) while spring already wound (>1.8mm) under load (>3.0N)
            stall_cap_active = (
                new_incage_slide_mm < 3.0 and rel_jam_guard > 3.0
                and tez_mm_guard > 1.8 and twz_mms_guard < 4.0 and raw_z0 > 0.22
            )
            # 2) Spring-overcharge pre-brake: catches front-rim impact 100ms early ONLY before entering the cage
            # and when axial motion is actually decelerating (<10mm/s), never braking smooth 15mm/s in-cage latch glide!
            pre_brake_active = (
                new_incage_slide_mm < 3.0 and twz_mms_guard < 10.0
                and eff_jam_guard > 5.0 and tez_mm_guard > 2.2 and raw_z0 > 0.12
            )
            flush_chunk_hist = (eff_jam_guard > self.force_guard_soft_n) or pre_brake_active or stall_cap_active

        chunks_now = [chunk_np] if flush_chunk_hist else [*self.chunk_history, chunk_np][-self.model.chunk_k:]
        if self.use_temporal_ensemble and not flush_chunk_hist:
            num = np.zeros(6, dtype=np.float64)
            den = 0.0
            for age, ch in enumerate(reversed(chunks_now)):
                w = math.exp(-self.temporal_ensemble_k * age)
                num += w * ch[age]
                den += w
            base_action = (num / max(den, 1e-8)).astype(np.float32)
        else:
            base_action = chunks_now[-1][0].astype(np.float32)

        final_action = base_action
        if self.model.residual_head is not None:
            base_t = torch.as_tensor(base_action, dtype=torch.float32, device=self.device).unsqueeze(0)
            delta_t, _ = self.model.residual_head(latent.float(), base_t, deterministic=self.deterministic_residual)
            final_action = np.clip(base_action + delta_t[0].cpu().numpy(), -1.0, 1.0).astype(np.float32)

        if self.force_guard_enabled:
            # Track cumulative smooth forward sliding while fingertip tactile sensors feel the steel
            # cage walls (strictly 0.0 mm at every front-rim bump vs 23-40 mm at back-connector bottom-out).
            if float(final_action[2]) >= 0.20 and twz_mms_guard >= 5.0 and rel_jam_guard < 7.5 and tc_diff > 0.045:
                new_incage_slide_mm += twz_mms_guard * 0.1
            elif twz_mms_guard < -2.0:
                new_incage_slide_mm = max(0.0, new_incage_slide_mm + twz_mms_guard * 0.1)
            in_cage_entered = new_incage_slide_mm >= 3.0
            seated_deep_in_cage = new_incage_slide_mm >= 16.0

            # In-cage tactile rotation compliance: once smoothly gliding inside the rigid steel cage
            # (or already >=3mm deep inside the cage while pushing over the 4-7N latch spring),
            # smoothly damp unintentional pitch/yaw prying down to 15% so the module slides straight
            # home without wedging against the cage walls! Rim alignment (slide=0, vz<6mm/s) stays 100% untouched.
            if tc_diff > 0.045 and (
                (float(final_action[2]) >= 0.25 and twz_mms_guard >= 6.0 and rel_jam_guard < 8.0)
                or (in_cage_entered and float(final_action[2]) >= 0.15 and rel_jam_guard < 8.5)
            ):
                cage_u_tc = min(1.0, (tc_diff - 0.045) / 0.06)
                cage_u_depth = min(1.0, (new_incage_slide_mm - 1.5) / 6.0) if new_incage_slide_mm >= 2.0 else 0.0
                cage_u = max(cage_u_tc, cage_u_depth)
                rot_keep = 1.0 - 0.85 * cage_u
                final_action = final_action.copy()
                final_action[3:6] *= rot_keep
            # Align-before-push coupling (v4): when making large tilt (>0.25) + vertical/tilt corrections,
            # smoothly slow +Z down to gentle probe speed (0.20..0.62) while keeping XY/rot 100% full speed
            # so the module finishes aligning angle/height BEFORE plunging into the socket!
            rot_norm_now = float(np.linalg.norm(final_action[3:6]))
            if rot_norm_now > 0.25 and float(final_action[2]) > 0.22:
                skew_effort = max(rot_norm_now, rot_norm_now + 0.8 * abs(float(final_action[1])) - 0.04)
                if skew_effort > self.force_guard_rot_cap_start:
                    rot_excess = min(1.0, (skew_effort - self.force_guard_rot_cap_start) / 0.13)
                    rot_z_cap = 0.62 - 0.42 * rot_excess
                    if float(final_action[2]) > rot_z_cap:
                        final_action = final_action.copy()
                        final_action[2] = rot_z_cap
            # Light-contact side-load guard: never plunge fast while already rubbing a wall under lateral load + tilt
            if not in_cage_entered and rel_jam_guard > 2.5 and f_lat_mean > 2.5 and rot_norm_now > 0.22 and float(final_action[2]) > 0.25:
                final_action = final_action.copy()
                final_action[2] = 0.25
            stall_cap_now = stall_cap_active or (
                not in_cage_entered and rel_jam_guard > 3.0 and tez_mm_guard > 1.8 and twz_mms_guard < 4.0 and float(final_action[2]) > 0.22
            )
            pre_brake_now = pre_brake_active or (
                not in_cage_entered and twz_mms_guard < 10.0
                and eff_jam_guard > 5.0 and tez_mm_guard > 2.2 and float(final_action[2]) > 0.12
            )
            soft_thresh = 5.0 if pre_brake_now else self.force_guard_soft_n
            if eff_jam_guard > soft_thresh or stall_cap_now:
                self.force_guard_active_ticks += 1
                final_action = final_action.copy()
                if stall_cap_now and eff_jam_guard <= soft_thresh and float(final_action[2]) > 0.20:
                    final_action[2] = 0.20
                    final_action[3:6] *= 0.5
                if eff_jam_guard > soft_thresh:
                    span = max(0.5, self.force_guard_stop_n - soft_thresh)
                    if eff_jam_guard >= self.force_guard_stop_n:
                        if seated_deep_in_cage and rel_jam_guard < 15.0:
                            # Already deep inside the steel cage at the back connector: hold seated at 0.0
                            # instead of yanking backwards out of the connector!
                            final_action[:2] *= 0.2
                            final_action[2] = 0.0
                            final_action[3:6] = 0.0
                        else:
                            self.force_guard_retreat_ticks += 1
                            # Full impedance-spring unwind proportional to measured tracking_error_z (action_scale_z = 3.0mm)
                            retreat_by_spring = (max(0.0, tez_mm_guard) + 0.6) / 3.0
                            retreat_by_force = 0.12 + 0.05 * (eff_jam_guard - self.force_guard_stop_n)
                            retreat_z = -min(self.force_guard_max_retreat, max(retreat_by_spring, retreat_by_force))
                            # Gentle rim-lift protection: if policy ALREADY stopped pushing forward (a_z <= 0.05)
                            # to lift/realign on the rim and load is moderate (<10.5N, tez<2.8mm, no tactile slip),
                            # relieve gently (-0.22) instead of yanking -0.85 backwards and flinging XY off-target!
                            if (
                                float(final_action[2]) <= 0.05
                                and rel_jam_guard < 10.5
                                and tc_diff < 0.22
                                and tez_mm_guard < 2.8
                            ):
                                retreat_z = max(retreat_z, -0.22)
                            if float(final_action[2]) > retreat_z:
                                final_action[2] = retreat_z
                            final_action[3:6] = 0.0
                    else:
                        eff_span = 2.2 if pre_brake_now else span
                        u = min(1.0, (eff_jam_guard - soft_thresh) / max(0.5, eff_span))
                        scale_z = (1.0 - u) ** 1.8
                        if float(final_action[2]) > 0.0:
                            final_action[2] *= scale_z
                        rot_start = soft_thresh + 0.4
                        if eff_jam_guard > rot_start:
                            rot_u = min(1.0, (eff_jam_guard - rot_start) / max(0.5, eff_span - 0.4))
                            final_action[3:6] *= (1.0 - rot_u)
                final_action = np.clip(final_action, -1.0, 1.0).astype(np.float32)
            # Also suppress minor policy/residual negative pullback once seated deep against back connector (<15N)
            if seated_deep_in_cage and rel_jam_guard >= 3.5 and rel_jam_guard < 15.0 and float(final_action[2]) < 0.0:
                final_action = final_action.copy()
                final_action[2] = 0.0
                final_action[3:6] *= 0.2

            # Tactile-verified joint-stiction hysteresis unlock (Ep 37 fix):
            # On robots estimating wrench from joint currents without a wrist F/T sensor,
            # slow retreating in empty air can trap a fake -2..-5.8N stiction wrench while
            # fingertips are completely unloaded (tc_diff < 0.025) and the impedance spring
            # is relaxed/negative (tez <= 0.4mm), trapping the policy in a slow-retreat loop.
            # After 0.8s (8 ticks) of verified unloaded stiction lock, gently nudge +Z to 0.18
            # (~5.4mm/s) to flip joint friction; exits on the very next tick once motion resumes
            # or any real contact (tc_diff >= 0.025 or tez > 0.4mm) occurs!
            f_norm_guard = math.hypot(f_lat_mean, fz_mean)
            hyst_locked = (
                not in_cage_entered
                and new_touch_baseline is not None
                and tm_np.any()
                and tc_diff < 0.025
                and -5.8 < fz_mean < -2.0
                and f_norm_guard < 6.5
                and eff_jam_guard < self.force_guard_stop_n
                and tez_mm_guard <= 0.40
                and twz_mms_guard <= 1.0
                and float(final_action[2]) <= 0.06
            )
            if hyst_locked:
                new_hyst_ticks += 1
                if new_hyst_ticks >= 8:
                    self.hysteresis_unlock_ticks += 1
                    final_action = final_action.copy()
                    if float(final_action[2]) < 0.18:
                        final_action[2] = 0.18
            else:
                new_hyst_ticks = 0

        if self.anti_stall_enabled and new_incage_slide_mm < 16.0:
            valid_f = sm_np[:, :3].all(axis=1)
            f_xyz = state[valid_f, :3].mean(axis=0) if valid_f.any() else np.zeros(3, dtype=np.float32)
            f_norm = float(np.linalg.norm(f_xyz))
            jam_fz = float(max(0.0, -float(f_xyz[2])))
            a_norm = float(np.linalg.norm(final_action[:3]))
            if a_norm < self.anti_stall_action_thresh and f_norm < self.anti_stall_force_max_n:
                self._stall_ticks += 1
            else:
                self._stall_ticks = max(0, self._stall_ticks - 2)
                self._stall_ou *= 0.6
            if self._stall_ticks >= self.anti_stall_ticks:
                self.anti_stall_active_ticks += 1
                ramp = min(1.0, float(self._stall_ticks - self.anti_stall_ticks + 1) / 12.0)
                comp_z = math.exp(-((jam_fz / 3.2) ** 2))
                self._stall_phase += 0.21
                # Smooth low-frequency OU micro-exploration + gentle breathing spiral (<= 0.075, ~2.2 mm/s)
                self._stall_ou = (0.78 * self._stall_ou + 0.015 * self._stall_rng.standard_normal(3)).astype(np.float32)
                self._stall_ou = np.clip(self._stall_ou, -0.025, 0.025)
                dx = 0.055 * math.cos(self._stall_phase) + float(self._stall_ou[0])
                dy = 0.055 * math.sin(1.37 * self._stall_phase) + float(self._stall_ou[1])
                dz_raw = -0.055 * math.sin(self._stall_phase) + float(self._stall_ou[2])
                dz = dz_raw * comp_z if dz_raw > 0.0 else dz_raw
                d_stall = np.clip(np.array([dx, dy, dz], dtype=np.float32) * ramp, -0.075, 0.075)
                final_action = final_action.copy()
                final_action[:3] = np.clip(final_action[:3] + d_stall, -1.0, 1.0)

        if not np.isfinite(final_action).all():
            raise ValueError('nonfinite action')

        # Commit state only after all validation & computation succeed.
        self.vis_history.append(vis_now)
        self.wrench_history.append(wrench_now)
        if flush_chunk_hist:
            self.chunk_history.clear()
        self.chunk_history.append(chunk_np)
        self._fz_free_bias = new_fz_free_bias
        self._touch_baseline = new_touch_baseline
        self._incage_slide_mm = new_incage_slide_mm
        self._hyst_ticks = new_hyst_ticks
        self.context = context
        self.last = anchor
        return final_action


def save_stereo_spatial_checkpoint(path, model: StereoSpatialPolicy, *, contract: dict,
                                   arch_config: dict, provenance: dict = None) -> str:
    """Atomically write a versioned StereoSpatial checkpoint and return its SHA256."""
    path = Path(path)
    pack = dict(
        schema=SCHEMA,
        architecture=ARCHITECTURE,
        arch_config=dict(arch_config),
        contract=dict(contract),
        model={k: v.detach().cpu() for k, v in model.state_dict().items()},
    )
    if provenance:
        pack.update(provenance)
    tmp = path.with_suffix(path.suffix + '.pending')
    torch.save(pack, tmp)
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()
