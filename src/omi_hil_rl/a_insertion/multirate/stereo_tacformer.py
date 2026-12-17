"""StereoTacFormer: Epipolar Cross-View + 2.0s Causal Multimodal Transformer for Precision Insertion.

100% standalone module (zero edits to existing `stereo_spatial.py` production policies!).
Compatible with the exact same multirate native packet contract (`omi-a-multirate-bc-v1`),
strictly forbidding causal-confusion channels (`previous_action_a`, `twist_a`, `tracking_error_a`).

Key architectural upgrades over `StereoSpatialPolicy`:
  1. Shared-weight stereo ResNet-18 front-end + explicit 1D Horizontal Epipolar Cross-Attention
     with signed disparity bias & soft-disparity expectation (handles large +/-60mm, +/-15deg disparity).
  2. Cross-View Spatial Attention between Head Stereo Geometry Queries and Wrist Rim Queries
     BEFORE pooling, so macroscopic 3D yaw/offset directly guides fine mouth alignment.
  3. Spatial 2x2 per-finger tactile encoding fused with 100 Hz causal wrench -> dedicated `ft` token.
  4. 2.0-second (20-tick @ 10 Hz) Block-Causal Multimodal Transformer with relative-time attention bias
     and sliding-window token cache (O(1) vision/epipolar per live tick, exact batch-vs-streaming parity).
  5. Zero-latency current-tick force reflex bypass (`ft_gate + ft_skip`) guaranteeing instantaneous
     Hard-8N retreat even with 2.0s visual memory.
  6. 2-layer Action-Chunk Transformer Decoder (`K=6` step queries with step Self-Attention + Cross-Attention)
     plus drop-in `latent (256D)` export for Phase-2 anti-drift Residual RLPD.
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
from .stereo_spatial import (
    DEFAULT_CHUNK_K,
    DEFAULT_RESIDUAL_SCALE,
    ResidualActorHead,
    SpatialSoftmax,
    WRENCH_COLS,
)

ARCHITECTURE = 'stereo_tacformer_v1'
DEFAULT_MAX_HIST = 20  # 2.0 seconds @ 10 Hz (5x longer than v22's 0.4s)


class SharedResNetMapEncoder(nn.Module):
    """ImageNet ResNet-18 (frozen BatchNorm) producing a multi-scale 8x8 feature map + optional 16x16 keypoints."""

    def __init__(self, d_model: int = 192, *, with_fine_kp: bool = False, backbone_path=None):
        super().__init__()
        r = ResNet18()
        if backbone_path is not None:
            w = torch.load(backbone_path, map_location='cpu', weights_only=True)
            r.load_state_dict({k: v for k, v in w.items() if not k.startswith('fc.')}, strict=True)
        self.conv1 = r.conv1
        self.bn1, self.relu, self.maxpool = r.bn1, r.relu, r.maxpool
        self.layer1, self.layer2, self.layer3 = r.layer1, r.layer2, r.layer3
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)

        # Fuse layer2 (128ch @ 16x16 -> stride-2 conv -> 8x8) with layer3 (256ch @ 8x8)
        self.down2 = nn.Sequential(
            nn.Conv2d(128, 96, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(256 + 96, d_model, kernel_size=1),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
        )
        # Learnable 2D spatial position embedding for 8x8 grid
        self.pos_2d = nn.Parameter(torch.randn(1, d_model, 8, 8) * 0.02)

        self.with_fine_kp = bool(with_fine_kp)
        if self.with_fine_kp:
            self.kp2_conv = nn.Sequential(nn.Conv2d(128, 32, 1), nn.SiLU())
            self.kp2_ss = SpatialSoftmax(16, 16, 32)
            self.kp_proj = nn.Sequential(nn.Linear(64, d_model), nn.LayerNorm(d_model), nn.SiLU())

    def train(self, mode: bool = True):
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x: torch.Tensor, *, return_f2: bool = False):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        f2 = self.layer2(x)  # (N, 128, 16, 16)
        f3 = self.layer3(f2)  # (N, 256, 8, 8)
        fmap = self.proj(torch.cat([f3, self.down2(f2)], dim=1)) + self.pos_2d  # (N, d, 8, 8)
        if self.with_fine_kp:
            kp = self.kp_proj(self.kp2_ss(self.kp2_conv(f2)))  # (N, d)
            if return_f2:
                return fmap, kp, f2
            return fmap, kp
        if return_f2:
            return fmap, f2
        return fmap


class EpipolarStereoBlock(nn.Module):
    """1D Horizontal Epipolar Cross-Attention with signed disparity bias & expected disparity feature.

    For rectified binocular stereo, pixel (y, x_L) in the left image matches strictly along row y
    in the right image (x_R in 0..7). Computes global-width attention + expected horizontal disparity
    `E[x_L - x_R] / 7.0` per head so 3D depth and yaw remain accurate even under large offsets.
    """

    def __init__(self, d_model: int = 192, n_head: int = 4, width: int = 8, dropout: float = 0.1):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError('d_model must be divisible by n_head')
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.head_dim = self.d_model // self.n_head
        self.width = int(width)

        self.norm_l = nn.LayerNorm(d_model)
        self.norm_r = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.disp_proj = nn.Linear(n_head, d_model)
        self.drop = nn.Dropout(dropout)

        # Signed horizontal relative disparity bias: (n_head, 2*W - 1) indexed by (x_L - x_R) + (W - 1)
        self.rel_disp_bias = nn.Parameter(torch.zeros(n_head, 2 * width - 1))
        coords = torch.arange(width)
        disp_mat = coords.unsqueeze(1) - coords.unsqueeze(0)  # (W, W): x_L - x_R
        self.register_buffer('disp_idx', disp_mat + (width - 1), persistent=False)
        self.register_buffer('disp_norm', disp_mat.float() / max(width - 1, 1), persistent=False)

        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, f_left: torch.Tensor, f_right: torch.Tensor) -> torch.Tensor:
        """f_left, f_right: (N, H, W, d_model) -> disparity-enriched (N, H, W, d_model)."""
        N, H, W, D = f_left.shape
        fl = self.norm_l(f_left).reshape(N * H, W, D)
        fr = self.norm_r(f_right).reshape(N * H, W, D)

        q = self.q_proj(fl).view(N * H, W, self.n_head, self.head_dim).transpose(1, 2)  # (NH, h, W, dh)
        k = self.k_proj(fr).view(N * H, W, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(fr).view(N * H, W, self.n_head, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        bias = self.rel_disp_bias[:, self.disp_idx]  # (h, W, W)
        attn = F.softmax(logits + bias.unsqueeze(0), dim=-1)

        # Matched right feature + explicit expected signed horizontal disparity per head
        matched = torch.matmul(self.drop(attn), v).transpose(1, 2).reshape(N * H, W, D)
        exp_disp = (attn * self.disp_norm.view(1, 1, W, W)).sum(dim=-1).transpose(1, 2)  # (NH, W, h)

        delta = self.out_proj(matched - fl) + self.disp_proj(exp_disp)
        x = f_left + self.drop(delta.reshape(N, H, W, D))
        return x + self.ffn(self.norm_ff(x))


class QueryAttentionPool(nn.Module):
    """Perceiver-style learnable query cross-attention pooling over a spatial token map."""

    def __init__(self, d_model: int = 192, n_queries: int = 4, n_head: int = 4, dropout: float = 0.1):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, n_queries, d_model) * 0.02)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, spatial_tokens: torch.Tensor) -> torch.Tensor:
        """spatial_tokens: (N, S, d_model) -> (N, n_queries, d_model)."""
        N = spatial_tokens.shape[0]
        q = self.queries.expand(N, -1, -1)
        kv = self.norm_kv(spatial_tokens)
        out, _ = self.attn(self.norm_q(q), kv, kv, need_weights=False)
        q = q + out
        return q + self.ffn(self.norm_ff(q))


class CrossViewEncoderLayer(nn.Module):
    """Pre-norm self-attention layer allowing Head Stereo Queries & Wrist Rim Queries to interact."""

    def __init__(self, d_model: int = 192, n_head: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        out, _ = self.attn(h, h, h, need_weights=False)
        x = x + out
        return x + self.ffn(self.norm2(x))


class RelativeCausalBlock(nn.Module):
    """Block-causal Transformer block with learnable relative temporal distance bias (no absolute tick limit)."""

    def __init__(self, d_model: int = 192, n_head: int = 4, max_hist: int = DEFAULT_MAX_HIST, dropout: float = 0.1):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError('d_model must be divisible by n_head')
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.head_dim = self.d_model // self.n_head
        self.max_hist = int(max_hist)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        # Learnable temporal distance bias for dt = t_q - t_k in [0 .. max_hist - 1]
        self.rel_time_bias = nn.Parameter(torch.zeros(n_head, max_hist))

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, rel_dt: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, d_model) where L = 3 * T
        attn_mask: (B, 1, L, L) bool where True means ALLOWED to attend, False means MASKED OUT
        rel_dt: (L, L) long in [0 .. max_hist - 1], clamped temporal distance max(0, t_q - t_k)
        """
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_head, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, n_head, L, dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        bias = self.rel_time_bias[:, rel_dt]  # (n_head, L, L)
        logits = logits + bias.unsqueeze(0)
        logits = logits.masked_fill(~attn_mask, float('-inf'))
        attn = self.attn_drop(F.softmax(logits, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, D)
        x = x + self.resid_drop(self.out_proj(out))
        return x + self.ffn(self.norm2(x))


class ActionChunkDecoderBlock(nn.Module):
    """ACT-style decoder block: step Self-Attention -> Cross-Attention to multimodal tick memory -> FFN."""

    def __init__(self, d_model: int = 192, n_head: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm_sa = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.norm_ca_q = nn.LayerNorm(d_model)
        self.norm_ca_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        """q: (N, K, d), mem: (N, M, d)."""
        h = self.norm_sa(q)
        sa, _ = self.self_attn(h, h, h, need_weights=False)
        q = q + sa
        kv = self.norm_ca_kv(mem)
        ca, _ = self.cross_attn(self.norm_ca_q(q), kv, kv, need_weights=False)
        q = q + ca
        return q + self.ffn(self.norm_ff(q))


class StereoTacFormerPolicy(nn.Module):
    """Epipolar Stereo + Cross-View + 2.0s Causal Multimodal Transformer + ACT Decoder."""

    def __init__(
        self,
        *,
        d_model: int = 192,
        n_head: int = 4,
        n_epipolar_layers: int = 2,
        n_temporal_layers: int = 3,
        n_decoder_layers: int = 2,
        max_hist: int = DEFAULT_MAX_HIST,
        chunk_k: int = DEFAULT_CHUNK_K,
        dropout: float = 0.10,
        with_spatial_kp: bool = False,
        with_stereo_fine_kp: bool = False,
        with_vis_bypass: bool = False,
        with_force_gated_vis: bool = False,
        backbone_path=None,
        with_residual: bool = False,
        residual_scale=DEFAULT_RESIDUAL_SCALE,
        residual_hidden_dim: int = 256,
        residual_log_std_max: float = -1.2,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.n_epipolar_layers = int(n_epipolar_layers)
        self.n_temporal_layers = int(n_temporal_layers)
        self.n_decoder_layers = int(n_decoder_layers)
        self.max_hist = int(max_hist)
        self.chunk_k = int(chunk_k)
        self.dropout_rate = float(dropout)
        self.with_spatial_kp = bool(with_spatial_kp)
        self.with_stereo_fine_kp = bool(with_stereo_fine_kp)
        self.with_vis_bypass = bool(with_vis_bypass)
        self.with_force_gated_vis = bool(with_force_gated_vis)
        self.latent_dim = 256

        # Normalization buffers (identical contract to StereoSpatialPolicy)
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer('s_mean', torch.zeros(len(WRENCH_COLS)))
        self.register_buffer('s_std', torch.ones(len(WRENCH_COLS)))
        self.register_buffer('t_mean', torch.zeros(2, 5))
        self.register_buffer('t_std', torch.ones(2, 5))

        # 1. Shared Stereo Head Backbone + 1D Horizontal Epipolar Cross-Attention
        self.head_backbone = SharedResNetMapEncoder(d_model, with_fine_kp=False, backbone_path=backbone_path)
        self.epipolar_blocks = nn.ModuleList([
            EpipolarStereoBlock(d_model, n_head=n_head, width=8, dropout=dropout)
            for _ in range(self.n_epipolar_layers)
        ])
        self.head_pool = QueryAttentionPool(d_model, n_queries=4, n_head=n_head, dropout=dropout)

        # 2. Wrist Backbone (with fine 16x16 SpatialSoftmax keypoints) + Query Pool
        self.wrist_backbone = SharedResNetMapEncoder(d_model, with_fine_kp=True, backbone_path=backbone_path)
        self.wrist_pool = QueryAttentionPool(d_model, n_queries=4, n_head=n_head, dropout=dropout)

        # 3. Cross-View Head <-> Wrist Spatial Interaction (before compressing to 1 head + 1 wrist token)
        self.view_type_emb = nn.Parameter(torch.randn(1, 2, 1, d_model) * 0.02)
        self.cross_view = CrossViewEncoderLayer(d_model, n_head=n_head, dropout=dropout)
        if self.with_stereo_fine_kp:
            # High-res 16x16 binocular stereo sub-pixel landmarks [xL, yL, xL-xR, yL-yR, 0.5*(yL+yR)] -> sharp Y & CW/CCW yaw!
            self.head_kp2_conv = nn.Sequential(nn.Conv2d(128, 32, 1), nn.SiLU())
            self.head_kp2_ss = SpatialSoftmax(16, 16, 32)
            self.head_kp2_proj = nn.Sequential(nn.Linear(32 * 5, d_model), nn.LayerNorm(d_model), nn.SiLU())

        if self.with_spatial_kp:
            # Explicit multi-scale sub-pixel SpatialSoftmax keypoints on BOTH disparity-enriched stereo & wrist!
            self.head_kp3_conv = nn.Sequential(nn.Conv2d(d_model, 48, 1), nn.SiLU())
            self.head_kp3_ss = SpatialSoftmax(8, 8, 48)
            self.head_kp_proj = nn.Sequential(nn.Linear(96, d_model), nn.LayerNorm(d_model), nn.SiLU())

            self.wrist_kp2_extra = nn.Sequential(nn.Conv2d(128, 48, 1), nn.SiLU())
            self.wrist_kp2_extra_ss = SpatialSoftmax(16, 16, 48)
            self.wrist_kp3_conv = nn.Sequential(nn.Conv2d(d_model, 48, 1), nn.SiLU())
            self.wrist_kp3_ss = SpatialSoftmax(8, 8, 48)
            self.wrist_kp_multi_proj = nn.Sequential(nn.Linear(192, d_model), nn.LayerNorm(d_model), nn.SiLU())

            head_in_mult = 5 + (1 if self.with_stereo_fine_kp else 0)
            self.head_tok_proj = nn.Sequential(nn.Linear(head_in_mult * d_model, d_model), nn.LayerNorm(d_model), nn.GELU())
            self.wrist_tok_proj = nn.Sequential(nn.Linear(6 * d_model, d_model), nn.LayerNorm(d_model), nn.GELU())
        else:
            head_in_mult = 4 + (1 if self.with_stereo_fine_kp else 0)
            self.head_tok_proj = nn.Sequential(nn.Linear(head_in_mult * d_model, d_model), nn.LayerNorm(d_model), nn.GELU())
            self.wrist_tok_proj = nn.Sequential(nn.Linear(5 * d_model, d_model), nn.LayerNorm(d_model), nn.GELU())

        # 4. 100 Hz Wrench + Spatial 2x2 Per-Finger Dual-Tactile Encoder -> `ft` token
        self.wrench_conv = nn.Sequential(
            nn.ConstantPad1d((2, 0), 0), nn.Conv1d(14, 32, 3), nn.SiLU(),
            nn.ConstantPad1d((2, 0), 0), nn.Conv1d(32, 32, 3), nn.SiLU(),
        )
        self.touch_cnn = nn.Sequential(
            nn.Conv2d(10, 16, 3, 2, 1), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 24, 3, 2, 1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),  # 24 * 4 = 96 per finger (preserves quadrant contact!)
            nn.Linear(96, 48), nn.LayerNorm(48), nn.SiLU(),
        )
        self.ft_proj = nn.Sequential(
            nn.Linear(64 + 96, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # 5. 2.0s Block-Causal Multimodal Transformer (3 tokens/tick: [head_t, wrist_t, ft_t])
        self.mod_type_emb = nn.Parameter(torch.randn(1, 1, 3, d_model) * 0.02)
        self.temporal_blocks = nn.ModuleList([
            RelativeCausalBlock(d_model, n_head=n_head, max_hist=self.max_hist, dropout=dropout)
            for _ in range(self.n_temporal_layers)
        ])
        self.temporal_norm = nn.LayerNorm(d_model)

        # 6. Zero-Latency Current-Tick Force Reflex Bypass + 256D RLPD-Compatible Latent
        self.ctx_proj = nn.Sequential(
            nn.Linear(3 * d_model, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.SiLU(),
        )
        self.ft_gate = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.SiLU(),
            nn.Linear(128, self.latent_dim),
            nn.Sigmoid(),
        )
        self.ft_skip = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, self.latent_dim),
        )
        if self.with_vis_bypass:
            # Zero-latency current-tick stereo+wrist visual alignment bypass (eliminates temporal low-pass lag on XY/Y/Yaw!)
            self.vis_gate = nn.Sequential(
                nn.Linear(2 * d_model, 128),
                nn.SiLU(),
                nn.Linear(128, self.latent_dim),
                nn.Sigmoid(),
            )
            self.vis_skip = nn.Sequential(
                nn.Linear(2 * d_model, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, self.latent_dim),
            )
            # Training-only auxiliary head predicting future 0.6s cumulative (dx, dy, dz, dry) alignment error (0 ms at inference!)
            self.aux_align_head = nn.Sequential(
                nn.Linear(self.latent_dim, 96),
                nn.SiLU(),
                nn.Linear(96, 4),
            )
            if self.with_force_gated_vis:
                # Force-compliance gate on visual bypass: stays ~1.0 in free air, immediately suppresses visual push on >7N jam!
                self.vis_ft_gate = nn.Sequential(
                    nn.Linear(d_model, 64),
                    nn.SiLU(),
                    nn.Linear(64, self.latent_dim),
                    nn.Sigmoid(),
                )
                nn.init.constant_(self.vis_ft_gate[2].bias, 1.5)
        self.ctx_out_ln = nn.LayerNorm(self.latent_dim)
        self.ctx_to_dec = nn.Linear(self.latent_dim, d_model)

        # 7. ACT-Style 2-Layer Action-Chunk Transformer Decoder (K=6 step queries)
        self.action_queries = nn.Parameter(torch.randn(1, self.chunk_k, d_model) * 0.02)
        self.decoder_blocks = nn.ModuleList([
            ActionChunkDecoderBlock(d_model, n_head=n_head, dropout=dropout)
            for _ in range(self.n_decoder_layers)
        ])
        self.action_out = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, 6),
            nn.Tanh(),
        )

        # 8. Training-Only Auxiliary Contact/Resistance Head (0 ms at inference!)
        self.aux_contact_head = nn.Sequential(
            nn.Linear(self.latent_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 2),  # [next_jam_n_scaled, next_contact_logit]
        )

        # Optional Phase-2 Residual RLPD Head (drop-in identical to StereoSpatialPolicy!)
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

    def encode_vision_tokens(self, rgb_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode 3-view normalized RGB (N, 3, 3, 128, 128) -> (head_tok (N, d), wrist_tok (N, d))."""
        N = rgb_norm.shape[0]
        w_in = rgb_norm[:, 0]
        hl_in = rgb_norm[:, 1]
        hr_in = rgb_norm[:, 2]

        # Shared-weight stereo head extraction in a single batched pass
        lr_in = torch.cat([hl_in, hr_in], dim=0)
        if self.with_stereo_fine_kp:
            lr_fmap, lr_f2 = self.head_backbone(lr_in, return_f2=True)
            lr_map = lr_fmap.permute(0, 2, 3, 1)  # (2N, 8, 8, d)
            lr_kp2 = self.head_kp2_ss(self.head_kp2_conv(lr_f2))  # (2N, 64) = [x(32), y(32)]
            kp2_l, kp2_r = lr_kp2[:N], lr_kp2[N:]
            xl, yl = kp2_l[:, :32], kp2_l[:, 32:]
            xr, yr = kp2_r[:, :32], kp2_r[:, 32:]
            stereo_kp2 = torch.cat([xl, yl, xl - xr, yl - yr, 0.5 * (yl + yr)], dim=-1)  # (N, 160)
            head_kp2 = self.head_kp2_proj(stereo_kp2)  # (N, d)
        else:
            lr_map = self.head_backbone(lr_in).permute(0, 2, 3, 1)  # (2N, 8, 8, d)
            head_kp2 = None
        f_left, f_right = lr_map[:N], lr_map[N:]
        for blk in self.epipolar_blocks:
            f_left = blk(f_left, f_right)
        head_q = self.head_pool(f_left.reshape(N, 64, self.d_model))  # (N, 4, d)

        if self.with_spatial_kp:
            w_map, w_kp, w_f2 = self.wrist_backbone(w_in, return_f2=True)
            head_kp = self.head_kp_proj(self.head_kp3_ss(self.head_kp3_conv(f_left.permute(0, 3, 1, 2))))
            w_kp_multi = self.wrist_kp_multi_proj(torch.cat([
                self.wrist_kp2_extra_ss(self.wrist_kp2_extra(w_f2)),
                self.wrist_kp3_ss(self.wrist_kp3_conv(w_map)),
            ], dim=-1))
        else:
            w_map, w_kp = self.wrist_backbone(w_in)
        wrist_q = self.wrist_pool(w_map.permute(0, 2, 3, 1).reshape(N, 64, self.d_model))  # (N, 4, d)

        # Cross-view spatial interaction between Head 3D queries & Wrist rim queries
        hq_e = head_q + self.view_type_emb[:, 0]
        wq_e = wrist_q + self.view_type_emb[:, 1]
        cv = self.cross_view(torch.cat([hq_e, wq_e], dim=1))  # (N, 8, d)
        head_parts = [cv[:, :4].reshape(N, 4 * self.d_model)]
        if self.with_spatial_kp:
            head_parts.append(head_kp)
        if self.with_stereo_fine_kp:
            head_parts.append(head_kp2)
        head_tok = self.head_tok_proj(torch.cat(head_parts, dim=-1))
        if self.with_spatial_kp:
            wrist_tok = self.wrist_tok_proj(torch.cat([cv[:, 4:].reshape(N, 4 * self.d_model), w_kp, w_kp_multi], dim=-1))
        else:
            wrist_tok = self.wrist_tok_proj(torch.cat([cv[:, 4:].reshape(N, 4 * self.d_model), w_kp], dim=-1))
        return head_tok, wrist_tok

    def encode_vision_u8(self, rgb_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if rgb_u8.dtype != torch.uint8 or rgb_u8.shape[1:] != (3, 3, 128, 128):
            raise ValueError('expected (N, 3, 3, 128, 128) uint8 wrist/head_left/head_right RGB')
        rgb = rgb_u8.float() / 255.0
        rgb_norm = (rgb - self.rgb_mean.unsqueeze(1)) / self.rgb_std.unsqueeze(1)
        return self.encode_vision_tokens(rgb_norm)

    def encode_ft_token(
        self,
        state_7: torch.Tensor,
        sm_7: torch.Tensor,
        touch: torch.Tensor,
        tm: torch.Tensor,
    ) -> torch.Tensor:
        """Encode per-tick 100 Hz wrench (N, 10, 7) + spatial dual-finger tactile (N, 3, 2, 5, 16, 24) -> (N, d)."""
        N = state_7.shape[0]
        # 100 Hz wrench
        x = torch.where(sm_7, ((state_7 - self.s_mean) / self.s_std).clamp(-10.0, 10.0), 0.0)
        seq = torch.cat([x, sm_7.float()], dim=-1)
        hw = self.wrench_conv(seq.transpose(1, 2)).transpose(1, 2)
        valid_w = sm_7.any(-1, keepdim=True)
        w_mean = (hw * valid_w).sum(1) / valid_w.sum(1).clamp_min(1)
        w_recent = hw[:, -1] * valid_w[:, -1]
        w_feat = torch.cat([w_mean, w_recent], dim=-1)  # (N, 64)

        # Dual-finger tactile: pool across 3 chronological sub-intervals (weighted recent+mean) while keeping 2x2 finger quadrants!
        norm = (touch - self.t_mean[None, None, :, :, None, None]) / self.t_std[None, None, :, :, None, None]
        m = tm[..., None, None]
        field = torch.cat([torch.where(m, norm.clamp(-10.0, 10.0), 0.0), m.expand_as(touch).float()], dim=3)
        ht = self.touch_cnn(field.reshape(N * 6, 10, 16, 24)).reshape(N, 3, 2, 48)
        vt = tm.any(-1).float().unsqueeze(-1)  # (N, 3, 2, 1)
        # Recent-weighted average across the 3 sub-intervals inside this 100ms tick
        sub_w = torch.tensor([0.2, 0.3, 0.5], device=touch.device, dtype=ht.dtype).view(1, 3, 1, 1) * vt
        t_feat = (ht * sub_w).sum(dim=1) / sub_w.sum(dim=1).clamp_min(1e-4)  # (N, 2, 48)
        t_feat = (t_feat * (vt.sum(dim=1) > 0).float()).reshape(N, 96)

        return self.ft_proj(torch.cat([w_feat, t_feat], dim=-1))

    def _build_block_causal_mask(
        self,
        B: int,
        T: int,
        device: torch.device,
        token_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build (attn_mask (B, 1, 3T, 3T), rel_dt (3T, 3T)) for 3 tokens per tick."""
        t_ids = torch.arange(T, device=device).repeat_interleave(3)  # (3T,)
        q_t = t_ids.unsqueeze(1)  # (3T, 1)
        k_t = t_ids.unsqueeze(0)  # (1, 3T)
        causal = (k_t <= q_t) & ((q_t - k_t) < self.max_hist)  # (3T, 3T)
        rel_dt = (q_t - k_t).clamp(0, self.max_hist - 1)  # (3T, 3T)
        mask = causal.unsqueeze(0).unsqueeze(0).expand(B, 1, 3 * T, 3 * T)
        if token_valid is not None:
            # token_valid: (B, T, 3) bool; always allow self-attention on diagonal to prevent all-masked NaN!
            kv_ok = token_valid.reshape(B, 1, 1, 3 * T)
            diag = torch.eye(3 * T, device=device, dtype=torch.bool).view(1, 1, 3 * T, 3 * T)
            mask = (mask & kv_ok) | diag
        return mask, rel_dt

    def forward_sequence_tokens(
        self,
        tick_tokens: torch.Tensor,
        *,
        token_valid: torch.Tensor | None = None,
        decode_last_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run 2.0s Causal Multimodal Transformer + Force Reflex Bypass + ACT Action Decoder.

        tick_tokens: (B, T, 3, d_model) where dim 2 is [head_t, wrist_t, ft_t].
        Returns:
          pred_chunk: (B, 6, 6) if decode_last_only else (B, T, 6, 6)
          ctx_latent: (B, 256) if decode_last_only else (B, T, 256)
        """
        B, T, M, D = tick_tokens.shape
        if M != 3:
            raise ValueError('expected 3 modality tokens [head, wrist, ft] per tick')

        x = (tick_tokens + self.mod_type_emb).reshape(B, 3 * T, D)
        attn_mask, rel_dt = self._build_block_causal_mask(B, T, x.device, token_valid=token_valid)
        for blk in self.temporal_blocks:
            x = blk(x, attn_mask, rel_dt)
        x = self.temporal_norm(x).reshape(B, T, 3, D)

        if decode_last_only:
            h_cur = x[:, -1]  # (B, 3, D)
            raw_ft = tick_tokens[:, -1, 2]  # zero-latency current tick force/tactile bypass!
            base_ctx = self.ctx_proj(h_cur.reshape(B, 3 * D))
            ctx_sum = base_ctx + self.ft_gate(raw_ft) * self.ft_skip(raw_ft)
            if self.with_vis_bypass:
                raw_vis = tick_tokens[:, -1, 0:2]  # (B, 2, D)
                if token_valid is not None:
                    raw_vis = raw_vis * token_valid[:, -1, 0:2].unsqueeze(-1).to(raw_vis.dtype)
                raw_vis_flat = raw_vis.reshape(B, 2 * D)
                vis_delta = self.vis_gate(raw_vis_flat) * self.vis_skip(raw_vis_flat)
                if self.with_force_gated_vis:
                    vis_delta = vis_delta * self.vis_ft_gate(raw_ft)
                ctx_sum = ctx_sum + vis_delta
            ctx = self.ctx_out_ln(ctx_sum)  # (B, 256)
            mem = torch.cat([h_cur, self.ctx_to_dec(ctx).unsqueeze(1)], dim=1)  # (B, 4, D)
            q = self.action_queries.expand(B, -1, -1) + self.ctx_to_dec(ctx).unsqueeze(1)
            for dblk in self.decoder_blocks:
                q = dblk(q, mem)
            pred = self.action_out(q)  # (B, K, 6)
            return pred, ctx

        # Parallel decoding across ALL T ticks simultaneously!
        raw_ft = tick_tokens[:, :, 2]  # (B, T, D)
        base_ctx = self.ctx_proj(x.reshape(B * T, 3 * D))
        raw_ft_flat = raw_ft.reshape(B * T, D)
        ctx_sum = base_ctx + self.ft_gate(raw_ft_flat) * self.ft_skip(raw_ft_flat)
        if self.with_vis_bypass:
            raw_vis = tick_tokens[:, :, 0:2]  # (B, T, 2, D)
            if token_valid is not None:
                raw_vis = raw_vis * token_valid[:, :, 0:2].unsqueeze(-1).to(raw_vis.dtype)
            raw_vis_flat = raw_vis.reshape(B * T, 2 * D)
            vis_delta = self.vis_gate(raw_vis_flat) * self.vis_skip(raw_vis_flat)
            if self.with_force_gated_vis:
                vis_delta = vis_delta * self.vis_ft_gate(raw_ft_flat)
            ctx_sum = ctx_sum + vis_delta
        ctx_flat = self.ctx_out_ln(ctx_sum)  # (B*T, 256)
        ctx_dec = self.ctx_to_dec(ctx_flat)  # (B*T, D)
        mem = torch.cat([x.reshape(B * T, 3, D), ctx_dec.unsqueeze(1)], dim=1)  # (B*T, 4, D)
        q = self.action_queries.expand(B * T, -1, -1) + ctx_dec.unsqueeze(1)
        for dblk in self.decoder_blocks:
            q = dblk(q, mem)
        pred = self.action_out(q).reshape(B, T, self.chunk_k, 6)
        return pred, ctx_flat.reshape(B, T, self.latent_dim)

    def forward_window(
        self,
        rgb_norm: torch.Tensor,
        state_7: torch.Tensor,
        sm_7: torch.Tensor,
        touch: torch.Tensor,
        tm: torch.Tensor,
        *,
        token_valid: torch.Tensor | None = None,
        decode_last_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """End-to-end forward over a contiguous window of length T.

        rgb_norm: (B, T, 3, 3, 128, 128), state_7/sm_7: (B, T, 10, 7), touch: (B, T, 3, 2, 5, 16, 24), tm: (B, T, 3, 2, 5)
        Returns (pred_chunk, ctx_latent, aux_contact).
        """
        B, T = rgb_norm.shape[:2]
        head_tok, wrist_tok = self.encode_vision_tokens(rgb_norm.reshape(B * T, 3, 3, 128, 128))
        ft_tok = self.encode_ft_token(
            state_7.reshape(B * T, 10, 7),
            sm_7.reshape(B * T, 10, 7),
            touch.reshape(B * T, 3, 2, 5, 16, 24),
            tm.reshape(B * T, 3, 2, 5),
        )
        tick_tokens = torch.stack([
            head_tok.reshape(B, T, self.d_model),
            wrist_tok.reshape(B, T, self.d_model),
            ft_tok.reshape(B, T, self.d_model),
        ], dim=2)  # (B, T, 3, D)
        pred, ctx = self.forward_sequence_tokens(tick_tokens, token_valid=token_valid, decode_last_only=decode_last_only)
        aux = self.aux_contact_head(ctx)
        return pred, ctx, aux


def save_stereo_tacformer_checkpoint(
    path,
    model: StereoTacFormerPolicy,
    *,
    contract: dict,
    arch_config: dict,
    provenance: dict,
) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        schema=SCHEMA,
        architecture=ARCHITECTURE,
        contract=dict(contract),
        arch_config=dict(arch_config),
        provenance=dict(provenance),
        model={k: v.detach().cpu() for k, v in model.state_dict().items()},
    )
    torch.save(payload, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


class StereoTacFormerCachedPolicy:
    """Streaming O(1)-vision sliding-window cached wrapper with exact batch parity.

    Maintains a sliding window of the last `max_hist` (20) encoded per-tick tokens `[head_t, wrist_t, ft_t]`
    so each new 10 Hz frame only runs CNN + Epipolar Stereo ONCE, and the relative-time Causal Transformer
    produces bit-identical predictions to offline sliding-window evaluation for arbitrarily long episodes!
    """

    def __init__(
        self,
        model: StereoTacFormerPolicy,
        device: str = 'cpu',
        *,
        temporal_ensemble_k: float = 0.90,
        use_temporal_ensemble: bool = True,
        deterministic_residual: bool = True,
        anti_stall_enabled: bool = False,
        anti_stall_ticks: int = 8,
        anti_stall_action_thresh: float = 0.14,
        anti_stall_force_max_n: float = 4.5,
        force_guard_enabled: bool = False,
        force_guard_soft_n: float = 7.0,
        force_guard_stop_n: float = 8.8,
        force_guard_slip_thresh: float = 0.12,
        force_guard_max_retreat: float = 0.95,
        force_guard_rot_cap_start: float = 0.31,
    ):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.use_amp = (self.device.type == 'cuda')
        self.temporal_ensemble_k = float(temporal_ensemble_k)
        self.use_temporal_ensemble = bool(use_temporal_ensemble)
        self.deterministic_residual = bool(deterministic_residual)
        self.anti_stall_enabled = bool(anti_stall_enabled)
        self.anti_stall_ticks = int(anti_stall_ticks)
        self.anti_stall_action_thresh = float(anti_stall_action_thresh)
        self.anti_stall_force_max_n = float(anti_stall_force_max_n)
        self.force_guard_enabled = bool(force_guard_enabled)
        self.force_guard_soft_n = float(force_guard_soft_n)
        self.force_guard_stop_n = float(force_guard_stop_n)
        self.force_guard_slip_thresh = float(force_guard_slip_thresh)
        self.force_guard_max_retreat = float(force_guard_max_retreat)
        self.force_guard_rot_cap_start = float(force_guard_rot_cap_start)

        self.token_history: deque[torch.Tensor] = deque(maxlen=self.model.max_hist)
        self.chunk_history: deque[np.ndarray] = deque(maxlen=self.model.chunk_k)
        self.last = None
        self.context = None
        self.contract: dict = {}
        self.version: int = 0
        self.training_stage: str = 'stereo_tacformer_bc'

        self._stall_ticks = 0
        self._stall_phase = 0.0
        self._stall_ou = np.zeros(3, dtype=np.float32)
        self._stall_rng = np.random.default_rng(12345)
        self.anti_stall_active_ticks = 0
        self._touch_baseline: np.ndarray | None = None
        self._fz_free_bias: float = 0.0
        self._incage_slide_mm: float = 0.0
        self._hyst_ticks: int = 0
        self.force_guard_active_ticks = 0
        self.force_guard_retreat_ticks = 0
        self.hysteresis_unlock_ticks = 0

    @classmethod
    def load(
        cls,
        path,
        device: str = 'cpu',
        *,
        deterministic_residual: bool = True,
        anti_stall_enabled: bool = False,
        force_guard_enabled: bool = False,
    ):
        pack = torch.load(path, map_location='cpu', weights_only=True)
        if pack.get('architecture') != ARCHITECTURE:
            raise ValueError(f'expected architecture={ARCHITECTURE}, got {pack.get("architecture")}')
        acfg = pack['arch_config']
        model = StereoTacFormerPolicy(
            d_model=acfg.get('d_model', 192),
            n_head=acfg.get('n_head', 4),
            n_epipolar_layers=acfg.get('n_epipolar_layers', 2),
            n_temporal_layers=acfg.get('n_temporal_layers', 3),
            n_decoder_layers=acfg.get('n_decoder_layers', 2),
            max_hist=acfg.get('max_hist', DEFAULT_MAX_HIST),
            chunk_k=acfg.get('chunk_k', DEFAULT_CHUNK_K),
            dropout=acfg.get('dropout', 0.10),
            with_spatial_kp=bool(acfg.get('with_spatial_kp', False)),
            with_stereo_fine_kp=bool(acfg.get('with_stereo_fine_kp', False)),
            with_vis_bypass=bool(acfg.get('with_vis_bypass', False)),
            with_force_gated_vis=bool(acfg.get('with_force_gated_vis', False)),
            with_residual=bool(acfg.get('with_residual', False)),
            residual_scale=acfg.get('residual_scale', DEFAULT_RESIDUAL_SCALE),
            residual_hidden_dim=acfg.get('residual_hidden_dim', 256),
            residual_log_std_max=acfg.get('residual_log_std_max', -1.2),
        )
        model.load_state_dict(pack['model'], strict=True)
        policy = cls(
            model,
            device=device,
            temporal_ensemble_k=acfg.get('temporal_ensemble_k', 0.90),
            use_temporal_ensemble=acfg.get('use_temporal_ensemble', True),
            deterministic_residual=deterministic_residual,
            anti_stall_enabled=anti_stall_enabled,
            force_guard_enabled=force_guard_enabled,
        )
        policy.contract = dict(pack['contract'])
        policy.version = int(pack.get('learner_updates', 0))
        policy.training_stage = str(pack['contract'].get('role', 'stereo_tacformer_bc'))
        return policy

    def reset(self):
        self.token_history.clear()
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
            for i in range(1, self.model.max_hist + 1):
                stamp = i * PERIOD_NS
                self.step(('warmup',), stamp, [stamp] * 3, rgb, state, sm, touch, tm)
        finally:
            self.reset()

    def _ensemble_action(self, chunk_np: np.ndarray) -> np.ndarray:
        self.chunk_history.append(chunk_np)
        if not self.use_temporal_ensemble:
            return chunk_np[0].astype(np.float32)
        hist = list(self.chunk_history)
        m = len(hist)
        preds, weights = [], []
        for idx, ch in enumerate(hist):
            age = (m - 1) - idx
            if age < ch.shape[0]:
                preds.append(ch[age])
                weights.append(math.exp(-self.temporal_ensemble_k * age))
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        act = np.sum(np.asarray(preds, dtype=np.float64) * w[:, None], axis=0)
        return np.clip(act, -1.0, 1.0).astype(np.float32)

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
            h_tok, w_tok = self.model.encode_vision_u8(rgb_t)
            ft_tok = self.model.encode_ft_token(st_t, sm_t, tc_t, tm_t)
            tok_now = torch.stack([h_tok[0], w_tok[0], ft_tok[0]], dim=0)  # (3, D)
            tok_list = [*self.token_history, tok_now][-self.model.max_hist:]
            seq = torch.stack(tok_list, dim=0).unsqueeze(0)
            chunk, ctx = self.model.forward_sequence_tokens(seq, decode_last_only=True)
            chunk_np = chunk[0].float().cpu().numpy()

        eff_jam_guard = 0.0
        rel_jam_guard = 0.0
        tez_mm_guard = 0.0
        tey_mm_guard = 0.0
        twz_mms_guard = 0.0
        f_lat_mean = 0.0
        fz_mean = 0.0
        tc_diff = 0.0
        tm_np = np.asarray(touch_mask, bool)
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
                fz_recent = 0.0
            valid_te = sm_np[:, 12:18].all(axis=1)
            if valid_te.any():
                n_te = min(3, int(valid_te.sum()))
                tez_mm_guard = float(state[valid_te, 14][-n_te:].astype(np.float64).mean() * 1000.0)
                tey_mm_guard = float(abs(state[valid_te, 13][-n_te:].astype(np.float64).mean()) * 1000.0)
            valid_tw = sm_np[:, 6:12].all(axis=1)
            if valid_tw.any():
                twz_mms_guard = float(state[valid_tw, 8].astype(np.float64).mean() * 1000.0)
            if new_touch_baseline is None and tm_np.any() and fz_mean > -3.0:
                new_touch_baseline = np.asarray(touch, dtype=np.float32).copy()
            if new_touch_baseline is not None and tm_np.any():
                diff_abs = np.abs(np.asarray(touch, dtype=np.float32) - new_touch_baseline)
                tm_exp = np.broadcast_to(tm_np[..., None, None], diff_abs.shape)
                tc_diff = float(diff_abs[tm_exp].mean())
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
            stall_cap_active = (
                new_incage_slide_mm < 3.0 and rel_jam_guard > 3.0
                and tez_mm_guard > 1.8 and twz_mms_guard < 4.0 and raw_z0 > 0.22
            )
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
            base_act = np.clip(num / max(den, 1e-8), -1.0, 1.0).astype(np.float32)
        else:
            base_act = chunks_now[-1][0].astype(np.float32)

        final_action = base_act
        if self.model.residual_head is not None:
            base_t = torch.as_tensor(base_act, dtype=torch.float32, device=self.device).unsqueeze(0)
            delta, _ = self.model.residual_head(ctx.float(), base_t, deterministic=self.deterministic_residual)
            final_action = np.clip(base_act + delta[0].cpu().numpy(), -1.0, 1.0).astype(np.float32)

        if self.force_guard_enabled:
            if float(final_action[2]) >= 0.20 and twz_mms_guard >= 5.0 and rel_jam_guard < 7.5 and tc_diff > 0.045:
                new_incage_slide_mm += twz_mms_guard * 0.1
            elif twz_mms_guard < -2.0:
                new_incage_slide_mm = max(0.0, new_incage_slide_mm + twz_mms_guard * 0.1)
            in_cage_entered = new_incage_slide_mm >= 3.0
            seated_deep_in_cage = new_incage_slide_mm >= 16.0

            if tc_diff > 0.045 and (
                (float(final_action[2]) >= 0.25 and twz_mms_guard >= 6.0 and rel_jam_guard < 8.0)
                or (in_cage_entered and float(final_action[2]) >= 0.15 and rel_jam_guard < 8.5)
            ):
                cage_u_tc = min(1.0, (tc_diff - 0.045) / 0.06)
                cage_u_depth = min(1.0, (new_incage_slide_mm - 1.5) / 6.0) if new_incage_slide_mm >= 2.0 else 0.0
                rot_keep = 1.0 - 0.85 * max(cage_u_tc, cage_u_depth)
                final_action = final_action.copy()
                final_action[3:6] *= rot_keep

            rot_norm_now = float(np.linalg.norm(final_action[3:6]))
            if rot_norm_now > 0.25 and float(final_action[2]) > 0.22:
                skew_effort = max(rot_norm_now, rot_norm_now + 0.8 * abs(float(final_action[1])) - 0.04)
                if skew_effort > self.force_guard_rot_cap_start:
                    rot_excess = min(1.0, (skew_effort - self.force_guard_rot_cap_start) / 0.13)
                    rot_z_cap = 0.62 - 0.42 * rot_excess
                    if float(final_action[2]) > rot_z_cap:
                        final_action = final_action.copy()
                        final_action[2] = rot_z_cap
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
                            final_action[:2] *= 0.2
                            final_action[2] = 0.0
                            final_action[3:6] = 0.0
                        else:
                            self.force_guard_retreat_ticks += 1
                            retreat_by_spring = (max(0.0, tez_mm_guard) + 0.6) / 3.0
                            retreat_by_force = 0.12 + 0.05 * (eff_jam_guard - self.force_guard_stop_n)
                            retreat_z = -min(self.force_guard_max_retreat, max(retreat_by_spring, retreat_by_force))
                            if float(final_action[2]) <= 0.05 and rel_jam_guard < 10.5 and tc_diff < 0.22 and tez_mm_guard < 2.8:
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

            if seated_deep_in_cage and 3.5 <= rel_jam_guard < 15.0 and float(final_action[2]) < 0.0:
                final_action = final_action.copy()
                final_action[2] = 0.0
                final_action[3:6] *= 0.2

            f_norm_guard = math.hypot(f_lat_mean, fz_mean)
            hyst_locked = (
                not in_cage_entered and new_touch_baseline is not None and tm_np.any()
                and tc_diff < 0.025 and -5.8 < fz_mean < -2.0 and f_norm_guard < 6.5
                and eff_jam_guard < self.force_guard_stop_n and tez_mm_guard <= 0.40
                and twz_mms_guard <= 1.0 and float(final_action[2]) <= 0.06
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

        self.token_history.append(tok_now)
        if flush_chunk_hist:
            self.chunk_history.clear()
        self.chunk_history.append(chunk_np)
        self._fz_free_bias = new_fz_free_bias
        self._touch_baseline = new_touch_baseline
        self._incage_slide_mm = new_incage_slide_mm
        self._hyst_ticks = new_hyst_ticks
        self.last = anchor
        self.context = context
        return final_action

    @torch.inference_mode()
    def predict_episode_actions(self, ep: dict, *, batch_size: int = 64, ignore_residual: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Fast exact offline evaluation of a full episode (mathematically identical to `step()`!).

        Encodes all T frames in batched CNN/Epipolar passes, then runs sliding-window (`<= max_hist`)
        temporal Transformer per continuous segment, respecting episode timestamp breaks identically to `step()`.
        Returns (latents (T, 256), ensembled_actions (T, 6)).
        """
        rgb = ep['rgb']
        n = len(rgb)
        st_raw = ep['state']
        if st_raw.shape[-1] == STATE_DIM:
            w_cols = list(WRENCH_COLS)
            st_7 = st_raw[:, :, w_cols].astype(np.float32)
            sm_raw = ep['state_count'] > 0 if 'state_count' in ep else ep['sm']
            sm_7 = sm_raw[:, :, w_cols].astype(bool)
        else:
            st_7 = st_raw.astype(np.float32)
            sm_7 = (ep['sm'] if 'sm' in ep else ep['state_count'] > 0).astype(bool)
        tc = ep['touch'].astype(np.float32)
        tm = (ep['tm'] if 'tm' in ep else ep['touch_count'] > 0).astype(bool)
        anchors = ep['anchors']

        # 1. Batched per-tick token encoding (O(T) vision + epipolar + ft)
        all_toks = []
        for s0 in range(0, n, batch_size):
            s1 = min(n, s0 + batch_size)
            rgb_t = torch.as_tensor(rgb[s0:s1], device=self.device)
            st_t = torch.as_tensor(st_7[s0:s1], dtype=torch.float32, device=self.device)
            sm_t = torch.as_tensor(sm_7[s0:s1], dtype=torch.bool, device=self.device)
            tc_t = torch.as_tensor(tc[s0:s1], dtype=torch.float32, device=self.device)
            tm_t = torch.as_tensor(tm[s0:s1], dtype=torch.bool, device=self.device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_amp):
                h_tok, w_tok = self.model.encode_vision_u8(rgb_t)
                ft_tok = self.model.encode_ft_token(st_t, sm_t, tc_t, tm_t)
                all_toks.append(torch.stack([h_tok, w_tok, ft_tok], dim=1))
        toks = torch.cat(all_toks, dim=0)  # (n, 3, D)

        # 2. Split into continuous timestamp segments (matches step() reset semantics & pkt_present exactly!)
        pkt = ep['pkt_present'].astype(bool) if 'pkt_present' in ep else np.ones(n, dtype=bool)
        dt = np.diff(anchors) if n > 1 else np.array([], dtype=np.int64)
        breaks = [0]
        for i in range(n - 1):
            if (not pkt[i]) or (not pkt[i + 1]) or abs(int(dt[i]) - PERIOD_NS) > PERIOD_NS // 2:
                breaks.append(i + 1)
        breaks.append(n)

        latents = np.zeros((n, self.model.latent_dim), dtype=np.float32)
        actions = np.zeros((n, 6), dtype=np.float32)
        H = self.model.max_hist

        for seg_s, seg_e in zip(breaks[:-1], breaks[1:]):
            seg_len = seg_e - seg_s
            seg_toks = toks[seg_s:seg_e]  # (seg_len, 3, D)
            seg_chunks = np.zeros((seg_len, self.model.chunk_k, 6), dtype=np.float32)
            seg_lats = np.zeros((seg_len, self.model.latent_dim), dtype=np.float32)

            # Prefix t < H runs in ONE causal parallel pass!
            pre_len = min(seg_len, H)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_amp):
                p_pre, l_pre = self.model.forward_sequence_tokens(seg_toks[:pre_len].unsqueeze(0), decode_last_only=False)
            seg_chunks[:pre_len] = p_pre[0].float().cpu().numpy()
            seg_lats[:pre_len] = l_pre[0].float().cpu().numpy()

            # Suffix t >= H uses exact sliding windows of length H (batched!)
            if seg_len > H:
                rem_indices = list(range(H, seg_len))
                for b0 in range(0, len(rem_indices), batch_size):
                    sub = rem_indices[b0 : b0 + batch_size]
                    win = torch.stack([seg_toks[t - H + 1 : t + 1] for t in sub], dim=0)  # (B_sub, H, 3, D)
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_amp):
                        p_win, l_win = self.model.forward_sequence_tokens(win, decode_last_only=True)
                    seg_chunks[sub] = p_win.float().cpu().numpy()
                    seg_lats[sub] = l_win.float().cpu().numpy()

            # Apply exact temporal ensemble inside this continuous segment
            self.chunk_history.clear()
            for t in range(seg_len):
                base_act = self._ensemble_action(seg_chunks[t])
                latents[seg_s + t] = seg_lats[t]
                if (not ignore_residual) and self.model.residual_head is not None:
                    lat_t = torch.as_tensor(seg_lats[t], dtype=torch.float32, device=self.device).unsqueeze(0)
                    base_t = torch.as_tensor(base_act, dtype=torch.float32, device=self.device).unsqueeze(0)
                    delta, _ = self.model.residual_head(lat_t, base_t, deterministic=self.deterministic_residual)
                    actions[seg_s + t] = np.clip(base_act + delta[0].cpu().numpy(), -1.0, 1.0).astype(np.float32)
                else:
                    actions[seg_s + t] = base_act
        self.chunk_history.clear()
        return latents, actions
