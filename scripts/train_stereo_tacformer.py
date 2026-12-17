"""Standalone training script for `StereoTacFormerPolicy` (Behavior Cloning base model).

Self-contained entry point operating directly on standard `native_episode.npz` run directories.
Trains the complete multimodal architecture:
  - Shared-weight stereo ResNet-18 (frozen BatchNorm) + 1D Horizontal Epipolar Cross-Attention
  - High-resolution 16x16 binocular stereo sub-pixel landmarks [xL, yL, xL-xR, yL-yR, 0.5*(yL+yR)]
  - Wrist ResNet-18 + multi-scale SpatialSoftmax + Cross-View Self-Attention
  - 100 Hz causal wrench + 2x2 spatial dual-finger tactile tokenizer
  - 2.0s (20-tick @ 10 Hz) Block-Causal Multimodal Transformer with relative-time bias
  - Dual zero-latency bypasses: force reflex (`ft_skip`) + force-gated visual bypass (`vis_ft_gate * vis_skip`)
  - 2-layer ACT Action-Chunk Transformer Decoder (K=6) + training-only auxiliary contact & alignment heads

Usage:
  PYTHONPATH=src:. python scripts/train_stereo_tacformer.py \
      --run /path/to/run_dir_1 --run /path/to/run_dir_2 \
      --output models/stereo_tacformer_base.pt \
      --backbone /path/to/resnet18_weights.pt \
      --steps 10000 --batch-size 16 --device cuda
"""
import argparse
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from omi_hil_rl.a_insertion.multirate import PERIOD_NS
from omi_hil_rl.a_insertion.multirate.residual_worker import _load_native_npz
from omi_hil_rl.a_insertion.multirate.stereo_spatial import (
    DEFAULT_CHUNK_K,
    WRENCH_COLS,
    augment_stereo_consistent,
)
from omi_hil_rl.a_insertion.multirate.stereo_tacformer import (
    DEFAULT_MAX_HIST,
    StereoTacFormerPolicy,
    save_stereo_tacformer_checkpoint,
)

DEFAULT_ACTION_SCALE = [0.003, 0.003, 0.003, 0.008726646259971648, 0.008726646259971648, 0.008726646259971648]


def _pack_episode(ep: dict, *, only_human: bool = False) -> dict | None:
    """Convert raw `native_episode.npz` dict into 6-step action chunks & continuous segment boundaries."""
    rgb = np.asarray(ep['rgb'], dtype=np.uint8)
    n = len(rgb)
    if n < 4:
        return None
    w_cols = list(WRENCH_COLS)
    st = np.asarray(ep['state'][:, :, w_cols], dtype=np.float32)
    sm_raw = ep['state_count'] > 0 if 'state_count' in ep else ep['sm']
    sm = np.asarray(sm_raw[:, :, w_cols], dtype=bool)
    tc = np.asarray(ep['touch'], dtype=np.float32)
    tm = np.asarray(ep['touch_count'] > 0 if 'touch_count' in ep else ep['tm'], dtype=bool)
    anchors = np.asarray(ep['anchors'], dtype=np.int64)
    actions = np.asarray(ep['actions'], dtype=np.float32)
    pkt = np.asarray(ep.get('pkt_present', np.ones(n, dtype=bool)), dtype=bool)
    rec_ok = np.asarray(ep.get('receipt_ok', np.ones(n, dtype=bool)), dtype=bool)
    human = np.asarray(ep.get('human', np.ones(n, dtype=bool)), dtype=bool)

    cont = np.zeros(max(0, n - 1), dtype=bool)
    if n > 1:
        cont = (np.abs(np.diff(anchors) - PERIOD_NS) <= PERIOD_NS // 2) & pkt[:-1] & pkt[1:]

    seg_start = np.zeros(n, dtype=np.int64)
    cur_s = 0
    for t in range(1, n):
        if not cont[t - 1]:
            cur_s = t
        seg_start[t] = cur_s

    chunk_y = np.zeros((n, DEFAULT_CHUNK_K, 6), dtype=np.float32)
    chunk_m = np.zeros((n, DEFAULT_CHUNK_K), dtype=bool)
    valid_tick = pkt & rec_ok & (human if only_human else True)
    for t in range(n):
        if not valid_tick[t]:
            continue
        for k in range(DEFAULT_CHUNK_K):
            j = t + k
            if j >= n or seg_start[j] != seg_start[t] or not valid_tick[j]:
                break
            chunk_y[t, k] = actions[j]
            chunk_m[t, k] = True

    valid_i = np.flatnonzero(chunk_m[:, 0])
    if len(valid_i) == 0:
        return None

    fz_all = st[:, :, 2].mean(axis=1)
    next_jam = np.zeros(n, dtype=np.float32)
    next_val = np.zeros(n, dtype=bool)
    for t in range(n - 1):
        if seg_start[t + 1] == seg_start[t]:
            next_jam[t] = float(max(0.0, -fz_all[t + 1]))
            next_val[t] = True

    align_val = chunk_m.all(axis=1) & (fz_all > -5.0)
    align_tgt = (chunk_y[:, :, [0, 1, 2, 4]].sum(axis=1) / 3.0).astype(np.float32)

    return dict(
        rgb=rgb, state=st, sm=sm, touch=tc, tm=tm, anchors=anchors,
        chunk_y=chunk_y, chunk_m=chunk_m, valid_i=valid_i, seg_start=seg_start,
        next_jam=next_jam, next_val=next_val, align_tgt=align_tgt, align_val=align_val,
    )


def load_episodes_from_runs(run_dirs: list[Path], *, only_human: bool = False) -> list[dict]:
    episodes = []
    for rdir in run_dirs:
        ep_root = rdir / 'episodes' if (rdir / 'episodes').is_dir() else rdir
        for npz_path in sorted(ep_root.glob('*/native_episode.npz')):
            ep_raw, meta = _load_native_npz(npz_path)
            if meta.get('evaluation_only') or meta.get('training_excluded'):
                continue
            if not bool(ep_raw.get('success', False)):
                continue
            packed = _pack_episode(ep_raw, only_human=only_human)
            if packed is not None:
                episodes.append(packed)
    return episodes


def compute_norm_stats(episodes: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s_vals, t_vals = [], []
    for ep in episodes:
        st, sm = ep['state'], ep['sm']
        if sm.any():
            s_vals.append(st[sm.all(-1)] if sm.all(-1).any() else st.reshape(-1, 7))
        tc, tm = ep['touch'], ep['tm']
        if tm.any():
            # Per-finger per-channel mean/std
            t_vals.append(tc.mean(axis=(-1, -2)))  # (N, 3, 2, 5)
    s_cat = np.concatenate(s_vals, axis=0) if s_vals else np.zeros((1, 7), dtype=np.float32)
    s_mean = s_cat.mean(axis=0).astype(np.float32)
    s_std = np.maximum(s_cat.std(axis=0), 1e-3).astype(np.float32)
    s_mean[6] = 0.0
    s_std[6] = 1.0  # preserve binary force_trusted flag

    if t_vals:
        t_cat = np.concatenate(t_vals, axis=0).reshape(-1, 2, 5)
        t_mean = t_cat.mean(axis=0).astype(np.float32)
        t_std = np.maximum(t_cat.std(axis=0), 1e-3).astype(np.float32)
    else:
        t_mean = np.zeros((2, 5), dtype=np.float32)
        t_std = np.ones((2, 5), dtype=np.float32)
    return s_mean, s_std, t_mean, t_std


class CausalWindowSampler:
    """Right-aligned 2.0s contiguous causal window sampler with anchor-dominated supervision."""

    def __init__(self, episodes: list[dict], *, win_len: int = DEFAULT_MAX_HIST):
        self.episodes = episodes
        self.win_len = int(win_len)
        pairs = []
        for ei, ep in enumerate(episodes):
            for t in ep['valid_i']:
                pairs.append((ei, int(t)))
        self.index = np.asarray(pairs, dtype=np.int64)
        self.ep_valid_mask = []
        for ep in episodes:
            vm = np.zeros(len(ep['rgb']), dtype=bool)
            vm[ep['valid_i']] = True
            self.ep_valid_mask.append(vm)

    def sample(self, bs: int, rng: np.random.Generator, device: str):
        L = self.win_len
        pick = rng.integers(0, len(self.index), size=bs)

        rgb = np.zeros((bs, L, 3, 3, 128, 128), dtype=np.uint8)
        st = np.zeros((bs, L, 10, 7), dtype=np.float32)
        sm = np.zeros((bs, L, 10, 7), dtype=bool)
        tc = np.zeros((bs, L, 3, 2, 5, 16, 24), dtype=np.float32)
        tm = np.zeros((bs, L, 3, 2, 5), dtype=bool)
        cy = np.zeros((bs, L, DEFAULT_CHUNK_K, 6), dtype=np.float32)
        cm = np.zeros((bs, L, DEFAULT_CHUNK_K), dtype=bool)
        tick_valid = np.zeros((bs, L), dtype=bool)
        sup_w = np.zeros((bs, L), dtype=np.float32)
        next_jam = np.zeros((bs, L), dtype=np.float32)
        next_val = np.zeros((bs, L), dtype=bool)
        align_tgt = np.zeros((bs, L, 4), dtype=np.float32)
        align_val = np.zeros((bs, L), dtype=bool)

        for b, k in enumerate(pick):
            ei, t_anc = int(self.index[k, 0]), int(self.index[k, 1])
            ep = self.episodes[ei]
            seg_s = int(ep['seg_start'][t_anc])
            t0 = max(seg_s, t_anc - L + 1)
            sl_len = t_anc - t0 + 1
            dst0 = L - sl_len

            rgb[b, dst0:] = ep['rgb'][t0 : t_anc + 1]
            st[b, dst0:] = ep['state'][t0 : t_anc + 1]
            sm[b, dst0:] = ep['sm'][t0 : t_anc + 1]
            tc[b, dst0:] = ep['touch'][t0 : t_anc + 1]
            tm[b, dst0:] = ep['tm'][t0 : t_anc + 1]
            cy[b, dst0:] = ep['chunk_y'][t0 : t_anc + 1]
            cm[b, dst0:] = ep['chunk_m'][t0 : t_anc + 1]
            tick_valid[b, dst0:] = True
            next_jam[b, dst0:] = ep['next_jam'][t0 : t_anc + 1]
            next_val[b, dst0:] = ep['next_val'][t0 : t_anc + 1]
            align_tgt[b, dst0:] = ep['align_tgt'][t0 : t_anc + 1]
            align_val[b, dst0:] = ep['align_val'][t0 : t_anc + 1]

            vm = self.ep_valid_mask[ei][t0 : t_anc + 1]
            w_sl = np.where(vm, 0.06, 0.0).astype(np.float32)
            if vm[-1]:
                w_sl[-1] = 1.65
            sup_w[b, dst0:] = w_sl

        return (
            torch.from_numpy(rgb).to(device, non_blocking=True),
            torch.from_numpy(st).to(device, non_blocking=True),
            torch.from_numpy(sm).to(device, non_blocking=True),
            torch.from_numpy(tc).to(device, non_blocking=True),
            torch.from_numpy(tm).to(device, non_blocking=True),
            torch.from_numpy(cy).to(device, non_blocking=True),
            torch.from_numpy(cm).to(device, non_blocking=True),
            torch.from_numpy(tick_valid).to(device, non_blocking=True),
            torch.from_numpy(sup_w).to(device, non_blocking=True),
            torch.from_numpy(next_jam).to(device, non_blocking=True),
            torch.from_numpy(next_val).to(device, non_blocking=True),
            torch.from_numpy(align_tgt).to(device, non_blocking=True),
            torch.from_numpy(align_val).to(device, non_blocking=True),
        )


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.copy_(b)


def compute_training_loss(model: StereoTacFormerPolicy, batch, *, head_pad: int = 4, wrist_pad_xy=(4, 4)):
    rgb_u8, st, sm, tc, tm, chunk_y, chunk_m, tick_valid, sup_w, next_jam, next_val, align_tgt, align_val = batch
    B, T = rgb_u8.shape[:2]
    dev = rgb_u8.device

    rgb = augment_stereo_consistent(rgb_u8.float() / 255.0, pad=head_pad, wrist_pad_xy=wrist_pad_xy)
    rgb_norm = (rgb - model.rgb_mean.view(1, 1, 1, 3, 1, 1)) / model.rgb_std.view(1, 1, 1, 3, 1, 1)

    # Light sensor-bias jitter on wrench (zeroing invalid slots)
    st_aug = st.clone()
    bias = torch.randn(B, 1, 1, 6, device=dev) * torch.tensor([0.35, 0.35, 0.45, 0.06, 0.06, 0.06], device=dev)
    st_aug[:, :, :, :6] = torch.where(sm[:, :, :, :6], st_aug[:, :, :, :6] + bias, 0.0)

    fz_orig = st[:, :, :, 2].mean(dim=-1)
    # 10% counterfactual heavy-jam force injection (>= 8.6N) on anchor tick to train `vis_ft_gate`
    cf_elig = tick_valid[:, -1] & (fz_orig[:, -1] > -3.5) & (chunk_y[:, -1, 0, 2] > 0.05) & (torch.rand(B, device=dev) < 0.10)
    cf_mask = torch.zeros((B, T), device=dev, dtype=torch.bool)
    cf_mask[:, -1] = cf_elig
    if cf_elig.any():
        cf_fz = -torch.empty((B,), device=dev, dtype=st_aug.dtype).uniform_(8.6, 14.5)
        ramp = torch.linspace(0.80, 1.0, 10, device=dev, dtype=st_aug.dtype).view(1, 10)
        st_aug[cf_elig, -1, :, 2] = cf_fz[cf_elig].unsqueeze(1) * ramp

    # Past-frame visual dropout + single-view dropout
    tok_valid = tick_valid.unsqueeze(-1).expand(B, T, 3).clone()
    if T > 1:
        r_past = torch.rand(B, T - 1, device=dev)
        pv = tick_valid[:, :-1]
        db = (r_past < 0.18) & pv
        dw = (r_past >= 0.18) & (r_past < 0.26) & pv
        dh = (r_past >= 0.26) & (r_past < 0.32) & pv
        tok_valid[:, :-1, 0] &= ~(db | dh)
        tok_valid[:, :-1, 1] &= ~(db | dw)

    r_cur = torch.rand(B, device=dev)
    cv = tick_valid[:, -1] & (~cf_elig)
    tok_valid[:, -1, 1] &= ~((r_cur < 0.08) & cv)
    tok_valid[:, -1, 0] &= ~((r_cur >= 0.08) & (r_cur < 0.14) & cv)

    ret_drop = (fz_orig < -2.8) & (chunk_y[:, :, 0, 2] < -0.015) & tick_valid & (~cf_mask) & (torch.rand(B, T, device=dev) < 0.15)
    tok_valid[:, :, 0] &= ~ret_drop
    tok_valid[:, :, 1] &= ~ret_drop

    pred, ctx, aux = model.forward_window(rgb_norm, st_aug, sm, tc, tm, token_valid=tok_valid, decode_last_only=False)

    y = chunk_y[:, :, : model.chunk_k]
    non_cf = ~cf_mask
    m = chunk_m[:, :, : model.chunk_k] & (sup_w > 0).unsqueeze(-1) & non_cf.unsqueeze(-1)
    tw = sup_w.unsqueeze(-1).unsqueeze(-1)
    y0 = y[:, :, 0]

    axis_w = torch.tensor([1.38, 1.48, 1.08, 1.25, 1.72, 1.10], device=dev).view(1, 1, 1, 6)
    step_w = torch.tensor([1.65, 1.0, 0.85, 0.72, 0.61, 0.52], device=dev).view(1, 1, -1, 1)
    w_full = m.unsqueeze(-1).float() * tw * step_w * axis_w
    loss_huber = (F.smooth_l1_loss(pred, y, beta=0.04, reduction='none') * w_full).sum() / w_full.sum().clamp_min(1.0)

    m_pair = (m[:, :, 1:] & m[:, :, :-1]).unsqueeze(-1).float() * tw
    loss_delta = (
        F.smooth_l1_loss(pred[:, :, 1:] - pred[:, :, :-1], y[:, :, 1:] - y[:, :, :-1], beta=0.04, reduction='none') * m_pair
    ).sum() / m_pair.sum().clamp_min(1.0) / 6.0

    m2 = (m[:, :, 2:] & m[:, :, 1:-1] & m[:, :, :-2]).unsqueeze(-1).float() * tw
    dd_pred = pred[:, :, 2:] - 2.0 * pred[:, :, 1:-1] + pred[:, :, :-2]
    loss_accel = (dd_pred.square() * m2).sum() / m2.sum().clamp_min(1.0) / 6.0

    # Dual-boundary force compliance: normal latch seating (4.2..5.9N) vs heavy jam (>= 7.2N / CF >= 8.6N)
    latch_m = (fz_orig <= -4.2) & (fz_orig >= -5.9) & (y0[:, :, 2] >= 0.04) & m[:, :, 0]
    loss_latch = (
        (F.relu(0.115 - pred[latch_m, 0, 2]).square() * sup_w[latch_m]).sum() / sup_w[latch_m].sum().clamp_min(1e-4)
        if latch_m.any() else torch.zeros((), device=dev, dtype=loss_huber.dtype)
    )

    jam_ret = (fz_orig < -2.5) & (y0[:, :, 2] < -0.015) & m[:, :, 0]
    loss_jam = (
        (F.relu(pred[jam_ret, 0, 2] + 0.030).square() * sup_w[jam_ret]).sum() / sup_w[jam_ret].sum().clamp_min(1e-4)
        if jam_ret.any() else torch.zeros((), device=dev, dtype=loss_huber.dtype)
    )

    hf_m = (fz_orig < -7.2) & tick_valid & non_cf
    if hf_m.any():
        sev = (torch.relu((-fz_orig[hf_m]) - 7.2) / 3.5).clamp(0.25, 2.5)
        tgt_ceil = torch.where(fz_orig[hf_m] < -8.0, torch.full_like(sev, -0.05), torch.zeros_like(sev))
        loss_soft = (sev * F.relu(pred[hf_m, :2, 2] - tgt_ceil.unsqueeze(-1)).square().mean(dim=-1)).sum() / sev.sum().clamp_min(1.0)
    else:
        loss_soft = torch.zeros((), device=dev, dtype=loss_huber.dtype)

    loss_cf = F.relu(pred[cf_mask, :2, 2] + 0.08).square().mean() if cf_elig.any() else torch.zeros((), device=dev, dtype=loss_huber.dtype)

    # Conditional false-push guard on misaligned, contacting, or retreating frames
    misaligned = (y0[:, :, :2].norm(dim=-1) > 0.055) | (y0[:, :, 3:6].norm(dim=-1) > 0.055) | (y0[:, :, 2] < -0.005) | (fz_orig < -1.5)
    slow_guard = (y0[:, :, 2] <= 0.017) & misaligned & m[:, :, 0]
    loss_fpush = (
        (F.relu(pred[slow_guard, 0, 2] - 0.042).square() * sup_w[slow_guard]).sum() / sup_w[slow_guard].sum().clamp_min(1e-4)
        if slow_guard.any() else torch.zeros((), device=dev, dtype=loss_huber.dtype)
    )

    # Auxiliary next-tick contact/resistance + future 0.6s cumulative alignment heads (0 ms at inference)
    nv = next_val & tick_valid & non_cf
    if nv.any():
        tgt_jam = (next_jam[nv] / 8.0).clamp(0.0, 2.0)
        tgt_con = (next_jam[nv] >= 1.5).float()
        loss_aux_c = F.smooth_l1_loss(aux[nv, 0], tgt_jam, beta=0.1) + 0.5 * F.binary_cross_entropy_with_logits(aux[nv, 1], tgt_con)
    else:
        loss_aux_c = torch.zeros((), device=dev, dtype=loss_huber.dtype)

    av = align_val & tick_valid & non_cf
    loss_aux_a = (
        F.smooth_l1_loss(model.aux_align_head(ctx[av]), align_tgt[av], beta=0.15)
        if (av.any() and hasattr(model, 'aux_align_head')) else torch.zeros((), device=dev, dtype=loss_huber.dtype)
    )

    total = (
        loss_huber
        + 0.16 * loss_delta
        + 0.25 * loss_accel
        + 2.80 * loss_jam
        + 1.40 * loss_soft
        + 0.85 * loss_cf
        + 0.85 * loss_latch
        + 0.60 * loss_fpush
        + 0.08 * loss_aux_c
        + 0.10 * loss_aux_a
    )
    return total, float(loss_huber.detach()), float(loss_aux_a.detach())


def main():
    ap = argparse.ArgumentParser(description='Train StereoTacFormerPolicy from native_episode.npz runs.')
    ap.add_argument('--run', type=Path, action='append', required=True, help='Run directory containing episodes/*/native_episode.npz')
    ap.add_argument('--output', type=Path, required=True, help='Output checkpoint path (.pt)')
    ap.add_argument('--backbone', type=Path, default=None, help='Optional pretrained ImageNet ResNet-18 state_dict path')
    ap.add_argument('--profile-sha256', default='deb56546b9b33aa20b5b33b63325d9f7ffaf0dc91f7e6d343285eb6ef09ef65e')
    ap.add_argument('--timing-sha256', default='66b0cb6bf621e5b0780508e4e3c5c0823c22d795d4ac83da91eb467123b2b736')
    ap.add_argument('--only-human', action='store_true', help='Restrict training samples to human-operated ticks only')
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--warmup-steps', type=int, default=350)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=2.5e-4)
    ap.add_argument('--backbone-lr', type=float, default=6.0e-5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    episodes = load_episodes_from_runs(args.run, only_human=args.only_human)
    if not episodes:
        raise SystemExit('No valid successful native_episode.npz files found in --run directories.')
    sampler = CausalWindowSampler(episodes, win_len=DEFAULT_MAX_HIST)
    s_mean, s_std, t_mean, t_std = compute_norm_stats(episodes)
    print(f'Loaded {len(episodes)} episodes ({len(sampler.index)} valid ticks)', flush=True)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = StereoTacFormerPolicy(
        d_model=192, n_head=4, n_epipolar_layers=2, n_temporal_layers=3, n_decoder_layers=2,
        max_hist=DEFAULT_MAX_HIST, chunk_k=DEFAULT_CHUNK_K, dropout=0.10,
        with_spatial_kp=True, with_stereo_fine_kp=True, with_vis_bypass=True, with_force_gated_vis=True,
        backbone_path=args.backbone,
    ).to(args.device)
    model.s_mean.copy_(torch.as_tensor(s_mean, dtype=torch.float32, device=args.device))
    model.s_std.copy_(torch.as_tensor(s_std, dtype=torch.float32, device=args.device))
    model.t_mean.copy_(torch.as_tensor(t_mean, dtype=torch.float32, device=args.device))
    model.t_std.copy_(torch.as_tensor(t_std, dtype=torch.float32, device=args.device))
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    vis_p, trf_p = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ('head_backbone.' in pname or 'wrist_backbone.' in pname) and any(
            k in pname for k in ('.conv1.', '.layer1.', '.layer2.', '.layer3.')
        ):
            vis_p.append(p)
        else:
            trf_p.append(p)

    opt = torch.optim.AdamW([
        {'params': trf_p, 'lr': args.lr, 'weight_decay': 1e-2},
        {'params': vis_p, 'lr': args.backbone_lr, 'weight_decay': 1e-4},
    ])

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = str(args.device).startswith('cuda')

    model.train()
    t0 = time.time()
    log_every = max(1, min(500, args.steps // 10))
    for step in range(1, args.steps + 1):
        batch = sampler.sample(args.batch_size, rng, args.device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            loss, lh, laa = compute_training_loss(model, batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        ema_decay = min(0.996, 0.90 + 0.096 * (step / max(1.0, min(800.0, args.steps * 0.2))))
        update_ema(ema_model, model, ema_decay)
        if step % log_every == 0 or step == args.steps:
            print(f'step {step:5d}/{args.steps} tot={float(loss.detach()):.4f} huber={lh:.4f} aux_al={laa:.4f} elapsed={time.time()-t0:.1f}s', flush=True)

    ema_model.eval()
    arch_cfg = dict(
        d_model=192, n_head=4, n_epipolar_layers=2, n_temporal_layers=3, n_decoder_layers=2,
        max_hist=DEFAULT_MAX_HIST, chunk_k=DEFAULT_CHUNK_K, dropout=0.10,
        with_spatial_kp=True, with_stereo_fine_kp=True, with_vis_bypass=True, with_force_gated_vis=True,
        temporal_ensemble_k=0.90, use_temporal_ensemble=True, with_residual=False,
    )
    contract = dict(
        action_scale=DEFAULT_ACTION_SCALE,
        profile_sha256=args.profile_sha256,
        timing_sha256=args.timing_sha256,
        camera_order=['wrist', 'head_left', 'head_right'],
        role='stereo_tacformer_bc',
    )
    sha = save_stereo_tacformer_checkpoint(
        args.output,
        ema_model,
        contract=contract,
        arch_config=arch_cfg,
        provenance=dict(
            train_episodes=len(episodes),
            train_valid_samples=len(sampler.index),
            train_steps=args.steps,
            batch_size=args.batch_size,
            train_time_s=round(time.time() - t0, 1),
        ),
    )
    print(f'Saved {args.output} sha256={sha[:12]}...', flush=True)


if __name__ == '__main__':
    main()
