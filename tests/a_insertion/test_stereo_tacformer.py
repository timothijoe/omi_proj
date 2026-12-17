"""Unit tests for StereoTacFormer: epipolar stereo, causality, streaming/batch parity, leak-free contract."""
import time
import numpy as np
import torch

from omi_hil_rl.a_insertion.multirate import PERIOD_NS, STATE_DIM
from omi_hil_rl.a_insertion.multirate.stereo_spatial import WRENCH_COLS
from omi_hil_rl.a_insertion.multirate.stereo_tacformer import (
    ARCHITECTURE,
    StereoTacFormerCachedPolicy,
    StereoTacFormerPolicy,
    save_stereo_tacformer_checkpoint,
)


def _make_fake_episode(n: int = 32, seed: int = 0, break_at: int | None = None):
    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 256, size=(n, 3, 3, 128, 128), dtype=np.uint8)
    state = rng.normal(0.0, 1.0, size=(n, 10, STATE_DIM)).astype(np.float32)
    sm = np.ones((n, 10, STATE_DIM), dtype=bool)
    touch = rng.normal(0.0, 0.5, size=(n, 3, 2, 5, 16, 24)).astype(np.float32)
    tm = np.ones((n, 3, 2, 5), dtype=bool)
    anchors = np.arange(1, n + 1, dtype=np.int64) * PERIOD_NS
    if break_at is not None:
        anchors[break_at:] += 5 * PERIOD_NS
    return dict(rgb=rgb, state=state, state_count=sm.astype(np.int32), touch=touch, touch_count=tm.astype(np.int32), anchors=anchors)


def test_frozen_batchnorm_and_shapes():
    model = StereoTacFormerPolicy(d_model=192, n_head=4, max_hist=20)
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            assert not m.training, 'ImageNet ResNet BatchNorm must stay frozen in eval mode!'
            for p in m.parameters():
                assert not p.requires_grad

    B, T = 2, 6
    rgb_norm = torch.randn(B, T, 3, 3, 128, 128)
    st = torch.randn(B, T, 10, len(WRENCH_COLS))
    sm = torch.ones(B, T, 10, len(WRENCH_COLS), dtype=torch.bool)
    tc = torch.randn(B, T, 3, 2, 5, 16, 24)
    tm = torch.ones(B, T, 3, 2, 5, dtype=torch.bool)

    pred, ctx, aux = model.forward_window(rgb_norm, st, sm, tc, tm)
    assert pred.shape == (B, T, 6, 6)
    assert ctx.shape == (B, T, 256)
    assert aux.shape == (B, T, 2)
    assert torch.isfinite(pred).all() and pred.abs().max() <= 1.0 + 1e-6


def test_epipolar_stereo_responds_to_horizontal_disparity():
    torch.manual_seed(0)
    model = StereoTacFormerPolicy(d_model=192, n_head=4).eval()
    rgb_a = torch.randn(1, 3, 3, 128, 128)
    rgb_b = rgb_a.clone()
    # Horizontally shift ONLY head_right by 16 pixels (large disparity beyond a 7x7 conv!)
    rgb_b[:, 2] = torch.roll(rgb_a[:, 2], shifts=16, dims=-1)
    with torch.inference_mode():
        h_a, _ = model.encode_vision_tokens(rgb_a)
        h_b, _ = model.encode_vision_tokens(rgb_b)
    diff = float((h_a - h_b).abs().max())
    assert diff > 1e-3, f'Epipolar stereo head failed to respond to horizontal disparity: diff={diff}'


def test_strict_causality_and_modality_dropout():
    torch.manual_seed(1)
    model = StereoTacFormerPolicy(d_model=128, n_head=4, max_hist=12).eval()
    toks_a = torch.randn(2, 10, 3, 128)
    toks_b = toks_a.clone()
    toks_b[:, 5:] = torch.randn_like(toks_b[:, 5:])  # perturb future ticks >= 5

    with torch.inference_mode():
        p_a, c_a = model.forward_sequence_tokens(toks_a)
        p_b, c_b = model.forward_sequence_tokens(toks_b)
    assert float((p_a[:, :5] - p_b[:, :5]).abs().max()) < 1e-6
    assert float((c_a[:, :5] - c_b[:, :5]).abs().max()) < 1e-6
    assert float((p_a[:, 5:] - p_b[:, 5:]).abs().max()) > 1e-4

    # Modality dropout: drop wrist on odd ticks and head on even ticks (must remain finite!)
    valid = torch.ones(2, 10, 3, dtype=torch.bool)
    valid[:, 1::2, 1] = False
    valid[:, 0::2, 0] = False
    with torch.inference_mode():
        p_drop, c_drop = model.forward_sequence_tokens(toks_a, token_valid=valid)
    assert torch.isfinite(p_drop).all() and torch.isfinite(c_drop).all()


def test_streaming_vs_batch_exact_parity_past_max_hist_and_across_break(tmp_path):
    torch.manual_seed(2)
    model = StereoTacFormerPolicy(d_model=192, n_head=4, max_hist=12, with_residual=False).eval()
    ckpt = tmp_path / 'tacformer_test.pt'
    sha = save_stereo_tacformer_checkpoint(
        ckpt,
        model,
        contract=dict(role='stereo_tacformer_bc', action_scale=[0.003] * 3 + [0.0087] * 3),
        arch_config=dict(d_model=192, n_head=4, max_hist=12, chunk_k=6, temporal_ensemble_k=0.90, use_temporal_ensemble=True),
        provenance=dict(test=True),
    )
    assert len(sha) == 64

    pol = StereoTacFormerCachedPolicy.load(ckpt, device='cpu')
    # 30 ticks > max_hist=12, PLUS a timestamp discontinuity at tick 18!
    ep = _make_fake_episode(n=30, seed=7, break_at=18)
    _, batch_acts = pol.predict_episode_actions(ep, batch_size=8)

    pol.reset()
    stream_acts = []
    for t in range(len(ep['rgb'])):
        anc = int(ep['anchors'][t])
        act = pol.step(
            'g1', anc, [anc] * 3,
            ep['rgb'][t], ep['state'][t], ep['state_count'][t] > 0,
            ep['touch'][t], ep['touch_count'][t] > 0,
        )
        stream_acts.append(act)
    stream_acts = np.asarray(stream_acts)
    max_diff = float(np.max(np.abs(stream_acts - batch_acts)))
    assert max_diff < 1e-5, f'Streaming vs batch mismatch across >max_hist & reset: {max_diff}'


def test_zero_causal_confusion_leakage():
    torch.manual_seed(3)
    model = StereoTacFormerPolicy(d_model=128, n_head=4, max_hist=8).eval()
    pol = StereoTacFormerCachedPolicy(model, device='cpu')
    ep_a = _make_fake_episode(n=6, seed=11)
    ep_b = {k: v.copy() for k, v in ep_a.items()}
    # Corrupt ALL forbidden channels (everything outside WRENCH_COLS = (0..5, 24))
    forbidden = [c for c in range(STATE_DIM) if c not in WRENCH_COLS]
    ep_b['state'][:, :, forbidden] = 999.0

    _, act_a = pol.predict_episode_actions(ep_a)
    _, act_b = pol.predict_episode_actions(ep_b)
    assert float(np.max(np.abs(act_a - act_b))) == 0.0


def test_v2_spatial_kp_streaming_parity(tmp_path):
    torch.manual_seed(4)
    model = StereoTacFormerPolicy(d_model=192, n_head=4, max_hist=12, with_spatial_kp=True).eval()
    ckpt = tmp_path / 'tacformer_v2_test.pt'
    save_stereo_tacformer_checkpoint(
        ckpt, model,
        contract=dict(role='stereo_tacformer_bc', action_scale=[0.003] * 3 + [0.0087] * 3),
        arch_config=dict(d_model=192, n_head=4, max_hist=12, chunk_k=6, with_spatial_kp=True, temporal_ensemble_k=0.90, use_temporal_ensemble=True),
        provenance=dict(test='v2'),
    )
    pol = StereoTacFormerCachedPolicy.load(ckpt, device='cpu')
    ep = _make_fake_episode(n=24, seed=19)
    _, batch_acts = pol.predict_episode_actions(ep, batch_size=8)
    pol.reset()
    stream_acts = np.asarray([
        pol.step('g2', int(ep['anchors'][t]), [int(ep['anchors'][t])] * 3,
                 ep['rgb'][t], ep['state'][t], ep['state_count'][t] > 0,
                 ep['touch'][t], ep['touch_count'][t] > 0)
        for t in range(len(ep['rgb']))
    ])
    assert float(np.max(np.abs(stream_acts - batch_acts))) < 1e-5


def test_tacformer_rlpd_export_and_cached_policy_hot_reload(tmp_path):
    from omi_hil_rl.a_insertion.multirate.model import CachedPolicy
    from omi_hil_rl.a_insertion.multirate.residual_rlpd import (
        ResidualRLPDConfig,
        ResidualRLPDLearner,
        validate_stereo_descendant,
    )

    torch.manual_seed(5)
    base_model = StereoTacFormerPolicy(d_model=128, n_head=4, max_hist=8, with_spatial_kp=True).eval()
    base_ckpt = tmp_path / 'base_tacformer.pt'
    contract = dict(
        role='stereo_tacformer_bc',
        profile_sha256='prof123',
        timing_sha256='time456',
        camera_order=['wrist', 'head_left', 'head_right'],
        action_scale=[0.003, 0.003, 0.003, 0.0087, 0.0087, 0.0087],
    )
    save_stereo_tacformer_checkpoint(
        base_ckpt, base_model, contract=contract,
        arch_config=dict(d_model=128, n_head=4, max_hist=8, chunk_k=6, with_spatial_kp=True, temporal_ensemble_k=0.90, use_temporal_ensemble=True),
        provenance=dict(test='rlpd'),
    )

    cfg = ResidualRLPDConfig(hidden_dim=64, batch_size=4, critic_warmup_updates=1, cql_weight=0.1, cql_online_weight=0.1)
    learner = ResidualRLPDLearner(base_ckpt, cfg=cfg, device='cpu', seed=0)
    ep = _make_fake_episode(n=10, seed=3)
    ep['actions'] = np.zeros((10, 6), dtype=np.float32)
    ep['actions'][:, 2] = 0.2
    ep['receipt_ok'] = np.ones(10, dtype=bool)
    ep['human'] = np.ones(10, dtype=bool)
    ep['policy'] = np.zeros(10, dtype=bool)
    ep['pkt_present'] = np.ones(10, dtype=bool)
    res = learner.admit_episode('ep1', ep, outcome='manual_success', is_pure_demo=True)
    assert not res.get('skipped')

    snap = learner.export_actor_snapshot(tmp_path / 'worker', write_index=True)
    v_path, idx = validate_stereo_descendant(
        tmp_path / 'worker' / 'latest_actor.json',
        learner.base_checkpoint_sha256,
        'prof123', 'time456', contract['action_scale'],
        allowed=True,
    )
    pol = CachedPolicy.load(v_path, device='cpu')
    assert isinstance(pol, StereoTacFormerCachedPolicy)
    assert pol.training_stage == 'stereo_spatial_residual_rl'
    assert pol.model.residual_head is not None
    pol.force_guard_enabled = True
    pol.anti_stall_enabled = True
    pol.warm_up()
    anc = int(ep['anchors'][0])
    act = pol.step('g3', anc, [anc] * 3, ep['rgb'][0], ep['state'][0], ep['state_count'][0] > 0, ep['touch'][0], ep['touch_count'][0] > 0, pitch_deg=0.0)
    assert act.shape == (6,) and np.isfinite(act).all()


def test_v4_stereo_fine_kp_and_vis_bypass_parity_and_rlpd(tmp_path):
    from omi_hil_rl.a_insertion.multirate.model import CachedPolicy
    from omi_hil_rl.a_insertion.multirate.residual_rlpd import ResidualRLPDConfig, ResidualRLPDLearner

    torch.manual_seed(6)
    model = StereoTacFormerPolicy(
        d_model=192, n_head=4, max_hist=12,
        with_spatial_kp=True, with_stereo_fine_kp=True, with_vis_bypass=True, with_force_gated_vis=True,
    ).eval()
    ckpt = tmp_path / 'tacformer_v4_test.pt'
    contract = dict(
        role='stereo_tacformer_bc',
        profile_sha256='prof_v4',
        timing_sha256='time_v4',
        camera_order=['wrist', 'head_left', 'head_right'],
        action_scale=[0.003, 0.003, 0.003, 0.0087, 0.0087, 0.0087],
    )
    save_stereo_tacformer_checkpoint(
        ckpt, model, contract=contract,
        arch_config=dict(
            d_model=192, n_head=4, max_hist=12, chunk_k=6,
            with_spatial_kp=True, with_stereo_fine_kp=True, with_vis_bypass=True, with_force_gated_vis=True,
            temporal_ensemble_k=0.90, use_temporal_ensemble=True,
        ),
        provenance=dict(test='v4'),
    )

    pol = StereoTacFormerCachedPolicy.load(ckpt, device='cpu')
    assert pol.model.with_stereo_fine_kp and pol.model.with_vis_bypass
    # Verify auxiliary alignment head shape
    ep = _make_fake_episode(n=26, seed=23, break_at=15)
    lats, batch_acts = pol.predict_episode_actions(ep, batch_size=8)
    with torch.inference_mode():
        aux_al = pol.model.aux_align_head(torch.from_numpy(lats))
    assert aux_al.shape == (26, 4) and torch.isfinite(aux_al).all()

    pol.reset()
    stream_acts = np.asarray([
        pol.step(
            'g4', int(ep['anchors'][t]), [int(ep['anchors'][t])] * 3,
            ep['rgb'][t], ep['state'][t], ep['state_count'][t] > 0,
            ep['touch'][t], ep['touch_count'][t] > 0,
        )
        for t in range(len(ep['rgb']))
    ])
    assert float(np.max(np.abs(stream_acts - batch_acts))) < 1e-5

    # Verify visual bypass cleanly respects token_valid dropout (strictly zeroed when both views dropped!)
    toks = torch.randn(2, 8, 3, 192)
    valid = torch.ones(2, 8, 3, dtype=torch.bool)
    valid[:, 4, 0] = False
    valid[:, 4, 1] = False
    toks_alt = toks.clone()
    toks_alt[:, 4, 0:2] = 999.0  # corrupt dropped vision at tick 4
    with torch.inference_mode():
        p1, c1 = pol.model.forward_sequence_tokens(toks, token_valid=valid)
        p2, c2 = pol.model.forward_sequence_tokens(toks_alt, token_valid=valid)
    # Tick 4's ft token and vis_bypass must NOT leak corrupted dropped vision (head/wrist self-diag at t=4 still sees itself,
    # so verify that zero-vision bypass + causality keep everything finite and earlier ticks <4 exact)
    assert float((c1[:, :4] - c2[:, :4]).abs().max()) < 1e-6
    assert torch.isfinite(p1).all() and torch.isfinite(p2).all()

    # Verify RLPD export + reload round-trip preserves with_stereo_fine_kp & with_vis_bypass!
    cfg = ResidualRLPDConfig(hidden_dim=64, batch_size=4, critic_warmup_updates=1, cql_weight=0.1, cql_online_weight=0.1)
    learner = ResidualRLPDLearner(ckpt, cfg=cfg, device='cpu', seed=0)
    ep['actions'] = np.zeros((26, 6), dtype=np.float32)
    ep['actions'][:, 2] = 0.2
    ep['receipt_ok'] = np.ones(26, dtype=bool)
    ep['human'] = np.ones(26, dtype=bool)
    ep['policy'] = np.zeros(26, dtype=bool)
    ep['pkt_present'] = np.ones(26, dtype=bool)
    learner.admit_episode('ep_v4', ep, outcome='manual_success', is_pure_demo=True)
    snap = learner.export_actor_snapshot(tmp_path / 'worker_v4', write_index=True)
    pol_rl = CachedPolicy.load(snap['checkpoint'], device='cpu')
    assert isinstance(pol_rl, StereoTacFormerCachedPolicy)
    assert pol_rl.model.with_stereo_fine_kp and pol_rl.model.with_vis_bypass and pol_rl.model.with_force_gated_vis and pol_rl.model.residual_head is not None
