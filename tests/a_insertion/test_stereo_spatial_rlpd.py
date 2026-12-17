"""Offline unit tests for StereoSpatialPolicy and ResidualRLPDLearner (zero hardware/ROS)."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from omi_hil_rl.a_insertion.multirate import PERIOD_NS, SCHEMA, STATE_DIM
from omi_hil_rl.a_insertion.multirate.model import CachedPolicy
from omi_hil_rl.a_insertion.multirate.packet import packet_action
from omi_hil_rl.a_insertion.multirate.stereo_spatial import (
    ARCHITECTURE,
    DEFAULT_RESIDUAL_SCALE,
    StereoSpatialCachedPolicy,
    StereoSpatialPolicy,
    augment_stereo_consistent,
    save_stereo_spatial_checkpoint,
)
from omi_hil_rl.a_insertion.multirate.residual_rlpd import (
    ResidualRLPDConfig,
    ResidualRLPDLearner,
    encode_episode_for_residual,
    validate_stereo_descendant,
)


def _synthetic_episode(n=18, *, seed=0, human_only=True, takeover_at=None, success=True):
    rng = np.random.default_rng(seed)
    anchors = np.arange(1, n + 1, dtype=np.int64) * PERIOD_NS
    rgb = rng.integers(0, 256, size=(n, 3, 3, 128, 128), dtype=np.uint8)
    state = rng.normal(0.0, 0.5, size=(n, 10, STATE_DIM)).astype(np.float32)
    state_count = np.ones((n, 10, STATE_DIM), dtype=np.uint16)
    touch = rng.normal(0.0, 0.2, size=(n, 3, 2, 5, 16, 24)).astype(np.float32)
    touch_count = np.ones((n, 3, 2, 5), dtype=np.uint16)
    actions = np.clip(rng.normal(0.0, 0.25, size=(n, 6)), -0.95, 0.95).astype(np.float32)
    actions[:, 2] = np.abs(actions[:, 2]) + 0.05  # ensure nonzero
    rec = np.ones(n, dtype=bool)
    if human_only:
        human = np.ones(n, dtype=bool)
        policy = np.zeros(n, dtype=bool)
    elif takeover_at is not None:
        human = np.arange(n) >= takeover_at
        policy = ~human
    else:
        human = np.zeros(n, dtype=bool)
        policy = np.ones(n, dtype=bool)
    return dict(
        rgb=rgb, state=state, state_count=state_count, touch=touch, touch_count=touch_count,
        anchors=anchors, actions=actions, receipt_ok=rec, human=human, policy=policy,
        pkt_present=np.ones(n, dtype=bool), success=success,
    )


def _make_contract():
    return dict(
        action_scale=[0.003] * 3 + [math.pi / 360.0] * 3,
        profile_sha256='p' * 64,
        timing_sha256='t' * 64,
        camera_order=['wrist', 'head_left', 'head_right'],
        role='stereo_spatial_bc',
    )


def test_stereo_consistent_augmentation_preserves_disparity():
    torch.manual_seed(0)
    # Create identical patterns shifted by fixed horizontal disparity d=5 between left (v=1) and right (v=2)
    B, F_n, H, W = 4, 3, 32, 32
    rgb = torch.zeros((B, F_n, 3, 3, H, W))
    rgb[:, :, 1, :, 12:18, 10:16] = 1.0  # head_left square at x=[10,16)
    rgb[:, :, 2, :, 12:18, 15:21] = 1.0  # head_right square at x=[15,21) -> disparity +5
    aug = augment_stereo_consistent(rgb, pad=4)
    # Subtract constant background floor from contrast jitter before computing exact centroid disparity!
    xs = torch.arange(W, dtype=torch.float32)
    for b in range(B):
        l_img = aug[b, 0, 1, 0]
        r_img = aug[b, 0, 2, 0]
        l_mass = (l_img - l_img.min()).clamp_min(0.0).sum(dim=0)
        r_mass = (r_img - r_img.min()).clamp_min(0.0).sum(dim=0)
        xl = (l_mass * xs).sum() / l_mass.sum().clamp_min(1e-6)
        xr = (r_mass * xs).sum() / r_mass.sum().clamp_min(1e-6)
        assert abs(float(xr - xl) - 5.0) < 1e-4


@pytest.mark.parametrize('head_type', ['chunk', 'flow'])
@pytest.mark.parametrize('use_te', [False, True])
def test_streaming_vs_batch_parity_and_packet_action(tmp_path, head_type, use_te):
    torch.manual_seed(7)
    model = StereoSpatialPolicy(head_type=head_type, chunk_k=6, frame_offsets=(-4, -2, 0))
    model.eval()
    ckpt = tmp_path / f'{head_type}.pt'
    arch_cfg = dict(
        head_type=head_type, chunk_k=6, frame_offsets=[-4, -2, 0],
        flow_hidden=256, flow_steps=6, flow_n_samples=1,
        temporal_ensemble_k=0.5, use_temporal_ensemble=use_te,
        with_residual=False,
    )
    save_stereo_spatial_checkpoint(ckpt, model, contract=_make_contract(), arch_config=arch_cfg)

    # CachedPolicy.load must dispatch seamlessly to StereoSpatialCachedPolicy
    loaded = CachedPolicy.load(ckpt, device='cpu')
    assert isinstance(loaded, StereoSpatialCachedPolicy)
    loaded.warm_up()

    ep = _synthetic_episode(n=14, seed=11)
    # 1. Batch causal encoding
    _, batch_actions = encode_episode_for_residual(loaded, ep)

    # 2. Tick-by-tick streaming via packet_action
    stream_actions = []
    for i in range(len(ep['anchors'])):
        a_ns = int(ep['anchors'][i])
        obs = dict(
            rgb=ep['rgb'][i],
            native_state=ep['state'][i],
            native_state_mask=(ep['state_count'][i] > 0),
            native_touch=ep['touch'][i],
            native_touch_mask=(ep['touch_count'][i] > 0),
        )
        meta = dict(
            native_schema=SCHEMA,
            run_id='run_test',
            episode_id='ep_test',
            grasp_version=1,
            force_version=1,
            tare_id='tare_1',
            anchor_ns=a_ns,
            camera_ns=[a_ns - 10_000_000] * 3,
        )
        act = packet_action(loaded, obs, meta)
        assert act.shape == (6,) and np.isfinite(act).all() and np.max(np.abs(act)) <= 1.0001
        stream_actions.append(act)
    stream_actions = np.stack(stream_actions)

    np.testing.assert_allclose(stream_actions, batch_actions, atol=1e-4, rtol=0)

    # 3. Causal invariance: changing previous_action_a / twist_a / tracking_error_a MUST NOT change output!
    loaded.reset()
    ep_mut = copy_ep = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ep.items()}
    ep_mut['state'][:, :, 6:24] = 99.0  # wild twist / tracking_error / prev_action
    _, mut_actions = encode_episode_for_residual(loaded, ep_mut)
    np.testing.assert_allclose(mut_actions, batch_actions, atol=1e-6, rtol=0)


def test_residual_rlpd_zero_init_credit_assignment_updates_and_hot_reload(tmp_path):
    torch.manual_seed(13)
    base_model = StereoSpatialPolicy(head_type='chunk', chunk_k=6, frame_offsets=(-4, -2, 0)).eval()
    base_ckpt = tmp_path / 'base.pt'
    arch_cfg = dict(
        head_type='chunk', chunk_k=6, frame_offsets=[-4, -2, 0],
        temporal_ensemble_k=0.5, use_temporal_ensemble=True, with_residual=False,
    )
    base_sha = save_stereo_spatial_checkpoint(base_ckpt, base_model, contract=_make_contract(), arch_config=arch_cfg)

    cfg = ResidualRLPDConfig(
        batch_size=16, critic_warmup_updates=5, actor_update_every=1,
        num_critics=4, hidden_dim=64, residual_scale=DEFAULT_RESIDUAL_SCALE,
    )
    learner = ResidualRLPDLearner(base_ckpt, cfg=cfg, device='cpu', seed=3)

    # 1. Zero-init safety check: snapshot at update=0 MUST match base policy identically!
    snap0 = learner.export_actor_snapshot(tmp_path / 'worker')
    base_loaded = StereoSpatialCachedPolicy.load(base_ckpt, device='cpu')
    res0_loaded = StereoSpatialCachedPolicy.load(snap0['checkpoint'], device='cpu', deterministic_residual=True)
    ep_eval = _synthetic_episode(n=10, seed=99)
    for i in range(10):
        a_ns = int(ep_eval['anchors'][i])
        args = (('run', 'ep', 1, 1, 't1'), a_ns, [a_ns] * 3, ep_eval['rgb'][i],
                ep_eval['state'][i], ep_eval['state_count'][i] > 0,
                ep_eval['touch'][i], ep_eval['touch_count'][i] > 0)
        a_base = base_loaded.step(*args)
        a_res0 = res0_loaded.step(*args)
        np.testing.assert_allclose(a_res0, a_base, atol=1e-6)

    # 2. Clean takeover credit assignment
    s_man = learner.admit_episode('ep_man', _synthetic_episode(n=16, seed=1, human_only=True), outcome='manual_success', is_pure_demo=True)
    s_auto = learner.admit_episode('ep_auto', _synthetic_episode(n=14, seed=2, human_only=False), outcome='autonomous_success')
    s_ast = learner.admit_episode('ep_ast', _synthetic_episode(n=18, seed=3, human_only=False, takeover_at=9), outcome='assisted_success')
    s_fail = learner.admit_episode('ep_fail', _synthetic_episode(n=12, seed=4, human_only=False, success=False), outcome='failure')

    assert s_man['demo_added'] == 15 and s_man['online_added'] == 0
    assert s_auto['demo_added'] == 0 and s_auto['online_added'] == 13
    # Assisted success splits: policy prefix -> online buffer (penalized), human recovery -> demo buffer (+10 seated!)
    assert s_ast['online_added'] == 8 and s_ast['demo_added'] == 9
    assert s_fail['demo_added'] == 0 and s_fail['online_added'] == 11
    # Duplicate admission must be skipped
    assert learner.admit_episode('ep_ast', _synthetic_episode(n=18, seed=3), outcome='assisted_success')['skipped']

    # 3. Run RLPD updates past critic warmup -> residual actor updates cleanly and respects strict bounds
    last_m = None
    for _ in range(25):
        last_m = learner.update_step()
        assert math.isfinite(last_m['critic_loss'])
    assert learner.updates == 25 and learner.actor_updates == 20
    assert last_m['residual_l2'] > 0.0

    snap1 = learner.export_actor_snapshot(tmp_path / 'worker')
    idx_path = tmp_path / 'worker/latest_actor.json'

    # 4. Lineage validation passes on intact index and rejects tampering/unqualified
    contract = _make_contract()
    path, idx = validate_stereo_descendant(
        idx_path, base_sha, contract['profile_sha256'], contract['timing_sha256'], contract['action_scale'], allowed=True
    )
    assert path == Path(snap1['checkpoint']).resolve()
    assert idx['learner_updates'] == 25

    with pytest.raises(ValueError):
        validate_stereo_descendant(idx_path, base_sha, contract['profile_sha256'], contract['timing_sha256'], contract['action_scale'], allowed=False)
    with pytest.raises(ValueError):
        validate_stereo_descendant(idx_path, 'wrong_base', contract['profile_sha256'], contract['timing_sha256'], contract['action_scale'], allowed=True)

    # 5. Loaded updated residual actor stays strictly within base +/- residual_scale and [-1, 1]
    base_loaded.reset()
    res1_loaded = StereoSpatialCachedPolicy.load(path, device='cpu', deterministic_residual=True)
    scale = np.asarray(DEFAULT_RESIDUAL_SCALE, dtype=np.float32)
    for i in range(10):
        a_ns = int(ep_eval['anchors'][i])
        args = (('run', 'ep', 1, 1, 't1'), a_ns, [a_ns] * 3, ep_eval['rgb'][i],
                ep_eval['state'][i], ep_eval['state_count'][i] > 0,
                ep_eval['touch'][i], ep_eval['touch_count'][i] > 0)
        ab = base_loaded.step(*args)
        ar = res1_loaded.step(*args)
        assert np.max(np.abs(ar)) <= 1.0001
        assert np.all(np.abs(ar - ab) <= scale + 1e-5)


def test_continuous_smoothness_cost_prefers_low_binding_without_thresholds():
    from omi_hil_rl.a_insertion.multirate.residual_rlpd import compute_step_smoothness_cost

    cfg = ResidualRLPDConfig(
        lateral_force_penalty=0.005,
        torque_penalty=0.025,
        rot_action_penalty=0.015,
        action_jerk_penalty=0.010,
        smoothness_clip=0.15,
    )
    mask = np.ones((10, STATE_DIM), dtype=bool)

    # Straight, compliant seating tick vs twisted/binding tick
    st_straight = np.zeros((10, STATE_DIM), dtype=np.float32)
    st_straight[:, :6] = [0.1, 0.2, -2.0, 0.05, 0.05, 0.02]
    act_straight = np.array([0.0, 0.0, 0.50, 0.01, -0.02, 0.0], dtype=np.float32)

    st_binding = np.zeros((10, STATE_DIM), dtype=np.float32)
    st_binding[:, :6] = [2.5, -2.0, -2.0, 1.1, 0.4, 0.2]
    act_binding = np.array([0.02, -0.08, 0.48, 0.08, -0.22, -0.04], dtype=np.float32)

    c_straight, d_s = compute_step_smoothness_cost(st_straight, mask, act_straight, act_straight, cfg)
    c_binding, d_b = compute_step_smoothness_cost(st_binding, mask, act_binding, act_straight, cfg)
    assert 0.0 < c_straight < c_binding <= cfg.smoothness_clip
    assert d_s['tau_nm'] < d_b['tau_nm']

    # Strict continuity (no step discontinuity across force sweep 0 -> 10 N)
    prev_c = -1.0
    for fx in np.linspace(0.0, 10.0, 41):
        st = np.zeros((10, STATE_DIM), dtype=np.float32)
        st[:, 0] = fx
        c, _ = compute_step_smoothness_cost(st, mask, act_straight, act_straight, cfg)
        assert c >= prev_c - 1e-9
        if prev_c >= 0:
            assert (c - prev_c) < 0.005  # smooth Lipschitz bound, no threshold jump!
        prev_c = c

    # Axial head-on jamming (-Fz) is continuously penalized without threshold jumps
    prev_z = -1.0
    for jam in np.linspace(0.0, 12.0, 49):
        st = np.zeros((10, STATE_DIM), dtype=np.float32)
        st[:, 2] = -jam
        c, d_z = compute_step_smoothness_cost(st, mask, act_straight, act_straight, cfg)
        assert d_z['jam_fz_n'] == pytest.approx(jam, abs=1e-5)
        assert c >= prev_z - 1e-9
        if prev_z >= 0:
            assert (c - prev_z) < 0.008
        prev_z = c
    assert prev_z > c_straight + 0.02


def test_residual_worker_end_to_end_and_companion_dashboard_read_only(tmp_path):
    from omi_hil_rl.a_insertion.multirate.residual_worker import ResidualRLPDWorker
    from omi_hil_rl.a_insertion.companion_dashboard import CompanionAggregator, make_handler
    from http.server import ThreadingHTTPServer
    import http.client
    import threading

    torch.manual_seed(21)
    base_model = StereoSpatialPolicy(head_type='chunk', chunk_k=6, frame_offsets=(-4, -2, 0)).eval()
    base_ckpt = tmp_path / 'base.pt'
    arch_cfg = dict(
        head_type='chunk', chunk_k=6, frame_offsets=[-4, -2, 0],
        temporal_ensemble_k=0.5, use_temporal_ensemble=True, with_residual=False,
    )
    contract = _make_contract()
    base_sha = save_stereo_spatial_checkpoint(base_ckpt, base_model, contract=contract, arch_config=arch_cfg)

    # 1. Seed demo directory
    seed_dir = tmp_path / 'seed_demos'
    seed_dir.mkdir()
    ep_seed = _synthetic_episode(n=14, seed=101, human_only=True)
    np.savez(seed_dir / 'demo_seed_01.npz', **ep_seed)

    # 2. Fake online run directory with one real online episode + one evaluation_only episode + one calibration
    run_dir = tmp_path / 'run_online'
    ep1_dir = run_dir / 'episodes' / 'ep_online_01'
    ep1_dir.mkdir(parents=True)
    ep1 = _synthetic_episode(n=15, seed=102, human_only=False)
    ep1_meta = dict(
        episode_id='ep_online_01', source='online_rl', success=True, outcome='success',
        human_intervened=False, takeovers=0, grasp_version=2, policy_version=0,
        policy_checkpoint_sha256=base_sha, timestamps_ns=ep1['anchors'].tolist(),
    )
    np.savez(ep1_dir / 'native_episode.npz', **ep1, metadata=json.dumps(ep1_meta))
    (ep1_dir / 'summary.json').write_text(json.dumps(dict(id='ep_online_01', outcome='success', transitions=14, valid_transitions=14, rl_episode_exported=True)))
    # Minimal observation_audit.json for smoothness calculation
    Ts = [np.eye(4).tolist() for _ in range(15)]
    Ts[-1][2][3] = 0.071  # 71 mm measured insertion!
    (ep1_dir / 'observation_audit.json').write_text(json.dumps([dict(T_B_A=t) for t in Ts]))
    (ep1_dir / 'episode.npz').write_bytes(b'')  # empty placeholder; aggregator handles gracefully
    ep1_dir.joinpath('episode.npz').unlink()

    # Evaluation-only episode must be skipped by worker when admit_eval=False
    ep_eval_dir = run_dir / 'episodes' / 'ep_eval_only'
    ep_eval_dir.mkdir(parents=True)
    ep_ev = _synthetic_episode(n=12, seed=103, human_only=False)
    ev_meta = dict(ep1_meta, episode_id='ep_eval_only', evaluation_only=True, training_excluded=True)
    np.savez(ep_eval_dir / 'native_episode.npz', **ep_ev, metadata=json.dumps(ev_meta))
    (ep_eval_dir / 'summary.json').write_text(json.dumps(dict(id='ep_eval_only', outcome='success', transitions=11, valid_transitions=11, rl_episode_exported=True)))

    # Calibration entry with dummy review image
    cal_res = run_dir / 'calibration' / 'cal12345' / 'result'
    cal_res.mkdir(parents=True)
    (cal_res / 'result.json').write_text(json.dumps(dict(
        quality_passed=True, reason='ok', method='shared-3d-physical-edges-v3', elapsed_seconds=1.5,
        marker_rms_px=dict(wrist=0.6, left=1.1, right=0.7),
        body_rms_px=dict(wrist=0.9, left=1.0, right=1.1),
        wrist_outer_audit_px={'front/-1': 0.2, 'front/1': 0.4, 'mid/-1': -0.5, 'mid/1': 0.3},
    )))
    (cal_res / 'review_wrist.jpg').write_bytes(b'\xff\xd8\xff\xd9')

    # 3. Run ResidualRLPDWorker
    worker_out = tmp_path / 'worker_out'
    cfg = ResidualRLPDConfig(batch_size=8, critic_warmup_updates=6, actor_update_every=1, hidden_dim=64)
    worker = ResidualRLPDWorker(
        base_checkpoint=base_ckpt,
        output_dir=worker_out,
        run_dirs=[run_dir],
        seed_demos=[seed_dir],
        cfg=cfg,
        device='cpu',
        seed=5,
        warmup_updates=6,
        min_updates_per_episode=10,
        max_updates_per_episode=20,
        admit_eval=False,
    )
    init_res = worker.initialize()
    assert init_res['seed_added'] == 1 and init_res['warm_steps'] == 6
    assert worker.learner.actor_updates == 0  # still strictly zero-residual after warmup!

    poll_res = worker.poll_once()
    assert poll_res['new_episodes'] == 1  # ep_online_01 admitted, ep_eval_only skipped!
    assert 'ep_eval_only' in worker.skipped_episodes
    assert worker.learner.updates >= 16 and worker.learner.actor_updates >= 10

    # Validate hot-reload index produced by worker
    ckpt_p, idx_doc = validate_stereo_descendant(
        worker_out / 'latest_actor.json',
        base_sha, contract['profile_sha256'], contract['timing_sha256'], contract['action_scale'],
        allowed=True,
    )
    assert ckpt_p.is_file() and idx_doc['learner_updates'] == worker.learner.updates

    # Verify resume restores exact counters, admitted set, AND full replay pools without re-training
    worker2 = ResidualRLPDWorker(
        base_checkpoint=base_ckpt, output_dir=worker_out, run_dirs=[run_dir],
        seed_demos=[seed_dir], cfg=cfg, device='cpu', resume=True,
    )
    assert worker2.learner.updates == worker.learner.updates
    assert 'ep_online_01' in worker2.learner.admitted_episodes
    init2 = worker2.initialize()
    assert init2['demo_size'] == len(worker.learner.demo_pool) > 0
    assert init2['online_size'] == len(worker.learner.online_pool) > 0
    poll2 = worker2.poll_once()
    assert poll2['new_episodes'] == 0 and poll2['updates_run'] == 0
    assert worker2.learner.updates == worker.learner.updates

    # 4. Verify CompanionAggregator & HTTP server strict read-only contract
    agg = CompanionAggregator([run_dir], worker_dir=worker_out)
    ov = agg.overview()
    assert ov['read_only'] is True
    assert ov['worker']['learner_updates'] == worker.learner.updates
    assert len(ov['calibrations']) == 1 and ov['calibrations'][0]['quality_passed'] is True
    assert any(e['id'] == 'ep_online_01' and e['dz_mm'] == 71.0 for e in ov['episodes'])
    assert agg.resolve_calib_image(0, '../escape', 'review_wrist.jpg') is None
    assert agg.resolve_calib_image(0, 'cal12345', 'review_wrist.jpg') is not None

    srv = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(agg))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
        conn.request('GET', '/api/overview')
        resp = conn.getresponse()
        assert resp.status == 200
        data = json.loads(resp.read().decode())
        assert data['schema'] == 'omi-a-companion-overview-v1'
        conn.close()

        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
        conn.request('GET', '/api/calib/0/cal12345/review_wrist.jpg')
        resp = conn.getresponse()
        assert resp.status == 200 and resp.read() == b'\xff\xd8\xff\xd9'
        conn.close()

        # POST / PUT / DELETE must all be rejected with 405 Read-Only
        for method in ('POST', 'PUT', 'DELETE'):
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
            conn.request(method, '/api/overview', body=b'{}')
            resp = conn.getresponse()
            assert resp.status == 405
            resp.read()
            conn.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_rlpd_nstep_cql_and_safety_audit_gate(tmp_path):
    torch.manual_seed(31)
    base_model = StereoSpatialPolicy(head_type='chunk', chunk_k=6, frame_offsets=(-4, -2, 0)).eval()
    base_ckpt = tmp_path / 'base.pt'
    arch_cfg = dict(
        head_type='chunk', chunk_k=6, frame_offsets=[-4, -2, 0],
        temporal_ensemble_k=0.5, use_temporal_ensemble=True, with_residual=False,
    )
    save_stereo_spatial_checkpoint(base_ckpt, base_model, contract=_make_contract(), arch_config=arch_cfg)

    cfg = ResidualRLPDConfig(
        batch_size=8, n_step=4, critic_warmup_updates=4, actor_update_every=2,
        cql_weight=0.5, residual_l2_weight=0.25, hidden_dim=64,
    )
    learner = ResidualRLPDLearner(base_ckpt, cfg=cfg, device='cpu', seed=9)
    ep = _synthetic_episode(n=18, seed=77, human_only=True)
    learner.admit_episode('demo_nstep', ep, outcome='manual_success', is_pure_demo=True)
    # Force base_action z positive in demo pool so forward-preservation check is exercised cleanly
    learner.demo_pool.base_action[:len(learner.demo_pool), 2] = 0.25

    # N-step bootstrap stores gamma**h < 1.0 for non-terminal transitions and 0.0 near episode end
    boots = learner.demo_pool.bootstrap[:len(learner.demo_pool), 0]
    assert np.any((boots > 0.0) & (boots <= cfg.gamma ** 2 + 1e-5))
    assert float(boots[-1]) == 0.0

    # Zero-initialized actor passes safety audit and update_step logs finite cql_loss
    m = learner.update_step()
    assert 'cql_loss' in m and np.isfinite(m['cql_loss'])
    ok_audit = learner.audit_actor_safety()
    assert ok_audit['passed'] is True and ok_audit['forward_pass_rate'] == 1.0

    # Adversarially saturate actor mean bias toward strong negative z -> safety audit MUST block!
    with torch.no_grad():
        learner.actor.mean.bias.fill_(-5.0)
        learner.actor.residual_scale.copy_(torch.tensor([0.30, 0.30, 0.35, 0.35, 0.35, 0.35]))
    bad_audit = learner.audit_actor_safety()
    assert bad_audit['passed'] is False
    assert 'mean_delta_z' in bad_audit['reason'] or 'forward_pass_rate' in bad_audit['reason']

    # Adversarially inject pure roll (wz) drift -> safety audit MUST block!
    with torch.no_grad():
        learner.actor.mean.weight.zero_()
        learner.actor.mean.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, -5.0]))
        learner.actor.residual_scale.copy_(torch.tensor([0.06, 0.06, 0.14, 0.12, 0.08, 0.025]))
    wz_audit = learner.audit_actor_safety()
    assert wz_audit['passed'] is False and 'abs_mean_delta_wz' in wz_audit['reason']

    # Zero-scale axis locking: locked axes (x, y, wz) must remain identically 0.0 during training & inference
    cfg_lock = ResidualRLPDConfig(
        residual_scale=(0.0, 0.0, 0.16, 0.14, 0.08, 0.0),
        batch_size=8, hidden_dim=64, num_critics=2, critic_warmup_updates=0, actor_update_every=1,
        actor_rot_l2_weight=2.0, retreat_preserve_weight=8.0,
    )
    l_lock = ResidualRLPDLearner(base_ckpt, cfg=cfg_lock, device='cpu', seed=31)
    l_lock.admit_episode('demo_lock', ep, outcome='manual_success', is_pure_demo=True)
    for _ in range(4):
        ml = l_lock.update_step()
        assert np.isfinite(ml['actor_loss']) and np.isfinite(ml['critic_loss'])
    with torch.inference_mode():
        lat_t = torch.from_numpy(l_lock.demo_pool.latent[:8])
        bas_t = torch.from_numpy(l_lock.demo_pool.base_action[:8])
        d_det, _ = l_lock.actor(lat_t, bas_t, deterministic=True)
        d_sto, lp = l_lock.actor(lat_t, bas_t, deterministic=False)
        assert torch.all(d_det[:, [0, 1, 5]] == 0.0)
        assert torch.all(d_sto[:, [0, 1, 5]] == 0.0)
        assert torch.isfinite(lp).all()


def test_augment_stereo_consistent_wrist_vertical_pad_preserves_head_disparity():
    from omi_hil_rl.a_insertion.multirate.stereo_spatial import augment_stereo_consistent

    torch.manual_seed(17)
    # Create identical stereo pair [head_left == head_right] + distinct wrist image
    x = torch.zeros((4, 3, 3, 3, 32, 32), dtype=torch.float32)
    x[:, :, 0, :, 12:20, 12:20] = 0.8
    x[:, :, 1, :, 10:22, 10:22] = 0.6
    x[:, :, 2, :, 10:22, 10:22] = 0.6

    aug = augment_stereo_consistent(x, pad=4, wrist_pad_xy=(6, 14))
    assert aug.shape == x.shape
    assert torch.isfinite(aug).all()
    # Head stereo views 1 & 2 must remain pixel-for-pixel identical (strict stereo disparity preservation!)
    assert torch.allclose(aug[:, :, 1], aug[:, :, 2], atol=1e-6)


def test_flow_decode_chunk_antithetic_zero_bias_and_deterministic():
    torch.manual_seed(55)
    model = StereoSpatialPolicy(head_type='flow', chunk_k=6, frame_offsets=(-4, -2, 0), flow_n_samples=4).eval()
    latent = torch.randn(3, model.latent_dim)
    with torch.inference_mode():
        # Deterministic across repeated calls
        a1 = model.decode_chunk(latent, n_samples=4)
        a2 = model.decode_chunk(latent, n_samples=4)
        assert torch.allclose(a1, a2, atol=1e-6)
        # Zero-velocity linear flow must map antithetic samples to exact zero (zero initial-noise bias!)
        for p in model.flow_net.parameters():
            p.zero_()
        z4 = model.decode_chunk(latent, n_samples=4)
        z1 = model.decode_chunk(latent, n_samples=1)
        assert torch.allclose(z4, torch.zeros_like(z4), atol=1e-6)
        assert torch.allclose(z1, torch.zeros_like(z1), atol=1e-6)


@pytest.mark.parametrize(
    'head_type,fuse_type,flow_arch,flow_solver,flow_steps',
    [
        ('flow', 'gated', 'film_res', 'heun', 5),
        ('chunk', 'gated', 'res_chunk', 'euler', 1),
    ],
)
def test_gated_film_heun_and_res_chunk_streaming_parity(tmp_path, head_type, fuse_type, flow_arch, flow_solver, flow_steps):
    torch.manual_seed(77)
    model = StereoSpatialPolicy(
        head_type=head_type,
        chunk_k=6,
        frame_offsets=(-4, -2, 0),
        flow_hidden=128,
        flow_steps=flow_steps,
        flow_n_samples=1,
        fuse_type=fuse_type,
        flow_arch=flow_arch,
        flow_solver=flow_solver,
    ).eval()
    ckpt = tmp_path / f'{head_type}_{flow_arch}.pt'
    arch_cfg = dict(
        head_type=head_type,
        chunk_k=6,
        frame_offsets=[-4, -2, 0],
        flow_hidden=128,
        flow_steps=flow_steps,
        flow_n_samples=1,
        fuse_type=fuse_type,
        flow_arch=flow_arch,
        flow_solver=flow_solver,
        temporal_ensemble_k=0.9,
        use_temporal_ensemble=False,
        with_residual=False,
    )
    save_stereo_spatial_checkpoint(ckpt, model, contract=_make_contract(), arch_config=arch_cfg)
    pol = StereoSpatialCachedPolicy.load(ckpt, device='cpu')
    ep = _synthetic_episode(n=12, seed=88, human_only=True)

    _, batch_acts = encode_episode_for_residual(pol, ep)
    pol.reset()
    stream_acts = []
    for i in range(len(ep['anchors'])):
        ts = int(ep['anchors'][i])
        a = pol.step(
            ('g',), ts, [ts, ts, ts],
            ep['rgb'][i], ep['state'][i], ep['state_count'][i] > 0,
            ep['touch'][i], ep['touch_count'][i] > 0,
        )
        stream_acts.append(a)
    stream_acts = np.stack(stream_acts, axis=0)
    assert np.isfinite(stream_acts).all()
    assert float(np.max(np.abs(stream_acts - batch_acts))) < 1e-5


def test_rlpd_max_failure_tail_steps_and_no_brake_z(tmp_path):
    torch.manual_seed(101)
    model = StereoSpatialPolicy(
        head_type='chunk', chunk_k=6, frame_offsets=(-4, -2, 0),
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
    ).eval()
    ckpt = tmp_path / 'base_v18_test.pt'
    arch_cfg = dict(
        head_type='chunk', chunk_k=6, frame_offsets=[-4, -2, 0],
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
        temporal_ensemble_k=0.9, use_temporal_ensemble=True, with_residual=False,
    )
    save_stereo_spatial_checkpoint(ckpt, model, contract=_make_contract(), arch_config=arch_cfg)

    cfg = ResidualRLPDConfig(
        critic_warmup_updates=0,
        actor_update_every=1,
        batch_size=16,
        actor_lr=1e-3,
        residual_scale=(0.1, 0.1, 0.2, 0.1, 0.1, 0.1),
        demo_bc_weight=2.0,
        demo_bc_no_brake_z=True,
        max_failure_tail_steps=10,
        cql_weight=0.0,
        residual_l2_weight=0.0,
    )
    learner = ResidualRLPDLearner(ckpt, cfg=cfg, device='cpu', seed=7)

    # 1. Long 30-step failure episode should be capped to last 10 transitions
    ep_fail = _synthetic_episode(n=32, seed=11, human_only=False)
    ep_fail['human'][:] = False
    ep_fail['policy'][:] = True
    res_f = learner.admit_episode('fail_long', ep_fail, outcome='failure', is_pure_demo=False)
    assert res_f['online_added'] == 10

    # 2. Pure demo with slower forward Z than base should NOT produce negative Z brake under demo_bc_no_brake_z=True,
    #    whereas demo_bc_no_brake_z=False (legacy) DOES produce a strong negative Z brake.
    n_demo = 32
    lat = np.zeros((n_demo, 256), dtype=np.float32)
    base_a = np.zeros((n_demo, 6), dtype=np.float32)
    demo_a = np.zeros((n_demo, 6), dtype=np.float32)
    # Forward samples where base is faster (+0.30) than raw demo (+0.05)
    base_a[:16, 2] = 0.30
    demo_a[:16, 2] = 0.05
    # Retreat samples where demo retreats (-0.25) while base is positive (+0.05) -> MUST still pull negative!
    base_a[16:, 2] = 0.05
    demo_a[16:, 2] = -0.25
    lat[:16, 0] = 1.0
    lat[16:, 1] = 1.0
    learner.demo_pool.add_batch(lat, base_a, demo_a, np.ones(n_demo, np.float32), lat, base_a, np.zeros(n_demo, np.float32))

    # Zero out critic Q-gradient contribution by setting critic weights to 0 so actor only follows demo_bc
    with torch.no_grad():
        for p in learner.critics.parameters():
            p.zero_()
    for _ in range(40):
        learner.update_step()

    with torch.inference_mode():
        d_fwd, _ = learner.actor(torch.from_numpy(lat[:1]), torch.from_numpy(base_a[:1]), deterministic=True)
        d_ret, _ = learner.actor(torch.from_numpy(lat[16:17]), torch.from_numpy(base_a[16:17]), deterministic=True)
    # Forward sample must NOT be braked negative (near 0), while retreat sample MUST be pulled strongly negative!
    assert float(d_fwd[0, 2]) > -0.005, f'unexpected Z brake on forward demo: {float(d_fwd[0, 2])}'
    assert float(d_ret[0, 2]) < -0.02, f'retreat demo failed to pull negative Z: {float(d_ret[0, 2])}'

    # Control: with demo_bc_no_brake_z=False, the same slower forward demo DOES brake Z strongly negative
    cfg_legacy = ResidualRLPDConfig(
        critic_warmup_updates=0,
        actor_update_every=1,
        batch_size=16,
        actor_lr=1e-3,
        residual_scale=(0.1, 0.1, 0.2, 0.1, 0.1, 0.1),
        demo_bc_weight=2.0,
        demo_bc_no_brake_z=False,
        max_failure_tail_steps=10,
        cql_weight=0.0,
        residual_l2_weight=0.0,
    )
    learner_legacy = ResidualRLPDLearner(ckpt, cfg=cfg_legacy, device='cpu', seed=7)
    learner_legacy.admit_episode('fail_long', ep_fail, outcome='failure', is_pure_demo=False)
    learner_legacy.demo_pool.add_batch(lat, base_a, demo_a, np.ones(n_demo, np.float32), lat, base_a, np.zeros(n_demo, np.float32))
    with torch.no_grad():
        for p in learner_legacy.critics.parameters():
            p.zero_()
    for _ in range(40):
        learner_legacy.update_step()
    with torch.inference_mode():
        d_fwd_legacy, _ = learner_legacy.actor(torch.from_numpy(lat[:1]), torch.from_numpy(base_a[:1]), deterministic=True)
    assert float(d_fwd_legacy[0, 2]) < -0.02, f'legacy demo_bc expected negative Z brake, got {float(d_fwd_legacy[0, 2])}'


def test_rlpd_force_gated_speed_and_high_force_soft(tmp_path):
    torch.manual_seed(202)
    model = StereoSpatialPolicy(
        head_type='chunk', chunk_k=6, frame_offsets=(-4, -2, 0),
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
    ).eval()
    ckpt = tmp_path / 'base_force_soft.pt'
    arch_cfg = dict(
        head_type='chunk', chunk_k=6, frame_offsets=[-4, -2, 0],
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
        temporal_ensemble_k=0.9, use_temporal_ensemble=True, with_residual=False,
    )
    save_stereo_spatial_checkpoint(ckpt, model, contract=_make_contract(), arch_config=arch_cfg)

    cfg = ResidualRLPDConfig(
        critic_warmup_updates=0,
        actor_update_every=1,
        batch_size=32,
        actor_lr=2e-3,
        residual_scale=(0.1, 0.1, 0.2, 0.1, 0.1, 0.1),
        demo_bc_weight=0.0,
        demo_bc_no_brake_z=True,
        forward_speed_weight=0.5,
        high_force_soft_weight=1.5,
        cql_weight=0.0,
        residual_l2_weight=0.0,
    )
    learner = ResidualRLPDLearner(ckpt, cfg=cfg, device='cpu', seed=9)
    n_tot = 32
    lat = np.zeros((n_tot, 256), dtype=np.float32)
    base_a = np.zeros((n_tot, 6), dtype=np.float32)
    base_a[:, 2] = 0.35  # same strong positive base push in both states!
    lat[:16, 0] = 1.0    # free-space state (jam_fz = 0N)
    lat[16:, 1] = 1.0    # heavy-jamming state (jam_fz = 14N, like Ep35!)
    jam_fz = np.zeros(n_tot, dtype=np.float32)
    jam_fz[16:] = 14.0
    learner.demo_pool.add_batch(lat, base_a, base_a, np.ones(n_tot, np.float32), lat, base_a, np.zeros(n_tot, np.float32), jam_fz=jam_fz)
    with torch.no_grad():
        for p in learner.critics.parameters():
            p.zero_()
    for _ in range(40):
        learner.update_step()
    with torch.inference_mode():
        d_free, _ = learner.actor(torch.from_numpy(lat[:1]), torch.from_numpy(base_a[:1]), deterministic=True)
        d_jam, _ = learner.actor(torch.from_numpy(lat[16:17]), torch.from_numpy(base_a[16:17]), deterministic=True)
    assert float(d_free[0, 2]) > 0.05, f'free space should get strong speed boost, got {float(d_free[0, 2])}'
    assert float(d_jam[0, 2]) < -0.05, f'14N heavy jam MUST unload strongly negative, got {float(d_jam[0, 2])}'


def test_anti_stall_triggers_only_on_low_force_deadzone():
    torch.manual_seed(303)
    model = StereoSpatialPolicy(
        head_type='chunk', chunk_k=6, frame_offsets=(-4, -2, 0),
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
    ).eval()
    # Zero output head so base action is strictly 0.0 (simulating static-friction deadlock!)
    with torch.no_grad():
        for p in model.action_head.parameters():
            p.zero_()
    pol = StereoSpatialCachedPolicy(model, device='cpu', anti_stall_enabled=True, anti_stall_ticks=25)

    from omi_hil_rl.a_insertion.multirate import STATE_DIM
    rgb = np.zeros((3, 3, 128, 128), np.uint8)
    touch = np.zeros((3, 2, 5, 16, 24), np.float32)
    tm = np.ones(touch.shape[:3], bool)
    sm = np.ones((10, STATE_DIM), bool)

    # 1. Low-force deadlock (-1.2N): first 24 ticks strictly zero, then smoothly ramps into bounded search!
    st_low = np.zeros((10, STATE_DIM), np.float32)
    st_low[:, 2] = -1.2
    acts_low = []
    for k in range(1, 45):
        ts = k * 100_000_000
        acts_low.append(pol.step(('g',), ts, [ts] * 3, rgb, st_low, sm, touch, tm))
    acts_low = np.stack(acts_low, axis=0)
    assert float(np.max(np.abs(acts_low[:24]))) == 0.0
    assert pol.anti_stall_active_ticks == 20
    assert float(np.max(np.linalg.norm(acts_low[24:, :3], axis=-1))) > 0.04
    assert float(np.max(np.abs(acts_low[24:, :3]))) <= 0.076

    # 2. High-force contact (-8.0N): anti-stall MUST NOT trigger!
    pol.reset()
    st_hi = np.zeros((10, STATE_DIM), np.float32)
    st_hi[:, 2] = -8.0
    acts_hi = []
    for k in range(1, 45):
        ts = k * 100_000_000
        acts_hi.append(pol.step(('g2',), ts, [ts] * 3, rgb, st_hi, sm, touch, tm))
    acts_hi = np.stack(acts_hi, axis=0)
    assert pol.anti_stall_active_ticks == 0
    assert float(np.max(np.abs(acts_hi))) == 0.0


def test_rlpd_ema_actor_and_mouth_safety_gate(tmp_path):
    torch.manual_seed(404)
    model = StereoSpatialPolicy(
        head_type='chunk', chunk_k=6, frame_offsets=(-4, -2, 0),
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
    ).eval()
    ckpt = tmp_path / 'base_ema_gate.pt'
    arch_cfg = dict(
        head_type='chunk', chunk_k=6, frame_offsets=[-4, -2, 0],
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
        temporal_ensemble_k=0.9, use_temporal_ensemble=True, with_residual=False,
    )
    save_stereo_spatial_checkpoint(ckpt, model, contract=_make_contract(), arch_config=arch_cfg)
    cfg = ResidualRLPDConfig(
        critic_warmup_updates=0,
        actor_update_every=1,
        batch_size=16,
        demo_bc_no_brake_z=True,
        actor_ema_tau=0.05,
        actor_lr_decay_updates=100,
        residual_scale=(0.1, 0.1, 0.18, 0.1, 0.1, 0.1),
    )
    learner = ResidualRLPDLearner(ckpt, cfg=cfg, device='cpu', seed=5)
    # Seed low-force gentle mouth entry states (base_z = 0.04, jam_fz = 1.0N)
    n_m = 32
    lat = np.zeros((n_m, 256), dtype=np.float32)
    base_a = np.zeros((n_m, 6), dtype=np.float32)
    base_a[:, 2] = 0.04
    jam = np.ones(n_m, dtype=np.float32) * 1.0
    learner.demo_pool.add_batch(lat, base_a, base_a, np.ones(n_m, np.float32), lat, base_a, np.zeros(n_m, np.float32), jam_fz=jam)

    # Zero-init EMA actor passes mouth safety gate cleanly
    aud_ok = learner.audit_actor_safety()
    assert aud_ok['passed'] is True
    assert aud_ok['n_mouth'] == 32

    # Inject a harmful negative-Z mouth-braking bias directly into ema_actor -> gate MUST block!
    with torch.no_grad():
        learner.ema_actor.mean.bias[2] = -0.8
    aud_bad = learner.audit_actor_safety()
    assert aud_bad['passed'] is False
    assert 'mouth_mean_delta_z' in aud_bad['reason']

    # Verify save/load preserves ema_actor cleanly
    st_path = tmp_path / 'learner_state.pt'
    learner.save_learner_state(st_path)
    learner2 = ResidualRLPDLearner(ckpt, cfg=cfg, device='cpu', seed=5)
    learner2.load_learner_state(st_path)
    assert torch.allclose(learner2.ema_actor.mean.bias, learner.ema_actor.mean.bias)


def test_force_guard_anti_windup_and_tactile_slip_retreat():
    torch.manual_seed(505)
    model = StereoSpatialPolicy(
        head_type='chunk', chunk_k=6, frame_offsets=(-4, -2, 0),
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
    ).eval()
    # Bias final action_head layer so base aggressively pushes +Z (~0.80), +X (~0.20), and mild tilt (~0.19 <= 0.25)
    with torch.no_grad():
        for p in model.action_head.parameters():
            p.zero_()
        out_lin = model.action_head.out[2]
        bias_step = torch.tensor([0.20, -0.10, 1.10, 0.14, -0.12, 0.05], dtype=torch.float32)
        out_lin.bias.copy_(bias_step.repeat(6))

    pol_off = StereoSpatialCachedPolicy(model, device='cpu', force_guard_enabled=False, temporal_ensemble_k=0.9)
    pol_on = StereoSpatialCachedPolicy(model, device='cpu', force_guard_enabled=True, temporal_ensemble_k=0.9)

    rgb = np.zeros((3, 3, 128, 128), np.uint8)
    touch_free = np.zeros((3, 2, 5, 16, 24), np.float32)
    tm = np.ones(touch_free.shape[:3], bool)
    sm = np.ones((10, STATE_DIM), bool)

    # 1. Free space (2N) and normal latch contact (6.0N): strictly identical (zero side effects!)
    for idx, fz in enumerate([-2.0, -3.5, -5.0, -6.0], start=1):
        ts = idx * 100_000_000
        st = np.zeros((10, STATE_DIM), np.float32)
        st[:, 2] = fz
        a_off = pol_off.step(('fg',), ts, [ts] * 3, rgb, st, sm, touch_free, tm)
        a_on = pol_on.step(('fg',), ts, [ts] * 3, rgb, st, sm, touch_free, tm)
        assert np.allclose(a_on, a_off, atol=1e-7)
    assert pol_on.force_guard_active_ticks == 0
    assert pol_on._touch_baseline is not None

    # 2. Soft attenuation band (7.5N, zero spring windup): flushes chunk history and smoothly scales down +Z
    ts = 5 * 100_000_000
    st_mid = np.zeros((10, STATE_DIM), np.float32)
    st_mid[:, 2] = -7.5
    a_mid_off = pol_off.step(('fg',), ts, [ts] * 3, rgb, st_mid, sm, touch_free, tm)
    a_mid_on = pol_on.step(('fg',), ts, [ts] * 3, rgb, st_mid, sm, touch_free, tm)
    assert len(pol_on.chunk_history) == 1  # Anti-windup flushed stale sprint chunks!
    assert 0.0 < a_mid_on[2] < a_mid_off[2] * 0.40
    assert np.allclose(a_mid_on[:2], a_mid_off[:2], atol=1e-5)

    # 2b. High-speed sprint collision precursor (5.5N + 3.3mm spring windup -> catches impact 100ms earlier!)
    ts = 6 * 100_000_000
    st_pre = np.zeros((10, STATE_DIM), np.float32)
    st_pre[:, 2] = -5.5
    st_pre[:, 14] = 0.0033  # +3.3 mm tracking_error_z
    a_pre_on = pol_on.step(('fg',), ts, [ts] * 3, rgb, st_pre, sm, touch_free, tm)
    assert 0.0 < a_pre_on[2] < a_mid_off[2] * 0.65

    # 3. Hard jam (10.5N + 5.0mm spring windup): full 1-tick impedance unwind capped at -0.95 (never hits -1.0 float bound!) & zero tilt
    ts = 7 * 100_000_000
    st_jam = np.zeros((10, STATE_DIM), np.float32)
    st_jam[:, 2] = -10.5
    st_jam[:, 14] = 0.0050  # +5.0 mm tracking_error_z
    a_jam_on = pol_on.step(('fg',), ts, [ts] * 3, rgb, st_jam, sm, touch_free, tm)
    assert -0.951 <= a_jam_on[2] <= -0.949, f'5mm wound spring must unwind at exact -0.95 safe cap, got {a_jam_on[2]}'
    assert float(np.max(np.abs(a_jam_on[3:6]))) == 0.0
    assert abs(a_jam_on[0] - a_mid_off[0]) < 1e-4  # lateral alignment preserved!
    assert pol_on.force_guard_retreat_ticks == 1

    # 4. 100Hz recent-slot spike (first 7 slots +2N, last 3 slots -11.5N -> mean=3.45N but recent=11.5N!)
    ts = 8 * 100_000_000
    st_spike = np.zeros((10, STATE_DIM), np.float32)
    st_spike[:7, 2] = +2.0
    st_spike[7:, 2] = -11.5
    st_spike[:, 14] = 0.0030
    a_spike = pol_on.step(('fg',), ts, [ts] * 3, rgb, st_spike, sm, touch_free, tm)
    assert -0.951 <= a_spike[2] <= -0.949, f'100Hz late-slot impact with 3mm spring must unwind to -0.95 cap, got {a_spike[2]}'

    # 5. Moderate force (6.5N) + early tactile slip (0.35) -> combined eff_jam > 8.5N triggers immediate retreat!
    ts = 9 * 100_000_000
    st_slip = np.zeros((10, STATE_DIM), np.float32)
    st_slip[:, 2] = -6.5
    st_slip[:, 14] = 0.0015
    touch_slip = np.full_like(touch_free, 0.35)
    a_slip = pol_on.step(('fg',), ts, [ts] * 3, rgb, st_slip, sm, touch_slip, tm)
    assert a_slip[2] <= -0.65, f'tactile slip at 6.5N with 1.5mm spring must unwind cleanly, got {a_slip[2]}'

    # 6. Dynamic free-space +2.2N Fz drift + blocked velocity (<4mm/s) + lateral bending (tey=5mm)
    pol_on.reset()
    assert pol_on._fz_free_bias == 0.0
    for idx in range(1, 16):
        ts = idx * 100_000_000
        st_free = np.zeros((10, STATE_DIM), np.float32)
        st_free[:, 2] = +2.2  # realistic free-space positive friction drift
        st_free[:, 8] = 0.015  # 15 mm/s free motion
        pol_on.step(('fg_bias',), ts, [ts] * 3, rgb, st_free, sm, touch_free, tm)
    assert pol_on._fz_free_bias > 1.8
    # Blocked motion: raw Fz=-1.3N looks mild, but relative jam = 2.0 - (-1.3) = 3.3N with tez=2.4mm & twz=2mm/s -> velocity capped!
    ts = 16 * 100_000_000
    st_blk = np.zeros((10, STATE_DIM), np.float32)
    st_blk[:, 2] = -1.3
    st_blk[:, 8] = 0.002   # 2.0 mm/s stalled!
    st_blk[:, 14] = 0.0024  # +2.4 mm spring
    a_blk = pol_on.step(('fg_bias',), ts, [ts] * 3, rgb, st_blk, sm, touch_free, tm)
    assert a_blk[2] <= 0.201, f'blocked motion under load must be softly capped <=0.20, got {a_blk[2]}'
    # Moderate raw Fz=-6.3N with +2.0N drift + 5mm Y-bending -> rel_jam=8.3N + bend_boost -> immediate full unwind!
    ts = 17 * 100_000_000
    st_bend = np.zeros((10, STATE_DIM), np.float32)
    st_bend[:, 2] = -6.3
    st_bend[:, 13] = 0.0050  # +5.0 mm Y bending
    st_bend[:, 14] = 0.0045  # +4.5 mm Z spring
    a_bend = pol_on.step(('fg_bias',), ts, [ts] * 3, rgb, st_bend, sm, touch_free, tm)
    assert -0.951 <= a_bend[2] <= -0.949 and float(np.max(np.abs(a_bend[3:6]))) == 0.0

    # 7. Align-before-push coupling (rot_norm > 0.25 & skew_effort > 0.28): slows +Z to probe speed while keeping XY/rot full speed!
    with torch.no_grad():
        bias_tilt_fast = torch.tensor([0.20, -0.15, 1.10, 0.25, -0.28, 0.10], dtype=torch.float32)
        out_lin.bias.copy_(bias_tilt_fast.repeat(6))
    pol_off.reset()
    pol_on.reset()
    st_free_tilt = np.zeros((10, STATE_DIM), np.float32)
    st_free_tilt[:, 2] = -1.0
    a_tilt_off = pol_off.step(('fg_tilt',), 100_000_000, [100_000_000] * 3, rgb, st_free_tilt, sm, touch_free, tm)
    a_tilt_on = pol_on.step(('fg_tilt',), 100_000_000, [100_000_000] * 3, rgb, st_free_tilt, sm, touch_free, tm)
    assert float(np.linalg.norm(a_tilt_off[3:6])) > 0.35
    assert 0.19 <= a_tilt_on[2] <= 0.35, f'large tilt+vertical adjustment must slow +Z to probe speed, off={a_tilt_off[2]}, on={a_tilt_on[2]}'
    assert np.allclose(a_tilt_on[:2], a_tilt_off[:2], atol=1e-7)
    assert np.allclose(a_tilt_on[3:6], a_tilt_off[3:6], atol=1e-7)
    # Gentle probe forward push (a_z <= 0.22) under large tilt must remain strictly untouched!
    with torch.no_grad():
        bias_tilt_gentle = torch.tensor([0.20, -0.15, 0.20, 0.25, -0.28, 0.10], dtype=torch.float32)
        out_lin.bias.copy_(bias_tilt_gentle.repeat(6))
    pol_off.reset()
    pol_on.reset()
    a_gent_off = pol_off.step(('fg_tilt2',), 100_000_000, [100_000_000] * 3, rgb, st_free_tilt, sm, touch_free, tm)
    a_gent_on = pol_on.step(('fg_tilt2',), 100_000_000, [100_000_000] * 3, rgb, st_free_tilt, sm, touch_free, tm)
    assert np.allclose(a_gent_on, a_gent_off, atol=1e-7)

    # 7b. In-cage tactile rotation compliance: smooth in-cage glide (a_z >= 0.30, vz >= 6 mm/s)
    # with fingertip wall shear (tc_diff >= 0.13) damps accidental pitch/yaw prying by 85%
    # while leaving free-space rotation (tc_diff ~ 0) and slow rim alignment (vz < 6 mm/s) untouched!
    with torch.no_grad():
        bias_incage = torch.tensor([0.02, -0.02, 0.72, 0.24, -0.18, 0.03], dtype=torch.float32)
        out_lin.bias.copy_(bias_incage.repeat(6))
    pol_off.reset()
    pol_on.reset()
    st_free_glide = np.zeros((10, STATE_DIM), np.float32)
    st_free_glide[:, 2] = -0.5
    st_free_glide[:, 8] = 0.018  # +18 mm/s smooth forward glide
    # Tick 1 establishes tactile baseline (tc_diff=0): rotation stays 100% untouched
    a_c1_off = pol_off.step(('fg_cage',), 100_000_000, [100_000_000] * 3, rgb, st_free_glide, sm, touch_free, tm)
    a_c1_on = pol_on.step(('fg_cage',), 100_000_000, [100_000_000] * 3, rgb, st_free_glide, sm, touch_free, tm)
    assert np.allclose(a_c1_on[3:6], a_c1_off[3:6], atol=1e-6)
    # Tick 2 inside cage with tactile shear=0.18 & vz=18 mm/s: rot damped to ~15%, a_z untouched!
    touch_cage = np.full_like(touch_free, 0.18)
    a_c2_off = pol_off.step(('fg_cage',), 200_000_000, [200_000_000] * 3, rgb, st_free_glide, sm, touch_cage, tm)
    a_c2_on = pol_on.step(('fg_cage',), 200_000_000, [200_000_000] * 3, rgb, st_free_glide, sm, touch_cage, tm)
    assert np.allclose(a_c2_on[3:6], a_c2_off[3:6] * 0.15, atol=1e-5)
    assert np.isclose(a_c2_on[2], a_c2_off[2], atol=1e-5)
    # Tick 3 slow rim alignment (vz=2 mm/s) even with tactile contact: rotation NOT damped!
    st_rim_slow = st_free_glide.copy()
    st_rim_slow[:, 8] = 0.002
    a_c3_off = pol_off.step(('fg_cage',), 300_000_000, [300_000_000] * 3, rgb, st_rim_slow, sm, touch_cage, tm)
    a_c3_on = pol_on.step(('fg_cage',), 300_000_000, [300_000_000] * 3, rgb, st_rim_slow, sm, touch_cage, tm)
    assert np.allclose(a_c3_on[3:6], a_c3_off[3:6], atol=1e-5)

    # 7c. Deep in-cage bottom-out hold: after >=16 mm smooth tactile cage glide,
    # hitting the back connector (~8-10N + tactile shear) holds cleanly at a_z=0.0
    # with zero pullback and no anti-stall jitter, while extreme overload (>=15N) still retreats!
    pol_seat = StereoSpatialCachedPolicy(
        model, device='cpu', force_guard_enabled=True, anti_stall_enabled=True,
        anti_stall_ticks=3, temporal_ensemble_k=0.9,
    )
    # Establish baseline on tick 1, then glide 10 ticks at +20 mm/s under tactile wall contact -> 20 mm >= 16 mm
    st_glide20 = np.zeros((10, STATE_DIM), np.float32)
    st_glide20[:, 2] = -1.0
    st_glide20[:, 8] = 0.020
    pol_seat.step(('fg_seat',), 100_000_000, [100_000_000] * 3, rgb, st_glide20, sm, touch_free, tm)
    for k in range(2, 12):
        ts = k * 100_000_000
        pol_seat.step(('fg_seat',), ts, [ts] * 3, rgb, st_glide20, sm, touch_cage, tm)
    assert pol_seat._incage_slide_mm >= 19.5
    # Back connector bottom-out (fz=-8.5N, tc_diff=0.18 -> eff_jam >= 8.5N): must hold at 0.0, NEVER retreat!
    st_bottom = np.zeros((10, STATE_DIM), np.float32)
    st_bottom[:, 2] = -8.5
    st_bottom[:, 8] = 0.0
    st_bottom[:, 14] = 0.0030
    for k in range(12, 18):
        ts = k * 100_000_000
        a_bot = pol_seat.step(('fg_seat',), ts, [ts] * 3, rgb, st_bottom, sm, touch_cage, tm)
        assert float(a_bot[2]) == 0.0, f'bottom-out inside cage must hold at 0.0, got {a_bot[2]}'
        assert float(np.max(np.abs(a_bot[3:6]))) == 0.0
    assert pol_seat.force_guard_retreat_ticks == 0
    assert pol_seat.anti_stall_active_ticks == 0
    # Extreme hardware overload (fz=-17.0N >= 15.0N) MUST still trigger protective retreat!
    st_overload = st_bottom.copy()
    st_overload[:, 2] = -17.0
    a_over = pol_seat.step(('fg_seat',), 18 * 100_000_000, [18 * 100_000_000] * 3, rgb, st_overload, sm, touch_cage, tm)
    assert float(a_over[2]) <= -0.50
    assert pol_seat.force_guard_retreat_ticks == 1
    pol_seat.reset()
    assert pol_seat._incage_slide_mm == 0.0

    # 7d. In-cage latch spring glide (Ep 28 fix): once >=3mm into cage and pushing over a normal 5.5N latch spring
    # (fz=-5.5N, tez=3.6mm, vz=14mm/s), pre_brake MUST NOT stall forward motion AND rotation compliance MUST stay active!
    st_latch_enter = np.zeros((10, STATE_DIM), np.float32)
    st_latch_enter[:, 2] = -1.0
    st_latch_enter[:, 8] = 0.018
    pol_seat.step(('fg_latch',), 100_000_000, [100_000_000] * 3, rgb, st_latch_enter, sm, touch_free, tm)
    for k in range(2, 5):  # 3 ticks x 1.8mm = 5.4mm >= 3.0mm entered cage
        ts = k * 100_000_000
        pol_seat.step(('fg_latch',), ts, [ts] * 3, rgb, st_latch_enter, sm, touch_cage, tm)
    assert pol_seat._incage_slide_mm >= 5.0
    st_latch_spring = np.zeros((10, STATE_DIM), np.float32)
    st_latch_spring[:, 2] = -5.5
    st_latch_spring[:, 8] = 0.014
    st_latch_spring[:, 14] = 0.0036
    a_latch = pol_seat.step(('fg_latch',), 500_000_000, [500_000_000] * 3, rgb, st_latch_spring, sm, touch_cage, tm)
    assert float(a_latch[2]) >= 0.55, f'normal 5.5N in-cage spring glide must NOT be pre-braked, got {a_latch[2]}'
    assert float(np.linalg.norm(a_latch[3:6])) <= 0.06, f'in-cage rot compliance must stay active at 5.5N, got {a_latch[3:6]}'

    # 7e. Gentle rim-lift protection (Ep 27 fix): when policy ALREADY stopped pushing (a_z <= 0.05) to lift on rim
    # at moderate load (fz=-6.8N + 2.2N bias -> 9.0N, tez=2.0mm, no tactile slip), relieve gently (-0.22) instead of -0.85 yank!
    with torch.no_grad():
        bias_rim_lift = torch.tensor([0.0, 0.33, -0.01, 0.0, 0.0, 0.0], dtype=torch.float32)
        out_lin.bias.copy_(bias_rim_lift.repeat(6))
    pol_lift = StereoSpatialCachedPolicy(model, device='cpu', force_guard_enabled=True, temporal_ensemble_k=0.9)
    for k in range(1, 15):
        ts = k * 100_000_000
        st_f = np.zeros((10, STATE_DIM), np.float32)
        st_f[:, 2] = +3.8  # high free-space positive drift capped cleanly at 2.2N
        pol_lift.step(('fg_lift',), ts, [ts] * 3, rgb, st_f, sm, touch_free, tm)
    assert pol_lift._fz_free_bias <= 2.21
    st_rim_touch = np.zeros((10, STATE_DIM), np.float32)
    st_rim_touch[:, 2] = -6.8
    st_rim_touch[:, 14] = 0.0020
    a_lift = pol_lift.step(('fg_lift',), 15 * 100_000_000, [15 * 100_000_000] * 3, rgb, st_rim_touch, sm, np.full_like(touch_free, 0.12), tm)
    assert -0.25 <= float(a_lift[2]) <= -0.15, f'gentle rim lift must relieve softly (~-0.22), not yank -0.85, got {a_lift[2]}'

    # 7f. Tactile-verified joint-stiction hysteresis unlock (Ep 37 fix):
    # Slow unloaded retreat in empty air with fake -3.8N stiction wrench (tc_diff < 0.025, tez <= 0.4mm, vz <= 1mm/s)
    # must stay untouched for first 7 ticks, then gently nudge +Z to +0.18 on tick 8 to break stiction;
    # any real tactile contact (tc_diff=0.06) or positive spring compression (tez=1.2mm) MUST immediately exit!
    with torch.no_grad():
        bias_hyst = torch.tensor([0.0, -0.02, -0.08, 0.0, 0.0, 0.0], dtype=torch.float32)
        out_lin.bias.copy_(bias_hyst.repeat(6))
    pol_hyst = StereoSpatialCachedPolicy(model, device='cpu', force_guard_enabled=True, temporal_ensemble_k=0.9)
    st_init = np.zeros((10, STATE_DIM), np.float32)
    pol_hyst.step(('fg_hyst',), 100_000_000, [100_000_000] * 3, rgb, st_init, sm, touch_free, tm)
    st_hyst = np.zeros((10, STATE_DIM), np.float32)
    st_hyst[:, 1] = +2.2
    st_hyst[:, 2] = -3.8
    st_hyst[:, 8] = -0.002   # -2 mm/s slow retreat
    st_hyst[:, 14] = -0.0005 # -0.5 mm relaxed/negative tracking error
    touch_unloaded = np.full_like(touch_free, 0.015)
    for k in range(2, 9):  # 7 ticks: still strictly waiting (no unlock yet!)
        ts = k * 100_000_000
        a_w = pol_hyst.step(('fg_hyst',), ts, [ts] * 3, rgb, st_hyst, sm, touch_unloaded, tm)
        assert float(a_w[2]) < 0.0
    assert pol_hyst.hysteresis_unlock_ticks == 0
    # Tick 8 of lock: gentle +0.18 unlock nudge triggers!
    a_un = pol_hyst.step(('fg_hyst',), 9 * 100_000_000, [9 * 100_000_000] * 3, rgb, st_hyst, sm, touch_unloaded, tm)
    assert np.isclose(float(a_un[2]), 0.18, atol=1e-5)
    assert pol_hyst.hysteresis_unlock_ticks == 1
    # Any real tactile contact (tc_diff=0.06) immediately exits unlock!
    a_real = pol_hyst.step(('fg_hyst',), 10 * 100_000_000, [10 * 100_000_000] * 3, rgb, st_hyst, sm, np.full_like(touch_free, 0.06), tm)
    assert float(a_real[2]) < 0.0 and pol_hyst._hyst_ticks == 0
    # Positive spring compression (tez=+1.2mm) never accumulates lock!
    st_real_push = st_hyst.copy()
    st_real_push[:, 14] = 0.0012
    for k in range(11, 21):
        ts = k * 100_000_000
        pol_hyst.step(('fg_hyst',), ts, [ts] * 3, rgb, st_real_push, sm, touch_unloaded, tm)
    assert pol_hyst._hyst_ticks == 0 and pol_hyst.hysteresis_unlock_ticks == 1
    pol_hyst.reset()
    assert pol_hyst._hyst_ticks == 0 and pol_hyst.hysteresis_unlock_ticks == 0

    # 8. Online worker anti-poisoning filter blocks noisy high-force / tactile-slip successes
    from omi_hil_rl.a_insertion.multirate.residual_worker import is_noisy_slip_success
    st_clean = np.zeros((10, 10, 6), np.float32)
    st_clean[..., 2] = -4.5
    tc_clean = np.zeros((10, 2, 5, 16, 24), np.float32)
    assert is_noisy_slip_success({'state': st_clean, 'touch': tc_clean}) is None
    st_noisy = st_clean.copy()
    st_noisy[5, :, 2] = -16.9
    assert 'high_force' in (is_noisy_slip_success({'state': st_noisy, 'touch': tc_clean}) or '')
    tc_slip = tc_clean.copy()
    tc_slip[6:] = 0.45
    assert 'tactile_slip' in (is_noisy_slip_success({'state': st_clean, 'touch': tc_slip}) or '')

    pol_on.reset()
    assert pol_on._touch_baseline is None and pol_on._fz_free_bias == 0.0 and pol_on._incage_slide_mm == 0.0 and pol_on.force_guard_active_ticks == 0 and pol_on.force_guard_retreat_ticks == 0


def test_rlpd_anti_hover_lifts_unloaded_aligned_crawl_only(tmp_path):
    torch.manual_seed(505)
    model = StereoSpatialPolicy(
        head_type='chunk', chunk_k=6, frame_offsets=(-4, -2, 0),
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
    ).eval()
    ckpt = tmp_path / 'base_antihover.pt'
    arch_cfg = dict(
        head_type='chunk', chunk_k=6, frame_offsets=[-4, -2, 0],
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
        temporal_ensemble_k=0.90, use_temporal_ensemble=True, with_residual=False,
    )
    save_stereo_spatial_checkpoint(ckpt, model, contract={'role': 'test'}, arch_config=arch_cfg)
    cfg = ResidualRLPDConfig(
        critic_warmup_updates=0,
        actor_update_every=1,
        batch_size=32,
        cql_weight=0.0,
        demo_bc_weight=0.0,
        residual_l2_weight=0.10,
        forward_speed_weight=0.0,
        anti_hover_weight=2.0,
        anti_hover_target_z=0.22,
        high_force_soft_weight=1.0,
        retreat_preserve_weight=2.0,
        residual_scale=(0.0, 0.0, 0.18, 0.0, 0.0, 0.0),
        actor_lr=3e-3,
    )
    learner = ResidualRLPDLearner(ckpt, cfg=cfg, device='cpu', seed=7)
    # Four distinct latent buckets (16 samples each):
    # 0: unloaded, aligned, slow hover (base_z=0.04) -> MUST get positive +delta_z!
    # 1: lateral flight (base_x=0.50, base_z=0.04) -> MUST NOT get boosted!
    # 2: large tilt turn (base_ry=0.35, base_z=0.04) -> MUST NOT get boosted!
    # 3: heavy contact (jam_fz=9.0N, base_z=0.04) -> MUST stay <= 0!
    n = 64
    lat = np.zeros((n, 256), dtype=np.float32)
    base_a = np.zeros((n, 6), dtype=np.float32)
    jam = np.zeros(n, dtype=np.float32)
    boot = np.ones(n, dtype=np.float32)
    for k in range(4):
        sl = slice(k * 16, (k + 1) * 16)
        lat[sl, k] = 1.0
        base_a[sl, 2] = 0.04
    base_a[16:32, 0] = 0.50
    base_a[32:48, 4] = 0.35
    jam[48:64] = 9.0
    learner.demo_pool.add_batch(lat, base_a, base_a, np.zeros(n, np.float32), lat, base_a, boot, jam_fz=jam)
    for _ in range(80):
        learner.update_step()
    with torch.inference_mode():
        lt = torch.as_tensor(lat[[0, 16, 32, 48]])
        bt = torch.as_tensor(base_a[[0, 16, 32, 48]])
        d, _ = learner.actor(lt, bt, deterministic=True)
        dz = d[:, 2].numpy()
    assert dz[0] > 0.10, f'unloaded aligned crawl must be lifted toward probe speed, got dz={dz}'
    assert dz[1] < 0.03, f'lateral flight must NOT be pushed forward prematurely, got dz={dz}'
    assert dz[2] < 0.04, f'large rotation turn must NOT be pushed forward prematurely, got dz={dz}'
    assert dz[3] <= 0.01, f'heavy contact must NEVER be pushed forward, got dz={dz}'


def test_rlpd_bounded_speed_latch_preserve_and_damped_soft(tmp_path):
    """Verify well-posed bounded speed, normal 5.5N latch preservation, and damped >7.2N soft-compliance."""
    torch.manual_seed(606)
    model = StereoSpatialPolicy(
        head_type='chunk', chunk_k=6, frame_offsets=(-4, -2, 0),
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
    ).eval()
    ckpt = tmp_path / 'base_antidrift.pt'
    arch_cfg = dict(
        head_type='chunk', chunk_k=6, frame_offsets=[-4, -2, 0],
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
        temporal_ensemble_k=0.90, use_temporal_ensemble=True, with_residual=False,
    )
    save_stereo_spatial_checkpoint(ckpt, model, contract=_make_contract(), arch_config=arch_cfg)

    cfg = ResidualRLPDConfig(
        critic_warmup_updates=0,
        actor_update_every=1,
        batch_size=64,
        cql_weight=0.0,
        demo_bc_weight=0.0,
        demo_bc_no_brake_z=True,
        residual_l2_weight=0.35,
        retreat_preserve_weight=5.0,
        forward_speed_weight=2.8,
        forward_speed_cap_dz=0.032,
        forward_speed_min_base_z=0.16,
        forward_speed_max_base_z=0.55,
        forward_speed_xy_sigma=0.18,
        forward_speed_rot_sigma=0.20,
        high_force_soft_weight=1.45,
        high_force_soft_min_n=7.2,
        high_force_soft_damp_frac=0.10,
        latch_preserve_max_n=6.2,
        residual_scale=(0.0, 0.0, 0.18, 0.0, 0.0, 0.0),
        actor_lr=2e-3,
    )
    learner = ResidualRLPDLearner(ckpt, cfg=cfg, device='cpu', seed=11)
    # 4 distinct buckets (16 samples each):
    # 0: aligned moderate cruise (base_z=0.32, jam=0N) -> bounded boost <= 0.045 (never diverges to +0.18!)
    # 1: fast/skewed pre-impact (base_z=0.72, rot=0.30, jam=0N) -> zero plunge surge!
    # 2: normal 5.5N latch seating (base_z=0.12, jam=5.5N) -> stays firmly positive!
    # 3: heavy 11.5N wall jam (base_z=0.30, jam=11.5N) -> unloads strongly negative!
    n = 64
    lat = np.zeros((n, 256), dtype=np.float32)
    base_a = np.zeros((n, 6), dtype=np.float32)
    jam = np.zeros(n, dtype=np.float32)
    for k in range(4):
        lat[k * 16:(k + 1) * 16, k] = 1.0
    base_a[0:16, 2] = 0.32
    base_a[16:32, 2] = 0.72
    base_a[16:32, 4] = 0.30
    base_a[32:48, 2] = 0.12
    jam[32:48] = 5.5
    base_a[48:64, 2] = 0.30
    jam[48:64] = 11.5
    learner.demo_pool.add_batch(lat, base_a, base_a, np.zeros(n, np.float32), lat, base_a, np.zeros(n, np.float32), jam_fz=jam)
    with torch.no_grad():
        for p in learner.critics.parameters():
            p.zero_()
    for _ in range(120):
        learner.update_step()
    with torch.inference_mode():
        d, _ = learner.actor(torch.as_tensor(lat[[0, 16, 32, 48]]), torch.as_tensor(base_a[[0, 16, 32, 48]]), deterministic=True)
        dz = d[:, 2].numpy()
    assert 0.004 < dz[0] <= 0.045, f'moderate cruise must get bounded boost, got dz={dz[0]:+.4f}'
    assert dz[1] < 0.012, f'fast/skewed pre-impact must NOT surge, got dz={dz[1]:+.4f}'
    assert (0.12 + dz[2]) > 0.04, f'normal 5.5N latch seating must stay positive, got total_z={0.12 + dz[2]:+.4f}'
    assert dz[3] < -0.04, f'11.5N heavy jam must still unload strongly negative, got dz={dz[3]:+.4f}'


def test_rlpd_full_cql_lcb_anchor_and_state_persistence(tmp_path):
    """Verify full-batch CQL on online pool, conservative LCB actor, Q-norm cap, and anchor persistence."""
    torch.manual_seed(707)
    model = StereoSpatialPolicy(
        head_type='chunk', chunk_k=6, frame_offsets=(-4, -2, 0),
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
    ).eval()
    ckpt = tmp_path / 'base_cql_anc.pt'
    arch_cfg = dict(
        head_type='chunk', chunk_k=6, frame_offsets=[-4, -2, 0],
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
        temporal_ensemble_k=0.90, use_temporal_ensemble=True, with_residual=False,
    )
    save_stereo_spatial_checkpoint(ckpt, model, contract=_make_contract(), arch_config=arch_cfg)

    cfg = ResidualRLPDConfig(
        critic_warmup_updates=0,
        actor_update_every=1,
        batch_size=16,
        hidden_dim=64,
        cql_weight=0.5,
        cql_online_weight=0.5,
        actor_q_lcb_beta=0.5,
        actor_q_norm_cap=1.5,
        anchor_l2_weight=1.0,
        actor_ema_tau=0.05,
        actor_lr_decay_updates=100,
        actor_lr_min_scale=0.20,
    )
    learner = ResidualRLPDLearner(ckpt, cfg=cfg, device='cpu', seed=17)
    ep = _synthetic_episode(n=20, seed=55, human_only=False)
    learner.admit_episode('online_only', ep, outcome='autonomous_success')
    assert len(learner.demo_pool) == 0 and len(learner.online_pool) > 0

    # Online-only buffer MUST still exercise CQL when cql_online_weight > 0
    m = learner.update_step()
    assert np.isfinite(m['cql_loss']) and np.isfinite(m['q_std']) and np.isfinite(m['actor_loss'])

    # Snapshot anchor, perturb live actor, verify save/load preserves anchor_actor accurately
    with torch.no_grad():
        learner.ema_actor.mean.bias.copy_(torch.tensor([0.01, -0.02, 0.03, 0.0, 0.0, 0.0]))
    learner.snapshot_anchor()
    assert learner.anchor_actor is not None

    st_path = tmp_path / 'learner_state.pt'
    learner.save_learner_state(st_path)
    learner2 = ResidualRLPDLearner(ckpt, cfg=cfg, device='cpu', seed=17)
    learner2.load_learner_state(st_path)
    assert learner2.anchor_actor is not None
    assert torch.allclose(learner2.anchor_actor.mean.bias, learner.anchor_actor.mean.bias)


def test_rlpd_upgraded_safety_audit_and_worker_rollback(tmp_path):
    """Verify upgraded safety audit catches latch/fast/anchor drift, noisy rescue filter works, and worker rolls back."""
    from omi_hil_rl.a_insertion.multirate.residual_worker import ResidualRLPDWorker, is_noisy_slip_success

    # 1. Noisy force_guard rescue filter catches Ep22/Ep25-style full-reverse yanks while passing clean wins
    st_ok = np.zeros((10, 10, 6), np.float32)
    st_ok[..., 2] = -5.5
    tc_ok = np.zeros((10, 2, 5, 16, 24), np.float32)
    act_clean = np.zeros((10, 6), np.float32)
    act_clean[:, 2] = 0.25
    act_clean[5, 2] = -0.10
    pol_mask = np.ones(10, dtype=bool)
    assert is_noisy_slip_success({'state': st_ok, 'touch': tc_ok, 'actions': act_clean, 'policy': pol_mask}) is None
    act_rescue = act_clean.copy()
    act_rescue[5, 2] = -0.82
    assert 'force_guard_rescue' in (
        is_noisy_slip_success({'state': st_ok, 'touch': tc_ok, 'actions': act_rescue, 'policy': pol_mask}) or ''
    )

    # 2. Upgraded safety audit catches latch reversal, pre-impact fast surge, and anchor drift
    torch.manual_seed(808)
    model = StereoSpatialPolicy(
        head_type='chunk', chunk_k=6, frame_offsets=(-4, -2, 0),
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
    ).eval()
    ckpt = tmp_path / 'base_audit.pt'
    arch_cfg = dict(
        head_type='chunk', chunk_k=6, frame_offsets=[-4, -2, 0],
        flow_hidden=64, flow_steps=1, flow_n_samples=1,
        fuse_type='gated', flow_arch='res_chunk', flow_solver='euler',
        temporal_ensemble_k=0.90, use_temporal_ensemble=True, with_residual=False,
    )
    save_stereo_spatial_checkpoint(ckpt, model, contract=_make_contract(), arch_config=arch_cfg)

    cfg = ResidualRLPDConfig(
        critic_warmup_updates=0,
        actor_update_every=1,
        batch_size=16,
        hidden_dim=64,
        demo_bc_no_brake_z=True,
        forward_speed_cap_dz=0.032,
        latch_preserve_max_n=6.2,
        actor_ema_tau=0.05,
        residual_scale=(0.10, 0.10, 0.18, 0.06, 0.10, 0.04),
    )
    learner = ResidualRLPDLearner(ckpt, cfg=cfg, device='cpu', seed=23)
    # Populate both normal 5.5N latch seating states AND fast pre-impact states
    n = 40
    lat = np.zeros((n, 256), dtype=np.float32)
    base_a = np.zeros((n, 6), dtype=np.float32)
    jam = np.zeros(n, dtype=np.float32)
    base_a[:20, 2] = 0.08
    jam[:20] = 5.5
    base_a[20:, 2] = 0.65
    jam[20:] = 0.5
    learner.demo_pool.add_batch(lat, base_a, base_a, np.ones(n, np.float32), lat, base_a, np.zeros(n, np.float32), jam_fz=jam)

    learner.snapshot_anchor()
    ok = learner.audit_actor_safety()
    assert ok['passed'] is True and ok['n_latch'] == 20 and ok['n_fast'] == 20 and ok['anchor_drift_l2'] == 0.0

    # Inject latch reversal (-0.11 in Z) -> must block on latch_rev_rate & latch_mean_delta_z & anchor_drift_l2!
    with torch.no_grad():
        learner.ema_actor.mean.bias[2] = -0.8
    bad_latch = learner.audit_actor_safety()
    assert bad_latch['passed'] is False
    assert 'latch_rev_rate' in bad_latch['reason'] and 'anchor_drift_l2' in bad_latch['reason']

    # Inject fast pre-impact +Z surge (+0.11 in Z) -> must block on fast_p95_delta_z & fast_mean_delta_z!
    with torch.no_grad():
        learner.ema_actor.mean.bias[2] = +0.8
    bad_fast = learner.audit_actor_safety()
    assert bad_fast['passed'] is False
    assert 'fast_p95_delta_z' in bad_fast['reason']

    # 3. Worker rollback on failed safety audit restores exact pre-update actor weights
    run_dir = tmp_path / 'run_rb'
    ep_dir = run_dir / 'episodes' / 'ep_rb_01'
    ep_dir.mkdir(parents=True)
    ep = _synthetic_episode(n=14, seed=91, human_only=False)
    ep_meta = dict(episode_id='ep_rb_01', source='online_rl', success=True, outcome='success', human_intervened=False)
    np.savez(ep_dir / 'native_episode.npz', **ep, metadata=json.dumps(ep_meta))
    (ep_dir / 'summary.json').write_text(json.dumps(dict(id='ep_rb_01', outcome='success')))

    worker = ResidualRLPDWorker(
        base_checkpoint=ckpt,
        output_dir=tmp_path / 'worker_rb',
        run_dirs=[run_dir],
        cfg=ResidualRLPDConfig(
            batch_size=8, critic_warmup_updates=0, actor_update_every=1, hidden_dim=64,
            actor_ema_tau=0.5, actor_lr=1e-2, anchor_l2_weight=0.0, anchor_audit_max_l2=1e-6,
        ),
        device='cpu',
        seed=5,
        warmup_updates=0,
        min_updates_per_episode=6,
        max_updates_per_episode=6,
        rollback_on_audit_fail=True,
    )
    worker.initialize()
    worker.learner.snapshot_anchor()
    before_bias = worker.learner.actor.mean.bias.detach().clone()
    before_ema = worker.learner.ema_actor.mean.bias.detach().clone()
    res = worker.poll_once()
    assert res['new_episodes'] == 1
    assert res['published'] is False
    assert res['rolled_back'] is True
    assert worker.rollback_count == 1
    assert torch.allclose(worker.learner.actor.mean.bias, before_bias)
    assert torch.allclose(worker.learner.ema_actor.mean.bias, before_ema)
