"""Checks for the StereoTacFormer native-rate recording/training handoff."""
import json

import numpy as np
import pytest

from omi_hil_rl.a_insertion.audit import audit_run
from omi_hil_rl.a_insertion.config import Config
from omi_hil_rl.a_insertion.multirate.packet import NATIVE_FIELDS, check_native
from omi_hil_rl.a_insertion.multirate.residual_worker import _load_native_npz
from omi_hil_rl.a_insertion.dataset_tools import prepare_corpus
from scripts.train_stereo_tacformer import _pack_episode


def native_episode_arrays(frame_count=8):
    state = np.zeros((frame_count, 10, 25), dtype=np.float32)
    touch = np.zeros((frame_count, 3, 2, 5, 16, 24), dtype=np.float32)
    return dict(
        rgb=np.zeros((frame_count, 3, 3, 128, 128), dtype=np.uint8),
        state=state,
        state_count=np.ones_like(state, dtype=np.uint16),
        touch=touch,
        touch_count=np.ones((frame_count, 3, 2, 5), dtype=np.uint16),
        anchors=1_000_000_000 + np.arange(frame_count, dtype=np.int64) * 100_000_000,
        actions=np.zeros((frame_count, 6), dtype=np.float32),
        receipt_ok=np.ones(frame_count, dtype=bool),
        human=np.ones(frame_count, dtype=bool),
        policy=np.zeros(frame_count, dtype=bool),
        pkt_present=np.ones(frame_count, dtype=bool),
        success=np.asarray(True),
        metadata=np.asarray(json.dumps({"source": "human_demo", "success": True})),
    )


def test_native_episode_load_and_action_chunks_respect_clock_break(tmp_path):
    source = native_episode_arrays()
    source["anchors"][4:] += 80_000_000
    path = tmp_path / "native_episode.npz"
    np.savez_compressed(path, **source)

    episode, metadata = _load_native_npz(path)
    packed = _pack_episode(episode, only_human=True)

    assert metadata["source"] == "human_demo"
    assert episode["success"] is True
    assert len(packed["valid_i"]) == 8
    assert packed["chunk_m"][0].sum() == 4
    assert packed["chunk_m"][2].sum() == 2
    assert packed["chunk_m"][4].sum() == 4
    assert packed["chunk_m"][7].sum() == 1


def test_native_packet_contract_rejects_missing_or_malformed_fields():
    observation = {
        name: np.zeros(shape, dtype=dtype)
        for name, (shape, dtype) in NATIVE_FIELDS.items()
    }
    metadata = dict(native_schema="omi-a-multirate-bc-v1", episode_id="episode-1", tare_id="tare-1")

    check_native(observation, metadata)

    malformed = dict(observation)
    malformed["native_state"] = malformed["native_state"][:, :-1]
    with pytest.raises(ValueError, match="invalid native observation"):
        check_native(malformed, metadata)

    with pytest.raises(ValueError, match="incomplete native observation"):
        check_native({"native_state": observation["native_state"]}, metadata)


def test_synthetic_collection_is_blocked_from_real_bc_corpus(tmp_path):
    run = tmp_path / "synthetic-run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"mode": "synthetic_integration", "config": {}}))

    report = audit_run(run)
    assert report["ready_for_training"] is False
    assert "run_is_not_real_human_collection" in report["blocking"]
    assert "fewer_than_three_valid_real_successes" in report["blocking"]

    output = tmp_path / "corpus"
    with pytest.raises(ValueError, match="real human collection"):
        prepare_corpus([run], output, Config())
    assert not output.exists()
