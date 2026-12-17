"""Check plugin discovery and compatibility with the migrated algorithm APIs."""
import importlib
import json

from omi_hil_rl.policies import available_plugins


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        assert key not in result, f"Duplicate plugin metadata field: {key}"
        result[key] = value
    return result


def test_plugin_discovery_and_validation_provenance():
    plugins = {plugin.name: plugin for plugin in available_plugins()}
    assert set(plugins) == {"flow_matching", "stereo_tacformer"}
    for plugin in plugins.values():
        metadata = json.loads(
            (plugin.directory / "plugin.json").read_text(),
            object_pairs_hook=unique_fields,
        )
        assert metadata == plugin.metadata()
        assert metadata["schema"] == "omi-policy-plugin-v1"
        assert metadata["observation_contract"]
        assert metadata["action_contract"]
        importlib.import_module(metadata["algorithm_module"])
    assert plugins["flow_matching"].metadata()["real_robot_validated"] is False
    assert plugins["stereo_tacformer"].metadata()["real_robot_validated"] is True


def test_plugin_exports_keep_original_class_and_checkpoint_identity():
    from omi_hil_rl.policies import flow_matching, stereo_tacformer
    from omi_hil_rl.training.flow_matching import ActionFlow, FlowActorCritic
    from omi_hil_rl.a_insertion.multirate.stereo_tacformer import (
        StereoTacFormerPolicy,
        StereoTacFormerCachedPolicy,
    )
    assert flow_matching.ActionFlow is ActionFlow
    assert flow_matching.FlowActorCritic is FlowActorCritic
    assert stereo_tacformer.StereoTacFormerPolicy is StereoTacFormerPolicy
    assert stereo_tacformer.StereoTacFormerCachedPolicy is StereoTacFormerCachedPolicy
