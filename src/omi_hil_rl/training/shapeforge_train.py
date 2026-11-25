"""MuJoCo -> two cameras -> OMI episode/replay -> visual SAC -> updated rollout.

Collection and learning alternate in one process, using the existing OMI
spool, disk replay, learner, checkpoint publication and actor loader.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random

import imageio.v2 as imageio
import numpy as np
import torch

from omi_hil_rl.hil.exchange import EpisodeSpool, atomic_json, owner_lock, publish
from omi_hil_rl.hil.learner import run_learner
from omi_hil_rl.hil.networks import SAC, load_actor
from omi_hil_rl.hil.observation_storage import FrameWriter
from omi_hil_rl.hil.shutdown import graceful_stop
from .shapeforge_config import ShapeForgeConfig, sha256, visual_recipe, make_sim_environment
from .transition_replay import TransitionReplay


@torch.inference_mode()
def action_from_actor(actor, observation, device, deterministic=False):
    tensors = {key: torch.as_tensor(value, device=device)[None] for key, value in observation.items()}
    return actor.sample(tensors, deterministic)[0][0].cpu().numpy()


@torch.inference_mode()
def image_use_probe(actor, observation, device):
    """Ablate each view separately, holding all other inputs fixed."""
    tensors = {key: torch.as_tensor(value, device=device)[None] for key, value in observation.items()}
    baseline = actor.sample(tensors, True)[0]
    features = actor.encoder(tensors)
    result = {}
    for key in ("rgb", "wrist_rgb"):
        changed = dict(tensors, **{key: torch.zeros_like(tensors[key])})
        result[key] = dict(feature_max_delta=float((actor.encoder(changed) - features).abs().max()),
                           action_max_delta=float((actor.sample(changed, True)[0] - baseline).abs().max()))
        if result[key]["feature_max_delta"] <= 1e-7 or result[key]["action_max_delta"] <= 1e-8:
            raise RuntimeError(f"{key} does not affect the actual visual actor")
    return result


def camera_evidence(env):
    result = {}
    for name in ("head_rgb", "wrist_rgb"):
        image = env.render_camera(name)
        segment = env.render_camera(name, segmentation=True)
        counts = {kind: int(sum(((segment[:, :, 0] == i) & (segment[:, :, 1] == 5)).sum()
                    for i in range(env.model.ngeom) if env.model.geom(i).name.startswith(("optical_" + kind, "sim_" + kind))))
                  for kind in ("module", "socket")}
        if min(counts.values()) < 10 or image.std() < 1:
            raise RuntimeError(f"uninformative or occluded camera {name}: {counts}")
        result[name] = dict(shape=list(image.shape), std=float(image.std()), visible_pixels=counts)
    return result


def evaluate(config, actor, device, output, seed):
    from omi_shapeforge.sim.vision_env import DualCameraPreinsertEnv
    env = make_sim_environment(config)
    frames, total, final = [], 0., {}
    try:
        obs, _ = env.reset(seed=seed)
        frames.append(env.render())
        for step in range(config.max_steps):
            obs, reward, terminated, truncated, final = env.step(action_from_actor(actor, obs, device, True))
            total += reward
            frames.append(env.render())
            if terminated or truncated:
                break
        imageio.mimsave(output, frames, duration=100, loop=0)
        return dict(seed=seed, steps=step + 1, total_reward=total, is_success=final["is_success"],
                    tcp_error_m=final["tcp_error_m"], terminated=terminated, truncated=truncated,
                    replay_written=False, deterministic=True)
    finally:
        env.close()


def run(args, should_stop=lambda: False):
    from omi_shapeforge.sim.vision_env import DualCameraPreinsertEnv
    import mujoco
    import gymnasium
    import stable_baselines3

    if min(args.episodes, args.updates_per_episode, args.batch_size, args.capacity, args.threads) < 1:
        raise ValueError("training counts must be positive")
    if args.capacity < args.max_steps:
        raise ValueError("replay capacity must hold a complete episode")
    if args.rule_dataset is not None and not args.resume and (args.bc_steps < 1 or args.critic_warmup_updates < 0):
        raise ValueError("rule BC steps must be positive and critic warmup nonnegative")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    config = ShapeForgeConfig.from_scene(args.scene_dir, args.max_steps)
    contract = config.replay_contract()
    run_dir = args.run.resolve()
    if not args.resume:
        run_dir.mkdir(parents=True, exist_ok=False)
    elif not (run_dir / "learner.pt").is_file():
        raise ValueError("resume requires an existing simulation learner checkpoint")
    with owner_lock(run_dir, "simulation"):
        settings_file = run_dir / "training_settings.json"
        settings = dict(scripted_dataset=None, scripted_fraction=.5, bc_weight=0.)
        if args.resume and settings_file.exists():
            settings = json.loads(settings_file.read_text())
        if args.rule_dataset is not None:
            requested = str(args.rule_dataset.resolve())
            if args.resume and settings["scripted_dataset"] != requested:
                raise ValueError("resume rule dataset mismatch")
            if not args.resume:
                settings = dict(scripted_dataset=requested, scripted_fraction=args.rule_fraction,
                    bc_weight=args.bc_weight, bc_steps=args.bc_steps,
                    actor_learning_rate=args.actor_learning_rate,
                    critic_warmup_updates=args.critic_warmup_updates,
                    dataset_sha256=sha256(args.rule_dataset / "dataset.json"))
        if settings["scripted_dataset"] is not None:
            dataset_path = Path(settings["scripted_dataset"])
            if sha256(dataset_path / "dataset.json") != settings["dataset_sha256"]:
                raise ValueError("scripted dataset changed since initialization")
            if args.batch_size < 2 or not 0 < settings["scripted_fraction"] < 1:
                raise ValueError("rule mixing requires batch>=2 and fraction between zero and one")
        if args.resume:
            if json.loads((run_dir / "sim_config.json").read_text()) != config.to_dict():
                raise ValueError("resume simulation configuration mismatch")
            state = torch.load(run_dir / "learner.pt", map_location="cpu", weights_only=True)
            if state["contract"] != contract:
                raise ValueError("checkpoint is not from this simulation contract")
            replay_manifest = run_dir / "replay" / "manifest.json"
            if replay_manifest.exists() and json.loads(replay_manifest.read_text())["capacity"] != args.capacity:
                raise ValueError("resume replay capacity mismatch")
            # Re-publish both files from the full learner in case a previous
            # process stopped between learner.pt and actor.pt publication.
            agent = SAC.restore(state, device=args.device, expected_contract=contract)
            publish(run_dir, agent)
            del agent, state
        else:
            recipe = visual_recipe(args.pretrained)
            config.save(run_dir / "sim_config.json")
            atomic_json(settings_file, settings)
            atomic_json(run_dir / "recipe.json", recipe)
            atomic_json(run_dir / "contract.json", contract)
            weights = torch.load(args.pretrained, map_location="cpu", weights_only=True)
            agent = SAC(recipe, contract, device=args.device, pretrained=weights, bc_weight=settings["bc_weight"])
            if settings["scripted_dataset"] is not None:
                from .shapeforge_bc import warm_start, evaluate_test_resets
                warm_start(agent, settings["scripted_dataset"], run_dir / "rule_bc", steps=args.bc_steps,
                           batch_size=args.batch_size, seed=args.seed, should_stop=should_stop)
                evaluate_test_resets(agent, settings["scripted_dataset"], config, run_dir / "rule_bc")
                # BC learns visual adapters first. SAC initially preserves
                # those features while its new critic learns the value scale.
                bc_state = torch.load(run_dir / "rule_bc" / "actor.pt", map_location=args.device, weights_only=True)
                provenance = agent.bc_provenance
                del agent
                agent = SAC(recipe, contract, device=args.device, freeze_encoder=True,
                            critic_warmup_updates=settings["critic_warmup_updates"], bc_weight=settings["bc_weight"],
                            actor_learning_rate=settings.get("actor_learning_rate"))
                agent.initialize_bc(bc_state, provenance=provenance)
            publish(run_dir, agent)
            del agent
        existing = sorted((run_dir / "episodes").glob("episode_*"))
        start = max([int(path.name.split("_")[-1]) + 1 for path in existing], default=0)
        session_file = run_dir / f"session_{start:06d}.json"
        if session_file.exists():
            raise FileExistsError(session_file)
        atomic_json(session_file, dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            versions=dict(torch=torch.__version__, mujoco=mujoco.__version__, gymnasium=gymnasium.__version__,
                          stable_baselines3=stable_baselines3.__version__),
            source_sha256={str(path): sha256(path) for path in [Path(__file__),
                Path(__file__).with_name("shapeforge_config.py"),
                Path(__import__("omi_shapeforge.sim.vision_env", fromlist=["__file__"]).__file__),
                Path(__import__("omi_shapeforge.sim.robot_env", fromlist=["__file__"]).__file__)]}))
        env = make_sim_environment(config)
        (run_dir / "frames").mkdir(exist_ok=True)
        rows, first_probe, first_cameras = [], None, None
        try:
            for episode_index in range(start, start + args.episodes):
                if should_stop():
                    break
                actor, version, _ = load_actor(run_dir / "actor.pt", contract, args.device)
                obs, reset_info = env.reset(seed=args.seed + episode_index)
                if first_probe is None:
                    first_probe = image_use_probe(actor, obs, args.device)
                    first_cameras = camera_evidence(env)
                    imageio.imwrite(run_dir / f"cameras_{start:06d}.png", env.render())
                episode = f"episode_{episode_index:06d}"
                frames = [env.render()]
                spool = EpisodeSpool(run_dir, episode, contract, policy_version=version,
                                     frame_writer=FrameWriter(run_dir / "frames" / episode))
                total, completed, trace = 0., False, []
                stamp = reset_info["simulation_time_ns"]
                before = {key: value.detach().cpu().clone() for key, value in actor.state_dict().items()
                          if key.startswith(("head.", "encoder.model.current_projection.",
                                             "encoder.model.history_stem."))}
                for step in range(config.max_steps):
                    if should_stop():
                        break
                    action = action_from_actor(actor, obs, args.device)
                    nxt, reward, terminated, truncated, info = env.step(action)
                    next_stamp = info["simulation_time_ns"]
                    audit = dict(requested_normalized=action.tolist(), joint_targets=info["joint_targets"].tolist(),
                                 measured_tcp_delta_m=info["measured_tcp_delta_m"].tolist(),
                                 action_frame="MuJoCo world", camera_time_ns=info["camera_time_ns"],
                                 padding=info["padding"])
                    spool.append(obs, nxt, reward, terminated, truncated,
                        dict(episode=episode, step=step, observation_time_ns=stamp,
                             next_observation_time_ns=next_stamp, action_source="policy",
                             command_status="accepted_simulation_servo_target", executed_action=action,
                             policy_version=version, command_audit=audit,is_success=info["is_success"]))
                    trace.append(dict(step=step, reward=reward, terminated=terminated, truncated=truncated,
                                      is_success=info["is_success"], tcp_error_m=info["tcp_error_m"], **audit))
                    obs, stamp = nxt, next_stamp
                    total += reward
                    frames.append(env.render())
                    if terminated or truncated:
                        completed = True
                        break
                spool.finish(completed, reason="simulation episode" if completed else "interrupted; excluded from replay")
                atomic_json(spool.directory / "trace.json", trace)
                imageio.mimsave(spool.directory / "cameras.gif", frames, duration=100, loop=0)
                if not completed:
                    break
                del actor
                learner = run_learner(run_dir, config, capacity=args.capacity, batch_size=args.batch_size,
                    min_online=1, min_demo=0, updates=args.updates_per_episode,
                    publish_every=args.updates_per_episode, device=args.device, should_stop=should_stop,
                    scripted_dataset=settings["scripted_dataset"], scripted_fraction=settings["scripted_fraction"])
                updated, updated_version, _ = load_actor(run_dir / "actor.pt", contract, args.device)
                changes = {prefix: max(float((updated.state_dict()[key].detach().cpu() - value).abs().max())
                    for key, value in before.items() if key.startswith(prefix))
                    for prefix in ("head.", "encoder.model.current_projection.0.",
                                   "encoder.model.current_projection.1.", "encoder.model.history_stem.")}
                row = dict(episode=episode, steps=len(trace), policy_version=version,
                           published_version=updated_version, learner=learner, parameter_changes=changes,
                           reward=total, is_success=info["is_success"], tcp_error_m=info["tcp_error_m"])
                rows.append(row)
                atomic_json(spool.directory / "training_result.json", row)
                print(json.dumps(row), flush=True)
                del updated
            if rows and not should_stop():
                actor, version, _ = load_actor(run_dir / "actor.pt", contract, args.device)
                evaluation = evaluate(config, actor, args.device, run_dir / f"evaluation_{start:06d}.gif", args.seed + 10000 + start)
                # Independently reopen full learner and compare deterministic published actions.
                saved = torch.load(run_dir / "learner.pt", map_location=args.device, weights_only=True)
                restored = SAC.restore(saved, device=args.device, expected_contract=contract)
                obs, _ = env.reset(seed=args.seed + 20000)
                delta = float(np.max(np.abs(restored.act(obs, True) - action_from_actor(actor, obs, args.device, True))))
                if delta > 1e-6:
                    raise RuntimeError("learner and published actor reload disagree")
                with TransitionReplay.reopen(run_dir / "replay", expected_contract=contract, prefetch=False) as replay:
                    report = dict(episodes=rows, camera_evidence=first_cameras, visual_input_probe=first_probe,
                                  evaluation=evaluation, learner_updates=version, replay_size=replay.buffer.size(),
                                  replay_streams=replay.buffer.stream_counts(), checkpoint_reload_max_action_delta=delta,
                                  scope=("new equivalent contact asset; full visual training chain, policy performance reported separately"
                                         if config.task=="sim-contact-insertion-v1" else "initial visual training chain; not a learned insertion policy; contact disabled"))
                if settings["scripted_dataset"] is not None:
                    from .shapeforge_bc import evaluate_test_resets
                    test_dir = run_dir / f"rule_policy_test_{start:06d}"
                    test_dir.mkdir()
                    report["rule_demonstrations"] = settings
                    report["heldout_rule_resets"] = evaluate_test_resets(restored, settings["scripted_dataset"], config, test_dir)
                atomic_json(run_dir / f"report_{start:06d}.json", report)
                atomic_json(run_dir / "latest_report.json", report)
                return report
            return dict(interrupted=True, completed_episodes=rows)
        finally:
            env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene-dir", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--pretrained", type=Path)
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--updates-per-episode", type=int, default=4)
    p.add_argument("--capacity", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--rule-dataset", type=Path, help="separate immutable scripted demonstrations; never human labels")
    p.add_argument("--bc-steps", type=int, default=200, help="new rule-assisted runs only")
    p.add_argument("--bc-weight", type=float, default=1., help="rule imitation term during SAC")
    p.add_argument("--critic-warmup-updates", type=int, default=8, help="rule-assisted SAC critic-only warmup")
    p.add_argument("--actor-learning-rate", type=float, help="optional Actor learning rate after BC")
    p.add_argument("--rule-fraction", type=float, default=.5, help="scripted share of SAC batches")
    a = p.parse_args()
    if not a.resume and a.pretrained is None:
        p.error("new visual training requires --pretrained SERL ResNet10 backbone")
    with graceful_stop() as stop:
        print(json.dumps(run(a, stop), indent=2))


if __name__ == "__main__":
    main()
