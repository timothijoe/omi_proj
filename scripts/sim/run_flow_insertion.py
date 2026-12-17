"""Train and evaluate conditional flow policies in the latest local socket fixture."""
import argparse
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
from omi_hil_rl.training.flow_matching import ActionFlow, FlowActorCritic
from omi_hil_rl.sim.flow_insertion import DEFAULT_RUNTIME, build_scene
from omi_hil_rl.sim.flow_insertion.pose import add_tip_servos, run_environment
from omi_hil_rl.sim.flow_insertion.scene import digest


def write_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def episode(env, seed, policy, replay=None):
    obs, initial = env.reset(seed=seed)
    total = peak = 0.
    while True:
        action = policy(obs)
        nxt, reward, term, trunc, info = env.step(action)
        if replay is not None:
            replay.append((obs, action, [reward], nxt, [float(term)]))
        obs = nxt
        total += reward
        peak = max(peak, info["penetration_mm"])
        if term or trunc:
            return dict(seed=seed, **initial, **info, steps=env.steps, episode_return=total,
                        peak_penetration_mm=peak)


def tensors(rows):
    return tuple(torch.from_numpy(np.asarray(col, np.float32)) for col in zip(*rows))


def sample(data, batch, subset=None):
    indices = torch.randint(len(data[0]) if subset is None else len(subset), (batch,))
    if subset is not None:
        indices = subset[indices]
    return tuple(col[indices] for col in data)


def demo_sampler(data, batch):
    # Alignment and final dwell occupy only a few frames per trajectory.
    obs = data[0]
    corrections = torch.where((obs[:, :2].norm(dim=1) > .08) | (obs[:, 2].abs() < .04))[0]
    def draw():
        ordinary = sample(data[:2], batch // 2)
        rare = sample(data[:2], batch - batch // 2, corrections if len(corrections) else None)
        return tuple(torch.cat(pair) for pair in zip(ordinary, rare))
    return draw


def policy_action(actor, obs, rng):
    with torch.no_grad():
        noise = torch.from_numpy(rng.standard_normal((1, actor.actions)).astype(np.float32))
        return actor(torch.from_numpy(obs[None]), noise)[0].numpy()


def evaluate(env, actor, seeds):
    results = []
    for seed in seeds:
        rng = np.random.default_rng([seed, 1])
        results.append(episode(env, seed, lambda obs: policy_action(actor, obs, rng)))
    return {"successes": sum(r["success"] for r in results), "episodes": len(results),
            "mean_return": float(np.mean([r["episode_return"] for r in results])), "rows": results}


def checkpoint(path, actor, scene_sha, obs_dim):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(policy=actor.state_dict(), observations=obs_dim, actions=actor.actions,
                    flow_steps=actor.steps, scene_sha256=scene_sha), tmp)
    os.replace(tmp, path)


def load_actor(path, scene_sha, obs_dim, act_dim):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["scene_sha256"], saved["observations"], saved["actions"]) != (scene_sha, obs_dim, act_dim):
        raise ValueError("checkpoint and scene/observation/action contract differ")
    actor = ActionFlow(obs_dim, act_dim, saved["flow_steps"])
    actor.load_state_dict(saved["policy"])
    return actor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", "--assets-root", dest="runtime", type=Path, default=DEFAULT_RUNTIME)
    p.add_argument("--output", type=Path, required=True, help="a new directory")
    p.add_argument("--seed", type=int, default=1210)
    p.add_argument("--demos", type=int, default=20)
    p.add_argument("--il-updates", type=int, default=1800)
    p.add_argument("--rl-episodes", type=int, default=12, help="0 for imitation only")
    p.add_argument("--rl-updates", type=int, default=32, help="gradient updates after each online episode")
    p.add_argument("--eval-episodes", type=int, default=12)
    p.add_argument("--angle-deg", type=float, default=0., help="per-axis orientation half-range; positive enables six-axis control")
    p.add_argument("--lateral-mm", type=float, default=2., help="per-axis lateral half-range for six-axis training")
    p.add_argument("--reward-mode", choices=("dense", "terminal"), default="dense",
                   help="terminal gives 1 only on success, with zero bootstrap at timeout")
    p.add_argument("--terminal-timeout", action="store_true", help="also end dense TD targets at the task deadline")
    p.add_argument("--discount", type=float, default=.98, help="Q-learning discount per control step")
    p.add_argument("--evaluate", type=Path, help="evaluate an existing IL or RL policy")
    args = p.parse_args()
    if min(args.demos, args.il_updates, args.rl_updates, args.eval_episodes) < 1 or min(args.seed, args.rl_episodes) < 0:
        p.error("counts must be positive; seed and rl-episodes may also be zero")
    if not 0 <= args.angle_deg <= 10 or not 0 < args.lateral_mm <= 4 or (args.angle_deg == 0 and args.lateral_mm != 2):
        p.error("unsupported pose range")
    if not 0 <= args.discount <= 1:
        p.error("discount must lie in [0, 1]")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    scene = out / "scene.xml"
    assets = build_scene(args.runtime.resolve(), scene)
    if args.angle_deg:
        geometry = args.runtime / "assets/sim_insertion/r06/asset_manifest.json"
        tip_y = json.loads(geometry.read_text())["leading_tip_y_mm"] / 1000
        add_tip_servos(scene, tip_y)
        assets.update(scene_sha256=digest(scene), tip_local_y_m=tip_y, tip_manifest_sha256=digest(geometry))
    env = run_environment(scene, vars(args))
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    def seeds(split, count):
        return [int(np.random.SeedSequence([args.seed, split, i]).generate_state(1)[0]) for i in range(count)]
    demo_seeds = seeds(0, args.demos)
    rl_seeds = seeds(1, args.rl_episodes)
    eval_seeds = seeds(2, args.eval_episodes)
    all_seeds = demo_seeds + rl_seeds + eval_seeds
    if len(all_seeds) != len(set(all_seeds)):
        raise ValueError("seed collision across episodes")
    sha = assets["scene_sha256"]
    protocol = dict(config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    assets=assets, mujoco=mujoco.__version__, torch=str(torch.__version__),
                    sources={str(f): digest(f) for f in [
                        Path(__file__),
                        ROOT / "src/omi_hil_rl/sim/flow_insertion/scene.py",
                        ROOT / "src/omi_hil_rl/sim/flow_insertion/environment.py",
                        ROOT / "src/omi_hil_rl/sim/flow_insertion/pose.py",
                        ROOT / "src/omi_hil_rl/training/flow_matching.py",
                    ]},
                    demonstration_seeds=demo_seeds, online_seeds=rl_seeds, evaluation_seeds=eval_seeds)
    write_json(out / "protocol.json", protocol)
    if args.evaluate:
        actor = load_actor(args.evaluate, sha, obs_dim, act_dim)
        result = evaluate(env, actor, eval_seeds)
        write_json(out / "evaluation.json", result)
        print("success", result["successes"], "/", len(eval_seeds))
        return

    demo_rows = []
    demonstrations = [episode(env, seed, lambda _: env.expert(), demo_rows) for seed in demo_seeds]
    if not all(r["success"] for r in demonstrations):
        write_json(out / "demonstrations.json", demonstrations)
        raise RuntimeError("expert rollout failed; see demonstrations.json")
    demos = tensors(demo_rows)
    np.savez_compressed(out / "demonstrations.npz", **dict(zip(
        ("obs", "action", "reward", "next_obs", "terminated"), [x.numpy() for x in demos])))
    write_json(out / "demonstrations.json", demonstrations)
    actor = ActionFlow(obs_dim, act_dim)
    optimizer = torch.optim.Adam(actor.parameters(), lr=.001)
    sample_demo = demo_sampler(demos, 128)
    for _ in range(args.il_updates):
        loss = actor.matching_loss(*sample_demo())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    checkpoint(out / "il.pt", actor, sha, obs_dim)
    results = {"demonstration_transitions": len(demo_rows), "il_last_loss": loss.item()}
    results["il"] = evaluate(env, load_actor(out / "il.pt", sha, obs_dim, act_dim), eval_seeds)
    write_json(out / "results.json", results)
    print("IL", results["il"]["successes"], "/", len(eval_seeds), flush=True)
    if not args.rl_episodes:
        return

    learner = FlowActorCritic(actor, obs_dim, discount=args.discount)
    replay = []
    online = []
    for seed in rl_seeds:
        rng = np.random.default_rng([seed, 1])
        def explore(obs):
            action = policy_action(actor, obs, rng)
            return np.clip(action + rng.normal(0., .12, act_dim), -1., 1.).astype(np.float32)
        row = episode(env, seed, explore, replay)
        buffer = tensors(replay)
        for _ in range(args.rl_updates):
            batch = tuple(torch.cat(pair) for pair in zip(sample(buffer, 64), sample(demos, 64)))
            metrics = learner.update(batch, sample_demo())
        online.append(dict(**row, **metrics))
        write_json(out / "online.json", online)
    checkpoint(out / "rl.pt", actor, sha, obs_dim)
    results.update(online_transitions=len(replay), rl_gradient_steps=len(online) * args.rl_updates)
    results["rl"] = evaluate(env, load_actor(out / "rl.pt", sha, obs_dim, act_dim), eval_seeds)
    write_json(out / "results.json", results)
    print("RL", results["rl"]["successes"], "/", len(eval_seeds))


if __name__ == "__main__":
    main()
