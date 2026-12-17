"""Fine-tune an existing local insertion IL checkpoint with on-policy Flow-GRPO."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from run_flow_insertion import ROOT, run_environment, checkpoint, digest, episode, evaluate, load_actor, write_json
from omi_hil_rl.training.flow_grpo import draw_path, group_advantages, grpo_loss


def collect_group(env, actor, seed, members, scale, master_seed):
    trajectories, rows = [], []
    for member in range(members):
        action_seed = int(np.random.SeedSequence([master_seed, seed, member]).generate_state(1)[0])
        generator = torch.Generator().manual_seed(action_seed)
        path = []
        def policy(obs):
            action, transitions = draw_path(actor, torch.from_numpy(obs[None]), scale, generator)
            path.extend(transitions)
            return action[0].numpy()
        row = episode(env, seed, policy)
        trajectories.append(tuple(torch.cat(col) for col in zip(*path)))
        rows.append(dict(**row, action_seed=action_seed))
    if any((r["initial_slide_m"], r.get("initial_xyz_deg")) !=
           (rows[0]["initial_slide_m"], rows[0].get("initial_xyz_deg")) for r in rows):
        raise RuntimeError("GRPO group initialization differs")
    advantages = group_advantages([r["episode_return"] for r in rows])
    paths = []
    for trajectory, advantage, row in zip(trajectories, advantages, rows):
        row["advantage"] = advantage.item()
        paths.append((*trajectory, advantage.expand(len(trajectory[0]))))
    return tuple(torch.cat(col) for col in zip(*paths)), rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="completed IL run containing the scene and il.pt")
    p.add_argument("--output", type=Path, required=True, help="a fresh directory")
    p.add_argument("--seed", type=int, default=38121)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--groups", type=int, default=3, help="initial states per frozen policy collection round")
    p.add_argument("--members", type=int, default=4, help="independent trajectories from each state")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--noise-scale", type=float, default=.35)
    p.add_argument("--reward-mode", choices=("dense", "terminal"), help="default: IL run configuration")
    args = p.parse_args()
    if args.members < 2 or min(args.rounds, args.groups, args.epochs) < 1 or args.seed < 0:
        p.error("invalid group, epoch, round count or seed")
    if not np.isfinite(args.noise_scale) or args.noise_scale <= 0:
        p.error("noise scale must be positive and finite")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    source = args.run
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    scene = source / "scene.xml"
    sha = digest(scene)
    original = json.loads((source / "protocol.json").read_text())
    reward_mode = args.reward_mode or original["config"].get("reward_mode", "dense")
    env = run_environment(scene, {**original["config"], "reward_mode": reward_mode})
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    actor = load_actor(source / "il.pt", sha, obs_dim, act_dim)
    ref = deepcopy(actor).requires_grad_(False)
    optim = torch.optim.Adam(actor.parameters(), lr=1e-5)
    evaluation = original["evaluation_seeds"]
    seeds = [int(np.random.SeedSequence([args.seed, 3, i]).generate_state(1)[0])
             for i in range(args.rounds * args.groups)]
    if len(set(seeds)) != len(seeds) or set(seeds).intersection(
            evaluation + original["demonstration_seeds"] + original["online_seeds"]):
        raise ValueError("training seed overlap")
    write_json(out / "protocol.json", dict(source=str(source.resolve()), scene_sha256=sha,
               il_sha256=digest(source / "il.pt"), sources={str(f): digest(f) for f in
               [Path(__file__), ROOT / "src/omi_hil_rl/training/flow_grpo.py",
                ROOT / "src/omi_hil_rl/sim/flow_insertion/scene.py",
                ROOT / "src/omi_hil_rl/sim/flow_insertion/environment.py"]},
               settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               training_seeds=seeds, evaluation_seeds=evaluation, sampler="SDE train / 5-step IL ODE evaluation",
               reward_mode=reward_mode, learning_rate=1e-5, clip=.15, reference_kl_weight=.03, batch_size=256))
    history = []
    for r in range(args.rounds):
        batches, rows = [], []
        for seed in seeds[r * args.groups:(r + 1) * args.groups]:
            batch, group = collect_group(env, actor, seed, args.members, args.noise_scale, args.seed)
            batches.append(batch)
            rows.append(group)
        data = tuple(torch.cat(col) for col in zip(*batches))
        logs = []
        for _ in range(args.epochs):
            for ids in torch.randperm(len(data[0])).split(256):
                loss, metrics = grpo_loss(actor, ref, tuple(col[ids] for col in data), args.noise_scale, .15, .03)
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
                optim.step()
                logs.append(metrics)
        history.append(dict(round=r + 1, groups=rows, gradient_steps=len(logs),
                            flow_transitions=len(data[0]), **{k: float(np.mean([x[k] for x in logs])) for k in logs[0]}))
        write_json(out / "training.json", history)
        print("completed round", r + 1, flush=True)

    path = out / "grpo.pt"
    checkpoint(path, actor, sha, obs_dim)
    reloaded = load_actor(path, sha, obs_dim, act_dim)
    result = evaluate(env, reloaded, evaluation)
    write_json(out / "evaluation.json", result)
    print("GRPO", result["successes"], "/", result["episodes"])


if __name__ == "__main__":
    main()
