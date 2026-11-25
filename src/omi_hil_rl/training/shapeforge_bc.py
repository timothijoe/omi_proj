"""Warm-start the existing visual actor from simulation-only rule actions."""
from copy import deepcopy
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from omi_hil_rl.hil.behavior_cloning import bc_update
from omi_hil_rl.hil.exchange import atomic_json, atomic_torch
from omi_hil_rl.hil.networks import VERSION
from .scripted_demonstrations import ScriptedDemonstrations
from .shapeforge_config import make_sim_environment


def bc_update_pre_tanh(actor, optimizer, observations, labels):
    """Keep a gradient even when tanh(mean) has saturated at an action bound."""
    mean=actor.head(actor.encoder(observations))[...,:6]
    target=torch.atanh(labels.clamp(-.999,.999))
    loss=(mean-target).square().mean()
    if not torch.isfinite(loss):raise ValueError('nonfinite pre-tanh BC loss')
    optimizer.zero_grad(set_to_none=True);loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in actor.parameters() if p.requires_grad],5.,error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


@torch.inference_mode()
def action_error(agent, dataset, batch_size):
    squared, count = 0., 0
    for start in range(0, len(dataset), batch_size):
        batch = dataset.batch(range(start, min(start + batch_size, len(dataset))))
        prediction = agent.actor.sample(agent.observation(batch.observations), True)[0]
        target = batch.actions.to(agent.device)
        squared += float((prediction - target).square().sum())
        count += target.numel()
    return squared / count


def warm_start(agent, dataset_dir, output, *, steps=200, batch_size=16, seed=7, should_stop=lambda: False):
    if steps < 1:
        raise ValueError("rule BC requires positive updates")
    training = ScriptedDemonstrations(dataset_dir, agent.contract, split="training")
    validation = ScriptedDemonstrations(dataset_dir, agent.contract, split="validation")
    output = Path(output)
    output.mkdir(exist_ok=False)
    optimizer = torch.optim.Adam([p for p in agent.actor.parameters() if p.requires_grad], lr=3e-4)
    before = action_error(agent, validation, batch_size)
    best, best_step, best_state = before, 0, deepcopy(agent.actor.state_dict())
    history = []
    for step in range(1, steps + 1):
        if should_stop():
            raise InterruptedError("rule BC interrupted before training run initialization completed")
        batch = training.sample(batch_size)
        if agent.contract.get('task')=='sim-contact-insertion-v1':
            # Fit the pre-tanh mean so a saturated output still has a useful
            # gradient. The historical bounded-MSE path stays unchanged.
            loss=bc_update_pre_tanh(agent.actor,optimizer,agent.observation(batch.observations),batch.actions.to(agent.device))
        else:
            loss = bc_update(agent.actor, optimizer, agent.observation(batch.observations), batch.actions.to(agent.device))
        if step == 1 or step % 25 == 0 or step == steps:
            score = action_error(agent, validation, batch_size)
            history.append(dict(step=step, train_batch_mse=loss, validation_action_mse=score))
            if score < best:
                best, best_step, best_state = score, step, deepcopy(agent.actor.state_dict())
            atomic_json(output / "history.json", history)
            print(f"rule BC step={step} train_mse={loss:.5f} validation_mse={score:.5f}", flush=True)
    agent.actor.load_state_dict(best_state)
    # BC fits mean actions only. Small fixed initial exploration is an explicit
    # simulation setting, not a claim that BC learned/calibrated uncertainty.
    exploration_std=.01 if agent.contract.get('task')=='sim-contact-insertion-v1' else .1
    with torch.no_grad():
        agent.actor.head[-1].weight[6:].zero_()
        agent.actor.head[-1].bias[6:].fill_(np.log(exploration_std))
    state = dict(version=VERSION, recipe=agent.recipe, contract=agent.contract, updates=0,
                 actor=agent.actor.state_dict(), training_method="scripted_behavior_cloning", bc_steps=steps)
    atomic_torch(output / "actor.pt", state)
    agent.initialize_bc(state, provenance=dict(source="scripted", dataset=str(Path(dataset_dir).resolve()),
        dataset_sha256=training.manifest_sha256, selected_step=best_step, privileged_teacher=True))
    test = ScriptedDemonstrations(dataset_dir, agent.contract, split="test")
    report = dict(training_episodes=training.episode_ids, validation_episodes=validation.episode_ids,
        test_episodes=test.episode_ids, training_samples=len(training), validation_samples=len(validation), test_samples=len(test),
        validation_before=before, validation_after=best, selected_step=best_step, bc_updates_executed=steps,
        test_action_mse=action_error(agent, test, batch_size), source="scripted", teacher_privileged=True,
        policy_inputs="two RGB histories plus padding, no privileged state", exploration_std_initial=exploration_std,
        bc_loss_space="pre_tanh_mean" if agent.contract.get('task')=='sim-contact-insertion-v1' else "bounded_action")
    atomic_json(output / "report.json", report)
    return report


def evaluate_test_resets(agent, dataset_dir, config, output):
    """Independent closed-loop policy test, no teacher interventions or replay."""
    from omi_shapeforge.sim.vision_env import DualCameraPreinsertEnv
    dataset = json.loads((Path(dataset_dir) / "dataset.json").read_text())
    cases = [e for e in dataset["attempts"] if e["split"] == "test"]
    env = make_sim_environment(config)
    rows = []
    try:
        for index, case in enumerate(cases):
            obs, _ = env.reset(seed=case["seed"], options={"joint_offset": case["joint_offset"]})
            frames = [env.render()] if index == 0 else None
            for step in range(config.max_steps):
                obs, _, terminated, truncated, info = env.step(agent.act(obs, True))
                if frames is not None:
                    frames.append(env.render())
                if terminated or truncated:
                    break
            rows.append(dict(seed=case["seed"], steps=step + 1, is_success=info["is_success"], tcp_error_m=info["tcp_error_m"]))
            if frames is not None:
                imageio.mimsave(Path(output) / "test_policy.gif", frames, duration=100, loop=0)
        report = dict(cases=rows, success_rate=sum(r["is_success"] for r in rows) / len(rows),
                      teacher_interventions=0, replay_written=False, deterministic=True)
        atomic_json(Path(output) / "closed_loop_test.json", report)
        return report
    finally:
        env.close()
