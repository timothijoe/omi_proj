"""Collect explicit rule demonstrations and a three-view simulation replay."""
import argparse
from dataclasses import asdict
import importlib
from pathlib import Path
import subprocess

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from omi_hil_rl.hil.exchange import EpisodeSpool, atomic_json
from omi_hil_rl.hil.observation_storage import FrameWriter
from .shapeforge_config import ShapeForgeConfig, sha256, make_sim_environment


def presentation_frame(env, phase, step, error):
    canvas = Image.new("RGB", (1024, 576), "#101821")
    canvas.paste(Image.fromarray(env.render_overview()), (0, 38))
    for name, y in (("head_rgb", 32), ("wrist_rgb", 296)):
        canvas.paste(Image.fromarray(env.render_camera(name)).resize((256, 256), Image.Resampling.NEAREST), (736, y))
    draw = ImageDraw.Draw(canvas)
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 18) if font_path.exists() else ImageFont.load_default(size=18)
    draw.text((16, 10), "MuJoCo | rule demonstration | real robot URDF", fill="white", font=font)
    draw.text((660, 64), "HEAD", fill="#79c8ff", font=font)
    draw.text((652, 328), "WRIST", fill="#79c8ff", font=font)
    draw.text((16, 530), f"Step {step:03d} | {phase.upper()} | TCP error {error * 1000:.2f} mm", fill="white", font=font)
    caption=("CONTACT INSERTION | equivalent spring pads | fixed attachment"
             if env.manifest.get('contacts_enabled') else "Pre-insertion only | rigid attachment | contacts disabled")
    draw.text((16, 553), caption, fill="#aabaca", font=font)
    return np.asarray(canvas)


def save_preview(output, frames):
    imageio.imwrite(output / "preview.png", frames[0])
    imageio.imwrite(output / "final.png", frames[-1])
    imageio.mimsave(output / "rule_demo.gif", frames, duration=100, loop=0)
    process = subprocess.Popen(["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", "1024x576", "-framerate", "10", "-i", "-", "-an", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output / "rule_demo.mp4")], stdin=subprocess.PIPE)
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes())
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("preview video encoding failed")


def collect(args):
    from omi_shapeforge.sim.rule_teacher import PreinsertRuleTeacher, RuleConfig
    from omi_shapeforge.sim.vision_env import DualCameraPreinsertEnv
    if min(args.training, args.validation, args.test) < 1 or not 0 <= args.joint_jitter <= .15:
        raise ValueError("positive episode splits and jitter within [0,.15] required")
    config = ShapeForgeConfig.from_scene(args.scene_dir, args.max_steps)
    if config.task=='sim-contact-insertion-v1':
        from omi_shapeforge.sim.contact_teacher import ContactInsertionTeacher as PreinsertRuleTeacher, ContactRuleConfig as RuleConfig
    contract = config.replay_contract()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "frames").mkdir()
    config.save(args.output / "sim_config.json")
    rule = RuleConfig()
    dataset = dict(version="shapeforge-scripted-demonstrations-v1", contract=contract,
        controller=PreinsertRuleTeacher.version, rule=asdict(rule), privileged_teacher=True,
        policy_inputs="rendered RGB only; state/tactile padded", joint_jitter_rad=args.joint_jitter,
        split_semantics="disjoint episodes and reset seeds; test never used for BC or replay",
        episodes=[], attempts=[])
    atomic_json(args.output / "collection_config.json", dataset)
    env = make_sim_environment(config)
    previews = []
    try:
        for index, split in enumerate(["training"] * args.training + ["validation"] * args.validation + ["test"] * args.test):
            seed = args.seed + index
            offset = np.random.default_rng(seed).uniform(-args.joint_jitter, args.joint_jitter, 7)
            obs, info = env.reset(seed=seed, options={"joint_offset": offset})
            teacher = PreinsertRuleTeacher(rule)
            episode = f"rule_{seed:06d}"
            spool = EpisodeSpool(args.output, episode, contract, origin="scripted_demo", policy_version=-1,
                                 frame_writer=FrameWriter(args.output / "frames" / episode))
            stamp = info["simulation_time_ns"]
            trace = []
            if index == 0:
                previews.append(presentation_frame(env, "align", 0, np.linalg.norm(env._error()[:3])))
            for step in range(args.max_steps):
                action, audit = teacher.act(env)
                nxt, reward, terminated, truncated, info = env.step(action)
                audit.update(requested_action=action.tolist(), joint_targets=info["joint_targets"].tolist(),
                             measured_tcp_delta_m=info["measured_tcp_delta_m"].tolist())
                spool.append(obs, nxt, reward, terminated, truncated, dict(episode=episode, step=step,
                    observation_time_ns=stamp, next_observation_time_ns=info["simulation_time_ns"],
                    action_source="scripted", command_status="accepted_simulation_servo_target", executed_action=action,
                    command_audit=audit, is_success=info["is_success"]))
                trace.append(dict(step=step, reward=reward, is_success=info["is_success"],
                                  tcp_error_m=info["tcp_error_m"], **audit))
                obs, stamp = nxt, info["simulation_time_ns"]
                if index == 0:
                    previews.append(presentation_frame(env, "success" if terminated else audit["phase"], step + 1, info["tcp_error_m"]))
                if terminated or truncated:
                    break
            success = bool(terminated and info["is_success"])
            spool.finish(success, reason="successful rule teacher" if success else "rule failed; excluded from demonstrations")
            atomic_json(spool.directory / "trace.json", trace)
            row = dict(episode=episode, split=split, seed=seed, joint_offset=offset.tolist(),
                       success=success, steps=len(trace), final_tcp_error_m=info["tcp_error_m"])
            dataset["attempts"].append(row)
            if success:
                dataset["episodes"].append(dict(row, ready_sha256=sha256(spool.directory / "ready.json"),
                    sample_sha256=[sha256(spool.directory / f"{i:06d}.npz") for i in range(len(trace))]))
            print(f"rule seed={seed} split={split} success={success} steps={len(trace)} error_mm={info['tcp_error_m']*1000:.3f}", flush=True)
        dataset["successful_episodes"] = len(dataset["episodes"])
        dataset["total_transitions"] = sum(e["steps"] for e in dataset["episodes"])
        dataset["source_sha256"] = {str(path): sha256(path) for path in [Path(__file__),
            Path(importlib.import_module(PreinsertRuleTeacher.__module__).__file__),
            Path(importlib.import_module(type(env).__module__).__file__)]}
        atomic_json(args.output / "dataset.json", dataset)
        save_preview(args.output, previews)
        return dataset
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--training", type=int, default=8)
    p.add_argument("--validation", type=int, default=4)
    p.add_argument("--test", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=180)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--joint-jitter", type=float, default=.015)
    collect(p.parse_args())


if __name__ == "__main__":
    main()
