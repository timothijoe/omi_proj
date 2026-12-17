"""Read-only check of files and software needed to prepare a real-robot run."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def check(name, ready, detail, *, required=True):
    return {
        "name": name,
        "status": "ready" if ready else "missing",
        "required": required,
        "detail": str(detail),
    }


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_json(path, checks, name):
    if not path.is_file():
        checks.append(check(name, False, f"file not found: {path}"))
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        checks.append(check(name, False, f"cannot read JSON: {exc}"))
        return None


def check_profile(checks, profile_path, profile):
    if profile is None:
        return
    base = profile_path.parent
    if not profile.get("a_frame") or not profile.get("grasp_scope"):
        checks.append(check(
            "camera-profile task/grasp metadata", False,
            "profile must identify the module reference geometry and current grasp scope",
        ))
    for name, entry in profile.get("files", {}).items():
        path = base / entry.get("path", "")
        exists = path.is_file()
        matches = exists and sha256(path) == entry.get("sha256")
        checks.append(check(
            f"profile file: {name}", matches,
            f"hash verified: {path}" if matches else f"missing or hash mismatch: {path}",
        ))

    for relative, expected in profile.get("calibration_hashes", {}).items():
        path = ROOT / relative
        exists = path.is_file()
        matches = exists and sha256(path) == expected
        checks.append(check(
            f"calibration: {relative}", matches,
            f"hash verified: {path}" if matches else f"missing or hash mismatch: {path}",
        ))


def check_models(checks, model_dir):
    index_path = model_dir / "latest_actor.json"
    index = load_json(index_path, checks, "model index")
    if index is None:
        return

    pairs = [
        ("base model", model_dir / "stereo_tacformer_base.pt",
         index.get("base_checkpoint_sha256")),
        ("residual model", model_dir / index.get("path", ""), index.get("sha256")),
    ]
    for name, path, expected in pairs:
        matches = path.is_file() and expected and sha256(path) == expected
        checks.append(check(
            name, bool(matches),
            f"hash verified: {path}" if matches else f"missing or hash mismatch: {path}",
        ))
    return index


def check_model_bindings(checks, index, profile_path, timing_path):
    if index is None:
        return
    for name, path, field in [
        ("model camera-profile binding", profile_path, "profile_sha256"),
        ("model timing-profile binding", timing_path, "timing_sha256"),
    ]:
        matches = path.is_file() and sha256(path) == index.get(field)
        checks.append(check(
            name, bool(matches),
            f"model index matches {path}" if matches else
            f"model index does not match {path}",
        ))


def check_python(checks, python, model_dir, *, smoke_model):
    if not python.is_file():
        checks.append(check("project Python", False, f"interpreter not found: {python}"))
        return

    modules = ["numpy", "torch", "cv2", "scipy", "yaml", "PIL"]
    probe = (
        "import importlib.util,json; "
        f"names={modules!r}; "
        "print(json.dumps({name: importlib.util.find_spec(name) is not None "
        "for name in names}))"
    )
    result = subprocess.run(
        [str(python), "-c", probe], capture_output=True, text=True, check=False,
    )
    if result.returncode:
        checks.append(check("project Python packages", False, result.stderr.strip()))
        return

    available = json.loads(result.stdout)
    missing = [name for name, present in available.items() if not present]
    checks.append(check(
        "project Python packages", not missing,
        "available: " + ", ".join(name for name, ok in available.items() if ok)
        if not missing else "missing: " + ", ".join(missing),
    ))
    if smoke_model:
        model_paths = [
            str(model_dir / "stereo_tacformer_base.pt"),
            str(model_dir / "residual_actor.pt"),
        ]
        smoke = f"""
import json
import numpy as np
import torch
from omi_hil_rl.a_insertion.multirate import PERIOD_NS, STATE_DIM
from omi_hil_rl.a_insertion.multirate.model import CachedPolicy

torch.set_num_threads(2)
rgb = np.zeros((3, 3, 128, 128), dtype=np.uint8)
state = np.zeros((10, STATE_DIM), dtype=np.float32)
state_mask = np.ones_like(state, dtype=bool)
touch = np.zeros((3, 2, 5, 16, 24), dtype=np.float32)
touch_mask = np.ones((3, 2, 5), dtype=bool)
for path in {model_paths!r}:
    policy = CachedPolicy.load(path, device="cpu")
    action = policy.step("preflight", PERIOD_NS, [PERIOD_NS] * 3,
                         rgb, state, state_mask, touch, touch_mask)
    assert np.asarray(action).shape == (6,) and np.isfinite(action).all()
print(json.dumps({{"models_smoked": len({model_paths!r})}}))
"""
        result = subprocess.run(
            [str(python), "-c", smoke], capture_output=True, text=True, check=False,
        )
        checks.append(check(
            "CPU strategy smoke", result.returncode == 0,
            "base and residual checkpoints loaded and returned finite six-axis actions"
            if result.returncode == 0 else result.stderr.strip(),
        ))


def check_ros(checks, distro):
    setup = Path(f"/opt/ros/{distro}/setup.bash")
    if not setup.is_file():
        checks.append(check("ROS 2", False, f"ROS setup not found: {setup}"))
        message_setup = Path(os.environ.get(
            "OMI_MARVIN_MSGS_SETUP",
            ROOT / "local/ros2/robot_controller_ws/install/local_setup.bash",
        ))
        checks.append(check(
            "controller message overlay", message_setup.is_file(),
            f"overlay found: {message_setup}" if message_setup.is_file()
            else f"build it with: bash {ROOT / 'scripts/robot_controller.sh'} build",
        ))
        return

    message_setup = Path(os.environ.get(
        "OMI_MARVIN_MSGS_SETUP",
        ROOT / "local/ros2/robot_controller_ws/install/local_setup.bash",
    ))
    if not message_setup.is_file():
        checks.append(check("ROS 2", False, f"controller message overlay not found: {message_setup}"))
        checks.append(check(
            "controller message overlay", False,
            f"build it with: bash {ROOT / 'scripts/robot_controller.sh'} build",
        ))
        return

    command = (
        f"source {shlex.quote(str(setup))} && source {shlex.quote(str(message_setup))} && "
        "command -v ros2 >/dev/null && "
        "python3 -c 'import rclpy, rosbag2_py, sensor_msgs, std_msgs; "
        "from marvin_msgs.msg import Jointfeedback'"
    )
    result = subprocess.run(
        ["bash", "-c", command], capture_output=True, text=True,
        env=os.environ.copy(), check=False,
    )
    checks.append(check(
        "ROS 2 and controller messages", result.returncode == 0,
        f"ROS {distro}, rosbag2 and controller message available"
        if result.returncode == 0 else result.stderr.strip() or "ROS 2 packages unavailable",
    ))

    checks.append(check(
        "controller message overlay", True, f"overlay found: {message_setup}",
    ))


def check_sdk(checks):
    candidates = [
        os.environ.get("OMI_SDK04_DIR"),
        str(ROOT / "local/vendor/sdk00040800"),
    ]
    candidates = [Path(path).expanduser() for path in candidates if path]
    sdk = next((path for path in candidates if path.is_dir()), None)
    libraries_ready = sdk is not None and all(
        (sdk / name).is_file()
        for name in ("PYTHON_SDK/GentoRobot.py", "PYTHON_SDK/libGentoSDKPY.so")
    )
    checks.append(check(
        "robot SDK", libraries_ready,
        f"SDK00040800 files found: {sdk}" if libraries_ready else
        f"SDK00040800 files not found in {sdk}" if sdk else
        "provide SDK00040800 in local/vendor/sdk00040800 or set OMI_SDK04_DIR",
    ))

    legacy_sdk = ROOT / "local/vendor/optical_module_pu/source/OpticalModule_PU/Arm_control"
    legacy_ready = all((legacy_sdk / name).is_file()
                       for name in ("libMarvinSDK.so", "libKine.so"))
    checks.append(check(
        "legacy optical-module SDK", legacy_ready,
        f"legacy SDK retained at {legacy_sdk}"
        if legacy_ready else f"legacy SDK files not found at {legacy_sdk}",
        required=False,
    ))


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/runtime/config.json")
    parser.add_argument("--profile", type=Path, default=ROOT / "configs/runtime/profile.json")
    parser.add_argument("--mount", type=Path, default=ROOT / "configs/runtime/mount.json")
    parser.add_argument("--timing-profile", type=Path,
                        default=ROOT / "configs/runtime/qualified_timing_profile_75ms.json")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--skip-model-smoke", action="store_true",
                        help="check checkpoint hashes without running CPU inference")
    args = parser.parse_args()

    checks = []
    for name, path in [
        ("runtime config", args.config),
        ("camera profile", args.profile),
        ("mount profile", args.mount),
        ("timing profile", args.timing_profile),
    ]:
        checks.append(check(name, path.is_file(),
                            f"file found: {path}" if path.is_file() else f"file not found: {path}"))

    profile = load_json(args.profile, checks, "camera profile JSON")
    check_profile(checks, args.profile, profile)
    model_index = check_models(checks, args.model_dir)
    check_model_bindings(checks, model_index, args.profile, args.timing_profile)
    check_python(checks, ROOT / ".venv/bin/python", args.model_dir,
                 smoke_model=not args.skip_model_smoke)
    check_ros(checks, os.environ.get("OMI_ROS_DISTRO", "jazzy"))
    check_sdk(checks)

    required_failures = [item["name"] for item in checks
                         if item["required"] and item["status"] != "ready"]
    report = {
        "software_ready": not required_failures,
        "scope": "read-only software/file checks; no robot connection or motion command; hardware availability is not checked",
        "required_failures": required_failures,
        "checks": checks,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not required_failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
