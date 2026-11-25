"""Separate simulated observation/action semantics with the existing tensor layout."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from omi_hil_rl.hil.config import HILConfig


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class ShapeForgeConfig:
    scene_dir: str
    scene_sha256: str
    manifest_sha256: str
    max_steps: int = 100
    transport: str = "mujoco"
    wrist_camera: str = "required"
    task: str = "rigid-held-module-preinsert-v1"

    def __post_init__(self):
        if self.transport != "mujoco" or self.wrist_camera != "required":
            raise ValueError("this environment requires MuJoCo and both cameras")
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("max_steps must be positive")
        if self.task not in ("rigid-held-module-preinsert-v1", "sim-contact-insertion-v1"):
            raise ValueError("unknown simulation task")

    def to_dict(self):
        value=asdict(self)
        if self.task=="rigid-held-module-preinsert-v1":
            value.pop("task")  # Preserve the existing v1 checkpoint contract.
        return value

    @classmethod
    def from_scene(cls, scene_dir, max_steps=100):
        scene = Path(scene_dir).resolve()
        manifest = json.loads((scene / "robot_manifest.json").read_text())
        if manifest.get("task") not in ("rigid-held-module-preinsert-v1", "sim-contact-insertion-v1"):
            raise ValueError("expected ShapeForge dual-camera scene")
        if manifest["scene_sha256"] != sha256(scene / "scene.xml"):
            raise ValueError("scene hash does not match its manifest")
        for path, expected in manifest.get("mesh_dependencies_sha256", {}).items():
            if sha256(path) != expected:
                raise ValueError(f"mesh dependency hash mismatch: {path}")
        return cls(str(scene), sha256(scene / "scene.xml"), sha256(scene / "robot_manifest.json"), max_steps, task=manifest["task"])

    def replay_contract(self):
        contract = HILConfig(wrist_camera="required", episode_seconds=self.max_steps / 10).replay_contract()
        contract.update(
            observation_contract="shapeforge-mujoco-dual-rgb-current9stack-padding-v1",
            action_contract="shapeforge-world-tcp-normalized-delta-dls-servo-v1",
            reward_contract="shapeforge-preinsert-progress20-success1-stepcost001-timeout-bootstrap-v1",
            config=self.to_dict(), eef_reference="padded-not-measured", scene_sha256=self.scene_sha256,
            manifest_sha256=self.manifest_sha256,
            task="rigid-held-module-preinsert-v1", contacts_enabled=False,
            camera_model="uncalibrated pinhole; head fixed to base, wrist fixed to TCP",
            padding={"state": "all zeros; no proprioception or goal truth in policy input",
                     "tactile": "all zeros; absent, not measured zero force",
                     "history": "left zero padding with history_mask=0; reset clears history"},
            clock="episode-local simulation nanoseconds + 1; both cameras from same mjData after step",
            action_semantics="accepted_command")
        if self.task == "sim-contact-insertion-v1":
            contract.update(task=self.task, contacts_enabled=True,
                observation_contract="shapeforge-contact-dual-rgb-current9stack-padding-v1",
                reward_contract="shapeforge-contact-distance10-step001-stable-seating-success-failure-v1",
                success="shoulder depth/contact/alignment with 3 stable samples; no excessive penetration")
        return contract

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")


def make_sim_environment(config):
    if config.task == "sim-contact-insertion-v1":
        from omi_shapeforge.sim.contact_env import ContactInsertionEnv
        return ContactInsertionEnv(config.scene_dir,max_steps=config.max_steps)
    from omi_shapeforge.sim.vision_env import DualCameraPreinsertEnv
    return DualCameraPreinsertEnv(config.scene_dir,max_steps=config.max_steps)


def visual_recipe(pretrained):
    from omi_hil_rl.training.eef_bc_grid import GridProfile
    return dict(encoder="current9stack", base_contract=GridProfile("required").CONTRACT,
        base_contract_use="tensor architecture only; physical provenance is simulation replay contract",
        normalization=dict(tactile_mean=[0.] * 10, tactile_std=[1.] * 10,
                           state_mean=[0.] * 14, state_std=[1.] * 14),
        pretrained_sha256=sha256(pretrained), environment="shapeforge-mujoco")
