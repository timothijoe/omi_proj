"""Read-only SDK04 joint snapshot: link, read RT feedback, unlink.

Never switches modes, never sends a command and never writes tool settings. Use
it while the robot is held still (annotation); for streaming use the receiver's
/tj/info/sdk_feedback instead.
"""
import hashlib
import importlib.util
import ipaddress
import json
import time
from pathlib import Path

from .feedback_joints import torque_stats

ROBOT_IP = '192.168.14.190'
SDK_DIR = Path(__file__).resolve().parents[2] / 'local/vendor/sdk00040800'
ARM_INDEX = dict(left=0, right=1)


def load_vendor_sdk(root=SDK_DIR):
    root = Path(root)
    manifest = root / 'manifest.json'
    if manifest.exists():
        hashes = json.loads(manifest.read_text())['files']
        for name in ('PYTHON_SDK/GentoRobot.py', 'PYTHON_SDK/libGentoSDKPY.so'):
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != hashes[name]:
                raise RuntimeError('SDK04 file changed: ' + name)
    spec = importlib.util.spec_from_file_location('_attention_sdk04', root / 'PYTHON_SDK/GentoRobot.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReadonlyLink:
    """One SDK04 link for several snapshots.

    The controller accepts a single link (a running receiver blocks this), and
    the SDK cannot re-link in the same process after unlinking, so hold one
    link for the whole capture.
    """

    def __init__(self, arm='left', robot_ip=ROBOT_IP, sdk_dir=SDK_DIR):
        self.sdk = load_vendor_sdk(sdk_dir)
        self.native = self.sdk.GentoRobot(precision=9)
        self.arm, self.index = arm, ARM_INDEX[arm]
        if self.native.link(*ipaddress.IPv4Address(robot_ip).packed,
                            log_level=self.sdk.FXLogMask.FX_LOG_ERROR_FLAG) < 0:
            self.native.cleanup()
            raise RuntimeError('SDK04 link failed (is the receiver or another program linked?)')
        self.versions = [self.native.get_sdk_version(), self.native.get_controller_version()]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.native is not None:
            try:
                self.native.unlink()
            finally:
                self.native.cleanup()
                self.native = None

    def snapshot(self, samples=5):
        """Average of a few advancing RT frames; refuses a controller error."""
        frames, joints, torques, last = [], [], [], None
        deadline = time.monotonic() + 2. + .02 * samples
        while len(frames) < samples and time.monotonic() < deadline:
            data = self.native.get_rt_dict()
            if 'error' in data:
                raise RuntimeError(str(data['error']))
            frame = int(data['frame_serial'])
            if frame != last and frame > 0:
                arm_data = data['arms'][self.index]
                if arm_data['state']['err']:
                    raise RuntimeError(f'controller error {arm_data["state"]["err"]} on {self.arm} arm')
                frames.append(frame)
                joints.append([float(v) for v in arm_data['fb']['fb_pos']])
                torques.append(dict(ext_torque=[float(v) for v in arm_data['fb']['fb_ext_torque']],
                                    qd=[float(v) for v in arm_data['fb']['fb_vel']]))
                last = frame
            time.sleep(.005)
        if len(frames) < samples:
            raise RuntimeError('SDK04 feedback did not advance')
        spread = max(max(col) - min(col) for col in zip(*joints))
        return dict(q_deg=[sum(col) / len(col) for col in zip(*joints)], rt_frames=frames, spread_deg=spread,
                    versions=self.versions, arm=self.arm, controller_tool=self.controller_tool(),
                    source='sdk04_readonly', **torque_stats(torques))

    def controller_tool(self):
        data = self.native.get_sg_dict()
        if 'error' in data:
            return None
        tool = data['arms'][self.index]['set']
        return dict(tool_kine=[float(v) for v in tool['tool_kine']], tool_dyna=[float(v) for v in tool['tool_dyna']])


def joint_snapshot(arm='left', robot_ip=ROBOT_IP, samples=5, sdk_dir=SDK_DIR):
    with ReadonlyLink(arm, robot_ip, sdk_dir) as link:
        return link.snapshot(samples)
