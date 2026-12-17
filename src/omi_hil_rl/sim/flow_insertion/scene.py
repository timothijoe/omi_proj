"""Compose the r19/r30 insertion fixture and the local_v11 socket in socket-body metres."""
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

BUNDLE = Path("assets/visual_bundles/r30_r19_I_legacy_interior_candidate_20261127")
SOCKET = Path("runs/socket_local_v11_shoulders_20261207_v1/asset_local_v11_shoulders")
AXES = ("cross_slide", "height_slide", "insertion")
PROJECT_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file()),
    Path.cwd(),
)
DEFAULT_RUNTIME = Path(os.environ.get(
    "OMI_FLOW_RUNTIME", PROJECT_ROOT / "local/sim/flow_insertion/runtime",
)).expanduser()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_scene(runtime, output):
    runtime = Path(runtime).resolve()
    output = Path(output)
    base = runtime / BUNDLE
    source = base / "scene.xml"
    manifest = runtime / SOCKET / "asset_manifest.json"
    if not source.is_file() or not manifest.is_file():
        raise FileNotFoundError(
            "Flow insertion assets are incomplete under " + str(runtime)
        )
    parts = json.loads(manifest.read_text())
    if parts["frame"] != "socket_body" or parts["units"] != "meters":
        raise ValueError("expected socket-body geometry in metres")
    tree = ET.parse(source)
    asset = tree.find("asset")
    world = tree.find("worldbody")
    socket = world.find("body[@name='sim_socket']")
    expected_names = {f"sim_socket_{i:03d}_visual" for i in range(135)}
    if {p["name"] for p in parts["parts"]} != expected_names or len(parts["parts"]) != 135:
        raise ValueError("incomplete local_v11 assembly")
    for node in asset:
        if "file" in node.attrib:
            node.set("file", str((base / node.get("file")).resolve(strict=True)))
    for part in parts["parts"]:
        name = part["name"]
        mesh = manifest.parent / "meshes" / (name + ".obj")
        if digest(mesh) != part["sha256"]:
            raise ValueError(f"unexpected mesh content in {mesh}")
        asset.find(f"mesh[@name='{name}']").set("file", str(mesh.resolve()))
        geom = socket.find(f"geom[@name='{name}']")
        if geom is None:
            # The historical fixture hid 22 internal details. Render the complete latest set.
            geom = ET.SubElement(socket, "geom", name=name, mesh=name, type="mesh", mass="0",
                                 group="1", contype="0", conaffinity="0")
        geom.attrib.pop("material", None)
        geom.set("rgba", " ".join(map(str, part["rgba"])))
    # Each narrow metal side lip has its own convex proxy. Never convexify the whole socket.
    for index in (31, 32):
        prefix = f"sim_socket_{index:03d}"
        socket.find(f"geom[@name='{prefix}_collision_000']").set("mesh", prefix + "_visual")

    module = world.find("body[@name='sim_module']")
    tool = world.find("body[@name='audit_tool']")
    tool.set("pos", " ".join(map(str, np.fromstring(tool.get("pos"), sep=" ") -
                                 np.fromstring(module.get("pos"), sep=" "))))
    world.remove(tool)
    module.append(tool)
    for name, axis in zip(AXES[:2], ("1 0 0", "0 0 1")):
        ET.SubElement(module, "joint", name=name, type="slide", axis=axis,
                      range="-.004 .004", damping=".1")
        ET.SubElement(tree.find("actuator"), "position", name=name, joint=name,
                      kp="2000", kv="10", forcerange="-2 2")
    # This task initializes slide positions by name; the old single-axis preview key is obsolete.
    tree.getroot().remove(tree.find("keyframe"))
    tree.write(output, encoding="utf-8", xml_declaration=True)
    return {"socket": parts["asset_id"], "socket_manifest_sha256": digest(manifest),
            "bundle": str(BUNDLE), "bundle_manifest_sha256": digest(base / "version_manifest.json"),
            "base_scene_sha256": digest(source), "scene_sha256": digest(output),
            "visual_parts": 135, "local_v11_contact_parts": [31, 32],
            "other_contacts": "SIM-r06 convex proxies and seven compliant pads"}
