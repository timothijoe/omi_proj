"""Measured optical-module geometry in the A frame (configs/module_*.json).

Each segment is an axis-aligned box in A (mm in the file, metres here). Used to draw
the module outline through the camera chain, so a real image shows whether T_E_A
puts the module where it actually is.
"""
import json
from pathlib import Path

import numpy as np

MODULE_SCHEMA = 'attention-module-geometry-v1'
DEFAULT_MODULE = Path(__file__).resolve().parents[1] / 'configs/module_spts_qsfp28.json'


def load_module(path=DEFAULT_MODULE):
    """{segments: {name: (lo, hi)}, features/keypoints: {name: (3,)}, edges: {name: (2, 3)}, raw}; metres."""
    data = json.loads(Path(path).read_text())
    if data.get('schema') != MODULE_SCHEMA:
        raise ValueError('unsupported module-geometry schema')
    segments = {}
    for name, seg in data['segments'].items():
        lo = np.array([seg[k][0] for k in 'xyz'], float) / 1000
        hi = np.array([seg[k][1] for k in 'xyz'], float) / 1000
        if not (np.isfinite(lo).all() and np.isfinite(hi).all() and (hi > lo).all()):
            raise ValueError(f'segment {name}: each axis needs [low, high] with low < high')
        segments[name] = (lo, hi)
    features = {name: np.asarray(v, float) / 1000 for name, v in data.get('features', {}).items()}
    keypoints = {name: np.asarray(v, float) / 1000 for name, v in data.get('keypoints', {}).items()}
    edges = {name: np.asarray(v, float).reshape(2, 3) / 1000 for name, v in data.get('edges', {}).items()}
    return dict(segments=segments, features=features, keypoints=keypoints, edges=edges, raw=data)


def box_corners(lo, hi):
    """(8, 3) corners, ordered so corner index bits are (x, y, z) - the order box_edges expects."""
    return np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]]
                     for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def extent(module):
    """(lo, hi) of the whole module in A, metres."""
    los, his = zip(*module['segments'].values())
    return np.min(los, 0), np.max(his, 0)
