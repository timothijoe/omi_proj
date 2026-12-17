import numpy as np
import pytest

from attention_insertion.geometry.module import box_corners, extent, load_module
from attention_insertion.geometry.roi import box_edges


def test_measured_module_dimensions():
    m = load_module()
    seg = {k: (lo * 1000, hi * 1000) for k, (lo, hi) in m['segments'].items()}
    lo, hi = (v * 1000 for v in extent(m))
    assert hi[2] - lo[2] == pytest.approx(75.9)            # front edge to rear face
    assert hi[0] - lo[0] == pytest.approx(18.2)
    heights = {k: h[1] - l[1] for k, (l, h) in seg.items()}
    assert heights == pytest.approx(dict(insertion=6.1, rail_left=7.8, rail_right=7.8, front=8.2, grip=11.3))
    # top recess (2026-11-06): 4 mm long, 16 mm wide (1.1 mm rails each side), 1.7 mm deep
    assert seg['insertion'][1][0] - seg['insertion'][0][0] == pytest.approx(16.0)
    assert seg['insertion'][1][2] - seg['insertion'][0][2] == pytest.approx(4.0)
    assert seg['rail_left'][1][1] == seg['front'][1][1]
    # label face is one plane under the front and grip segments; 0.4 mm slope under the tip
    assert seg['front'][0][1] == seg['grip'][0][1] == pytest.approx(-3.45)
    assert seg['insertion'][0][1] - seg['front'][0][1] == pytest.approx(0.4)
    assert seg['front'][1][1] - seg['insertion'][1][1] == pytest.approx(1.7)
    # A is centred in the insertion envelope on the frontmost plane
    l, h = seg['insertion']
    assert (l + h)[:2] == pytest.approx([0, 0]) and h[2] == 0
    assert seg['grip'][1][2] - seg['grip'][0][2] == pytest.approx(23.0)


def test_segments_touch_without_gaps():
    s = load_module()['segments']
    assert s['insertion'][0][2] == pytest.approx(s['front'][1][2])
    assert s['front'][0][2] == pytest.approx(s['grip'][1][2])


def test_box_corners_feed_box_edges():
    corners = box_corners(np.zeros(3), np.array([1., 2., 3.]))
    edges = box_edges(corners, samples=2)
    assert len(edges) == 12
    lengths = sorted(round(float(np.linalg.norm(e[-1] - e[0])), 6) for e in edges)
    assert lengths == [1.] * 4 + [2.] * 4 + [3.] * 4
