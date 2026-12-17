"""ID4 initializer checks using rendered codes, independent of local capture files."""
import cv2
import numpy as np
import pytest

from attention_insertion.annotation.coded_regrasp import CodedRegraspEstimator


def marker(code):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, 'generateImageMarker'):
        return cv2.aruco.generateImageMarker(dictionary, code, 120)
    return cv2.aruco.drawMarker(dictionary, code, 120)


@pytest.mark.parametrize('case', ['correct', 'wrong_id', 'rotated', 'blank', 'single_wrong_bit'])
def test_canonical_code_required_before_body_fit(case):
    est = object.__new__(CodedRegraspEstimator)
    est.pattern = marker(4)
    est.reference = {}
    texture = est.pattern.copy()
    if case == 'wrong_id':
        texture = marker(0)
    elif case == 'rotated':
        texture = np.rot90(texture)
    elif case == 'blank':
        texture.fill(180)
    elif case == 'single_wrong_bit':
        texture[40:60, 40:60] = 255 - texture[40:60, 40:60]
    src = np.float32([[0,0],[119,0],[119,119],[0,119]])
    dst = np.float32([[120,90],[174,96],[173,126],[118,120]])
    im = cv2.warpPerspective(texture,cv2.getPerspectiveTransform(src,dst),(320,220),borderValue=255)
    im = cv2.cvtColor(cv2.GaussianBlur(im,(0,0),.7),cv2.COLOR_GRAY2BGR)
    predicted = dst[[3,0,1,2]]
    if case == 'correct':
        found, stats = est._localize(im,'wrist',predicted)
        assert np.max(np.linalg.norm(found-predicted,axis=1)) < 1.
        assert stats['cell_margin'] >= 10
    else:
        with pytest.raises(ValueError):
            est._localize(im,'wrist',predicted)
