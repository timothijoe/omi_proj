"""Missing EOI must not be accepted just because OpenCV salvages an image."""
import cv2
import numpy as np
import pytest
from attention_insertion.vision.jpeg import is_complete_jpeg


@pytest.mark.parametrize('progressive', [False, True])
def test_complete_camera_jpeg_and_trailing_transport_padding(progressive):
    ok, buf = cv2.imencode('.jpg', np.zeros((24,32,3),np.uint8), [cv2.IMWRITE_JPEG_PROGRESSIVE,int(progressive)])
    assert ok
    payload=buf.tobytes()
    assert is_complete_jpeg(payload)
    assert is_complete_jpeg(payload+b'\x00'*256)
    truncated=payload[:-2]
    # Decoder salvage behavior varies by OpenCV/libjpeg version. The explicit
    # container check must reject a missing EOI in either case.
    assert not is_complete_jpeg(truncated)


def test_thumbnail_end_marker_cannot_approve_truncated_main_image():
    _,buf=cv2.imencode('.jpg',np.zeros((16,16,3),np.uint8))
    payload=buf.tobytes()
    # An APP segment can contain another JPEG's end marker.
    embedded=b'\xff\xe1\x00\x06\xff\xd9xx'
    assert not is_complete_jpeg(payload[:2]+embedded+payload[2:-2])


@pytest.mark.parametrize('payload',[b'',b'not jpeg',b'\xff\xd8',b'\xff\xd8\xff\xe1\xff\xff',b'\xff\xd8\xff\xd9'])
def test_malformed_header_or_scanless_image_rejected(payload):
    assert not is_complete_jpeg(payload)
