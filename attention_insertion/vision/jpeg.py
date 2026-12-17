"""Minimal JPEG container completeness check before permissive image decoders.

This checks the outer header and an EOI after the main scan starts. It is not
a full entropy-stream validator; the decoder still checks image content/shape.
"""


def is_complete_jpeg(payload):
    data = bytes(payload)
    if not data.startswith(b'\xff\xd8'):
        return False
    offset = 2
    while offset < len(data):
        if data[offset] != 0xff:
            return False
        while offset < len(data) and data[offset] == 0xff:
            offset += 1
        if offset == len(data):
            return False
        marker = data[offset]
        offset += 1
        if marker in (0x00, 0xd8, 0xd9):
            return False
        if marker == 0x01 or 0xd0 <= marker <= 0xd7:
            continue
        if offset + 2 > len(data):
            return False
        length = int.from_bytes(data[offset:offset + 2], 'big')
        end = offset + length
        if length < 2 or end > len(data):
            return False
        if marker == 0xda:
            # Skip APP/EXIF segment contents above: an embedded thumbnail's EOI
            # must not make a truncated main image look complete.
            return data.find(b'\xff\xd9', end) >= 0
        offset = end
    return False
