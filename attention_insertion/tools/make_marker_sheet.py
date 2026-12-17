"""A4 PDF of small ArUco markers (vector, exact size) for the module's grip-segment top face.

Marker size = the outer black square (6 x 6 cells for DICT_4X4: 1-cell black border + 4 x 4 bits).
Each marker has a white quiet zone and a thin grey cut line. A 100 mm ruler and a 50 mm square
check that the print came out at 100 % (disable "fit to page").

  python -m attention_insertion.tools.make_marker_sheet local/insertion_v2/markers/aruco_4x4_A4.pdf
"""
import argparse
import sys
from pathlib import Path

MM = 72 / 25.4                       # PDF points per mm
A4 = (210., 297.)
SIZES_MM = (8., 10., 12.)
IDS = range(6)
QUIET_MM = 2.                        # white margin (>= 1 cell) inside the cut line


def marker_cells(marker_id, dictionary='DICT_4X4_50'):
    """6 x 6 list of 0/1 (1 = black), row 0 at the top."""
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    img = cv2.aruco.generateImageMarker(d, marker_id, 6)
    return [[int(v < 128) for v in row] for row in img]


class Page:
    def __init__(self):
        self.ops = []

    def rect(self, x_mm, y_mm, w_mm, h_mm, fill=True, gray=0., width_mm=.1):
        """x, y = top-left corner measured from the page's top-left, mm."""
        x, y = x_mm * MM, (A4[1] - y_mm - h_mm) * MM
        if fill:
            self.ops.append(f'{gray:.3f} g {x:.3f} {y:.3f} {w_mm * MM:.3f} {h_mm * MM:.3f} re f')
        else:
            self.ops.append(f'{gray:.3f} G {width_mm * MM:.3f} w {x:.3f} {y:.3f} {w_mm * MM:.3f} {h_mm * MM:.3f} re S')

    def line(self, x0, y0, x1, y1, width_mm=.2, gray=0.):
        self.ops.append(f'{gray:.3f} G {width_mm * MM:.3f} w {x0 * MM:.3f} {(A4[1] - y0) * MM:.3f} m '
                        f'{x1 * MM:.3f} {(A4[1] - y1) * MM:.3f} l S')

    def text(self, x_mm, y_mm, s, size=8):
        s = s.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
        self.ops.append(f'0 g BT /F1 {size} Tf {x_mm * MM:.3f} {(A4[1] - y_mm) * MM:.3f} Td ({s}) Tj ET')

    def pdf(self):
        content = '\n'.join(self.ops).encode('latin-1')
        objs = [b'<< /Type /Catalog /Pages 2 0 R >>',
                b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
                (f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {A4[0] * MM:.3f} {A4[1] * MM:.3f}] '
                 f'/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>').encode(),
                b'<< /Length ' + str(len(content)).encode() + b' >>\nstream\n' + content + b'\nendstream',
                b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>']
        out, offsets = bytearray(b'%PDF-1.4\n'), []
        for i, body in enumerate(objs, 1):
            offsets.append(len(out))
            out += f'{i} 0 obj\n'.encode() + body + b'\nendobj\n'
        xref = len(out)
        out += f'xref\n0 {len(objs) + 1}\n0000000000 65535 f \n'.encode()
        out += b''.join(f'{o:010d} 00000 n \n'.encode() for o in offsets)
        out += f'trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode()
        return bytes(out)


def draw_marker(page, x, y, size, marker_id):
    cell = size / 6
    page.rect(x - QUIET_MM, y - QUIET_MM, size + 2 * QUIET_MM, size + 2 * QUIET_MM, fill=False, gray=.6, width_mm=.1)
    for r, row in enumerate(marker_cells(marker_id)):
        for c, black in enumerate(row):
            if black:   # slight overlap so adjacent cells print without hairline gaps
                page.rect(x + c * cell, y + r * cell, cell + .01, cell + .01)


def build():
    p = Page()
    p.text(15, 15, 'ArUco DICT_4X4_50 markers - module grip-segment top face (insertion v2)', 11)
    p.text(15, 21, 'Print at 100% / actual size (turn OFF "fit to page"). Marker size = outer black square.', 8)
    p.text(15, 25.5, 'Check: the ruler must be 100 mm and the square 50 x 50 mm. Cut on the grey line (2 mm white margin).', 8)
    y = 36
    for size in SIZES_MM:
        p.text(15, y, f'{size:g} mm markers (cell {size / 6:.2f} mm), IDs {IDS[0]}-{IDS[-1]}', 9)
        y += 5
        x = 18
        for i in IDS:
            draw_marker(p, x, y, size, i)
            p.text(x, y + size + QUIET_MM + 3.5, f'id {i}  {size:g} mm', 6)
            x += size + 2 * QUIET_MM + 14
        y += size + 2 * QUIET_MM + 12
    # scale check: 100 mm ruler with 1 mm / 5 mm / 10 mm ticks, and a 50 mm square
    y0 = y + 8
    p.text(15, y0 - 4, 'Scale check', 9)
    p.line(20, y0 + 6, 120, y0 + 6, width_mm=.2)
    for k in range(101):
        h = 4 if k % 10 == 0 else (2.5 if k % 5 == 0 else 1.5)
        p.line(20 + k, y0 + 6, 20 + k, y0 + 6 - h, width_mm=.12)
        if k % 10 == 0:
            p.text(20 + k - 1.2, y0 + 10, str(k), 6)
    p.text(125, y0 + 7, '100 mm', 8)
    p.rect(20, y0 + 16, 50, 50, fill=False, width_mm=.2)
    p.text(25, y0 + 42, '50 x 50 mm', 9)
    p.text(80, y0 + 30, 'Tips: matte paper; glue flat, marker edges parallel to the module edges;', 7)
    p.text(80, y0 + 34, 'centre it on the grip-segment top face (18.2 mm wide, silver part behind the step);', 7)
    p.text(80, y0 + 38, 'note which id and size you used, and measure the printed black square.', 7)
    return p.pdf()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('output')
    args = ap.parse_args(argv)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(build())
    print('wrote', out)


if __name__ == '__main__':
    sys.exit(main())
