"""How different a building's medium and far builds look from its full build: the pop a tile refinement shows.

    python spikes/lod_pop_baseline.py samples/gallery out-dir [--count 10]

For a few buildings of different kinds from ``gallery.json`` the script photographs the full, medium and far build of each from the same
offset (front, 36 m back, 3 m up, shadows off) through ``oglc-view --capture``, and prints the mean absolute difference in 0 to 255 per
colour channel of the medium and the far picture from the full one, over the middle of the picture where the building stands. A stand-in
that matches its building scores 0; the figure for the current builds is the baseline a stand-in has to beat (``plans/2026-11-07-baked-stand-ins.md``).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from OpenGLContext import atomicfiles
from PIL import Image

SLOT = 20.0
SIZE = (800, 500)


def capture(tileset: Path, centre_x: float, z: float, out: Path) -> None:
    eye = '%g,3,%g' % (centre_x, z + 36.0)
    target = '%g,5,%g' % (centre_x, z)
    subprocess.run(['oglc-view', str(tileset), '--eye', eye, '--look-at', target, '--no-shadows', '--capture', str(out),
                    '--capture-delay', '20', '--size', '%dx%d' % SIZE], check=True, capture_output=True, timeout=300)


def difference(a: Path, b: Path) -> float:
    one = np.asarray(Image.open(a).convert('RGB'), dtype='f8')
    two = np.asarray(Image.open(b).convert('RGB'), dtype='f8')
    h, w = one.shape[:2]
    box = (slice(int(h * 0.15), int(h * 0.75)), slice(int(w * 0.3), int(w * 0.7)))
    return float(np.abs(one[box] - two[box]).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('gallery', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--count', type=int, default=10)
    args = parser.parse_args()
    entries = json.loads((args.gallery / 'gallery.json').read_text())
    chosen, seen = [], set()
    for entry in entries:                                           # the first of each kind and trade, rarest first
        key = (entry['kind'], entry['trade'])
        if key not in seen:
            seen.add(key)
            chosen.append(entry)
    chosen = chosen[:args.count]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in chosen:
        x0 = entry['at'][0] - 1.5 * SLOT
        z = entry['at'][2]
        pictures = []
        for step in range(3):
            path = args.out / ('%s_%d.png' % (entry['camera'], step))
            capture(args.gallery / 'tileset.json', x0 + step * SLOT + SLOT / 2.0, z, path)
            pictures.append(path)
        rows.append({'camera': entry['camera'], 'medium': difference(pictures[0], pictures[1]), 'far': difference(pictures[0], pictures[2])})
        print('%-22s medium %5.1f   far %5.1f' % (rows[-1]['camera'], rows[-1]['medium'], rows[-1]['far']), flush=True)
    medium = float(np.mean([r['medium'] for r in rows]))
    far = float(np.mean([r['far'] for r in rows]))
    print('mean: medium %.1f   far %.1f' % (medium, far))
    atomicfiles.write_text(str(args.out / 'baseline.json'), json.dumps({'rows': rows, 'medium': medium, 'far': far}, indent=1))


if __name__ == '__main__':
    main()
