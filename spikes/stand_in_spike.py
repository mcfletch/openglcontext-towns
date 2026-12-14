"""A building stand-in made from pictures of the full build, against the current medium build: does it pop less?

    python spikes/stand_in_spike.py OUT_DIR [--pick civic|inn|merchant|house ...] [--seed 12]

For each picked building of the fantasy city the script

1. photographs the full build from its four sides and from above (``oglc-view --capture``, ambient light only, no shadows, a key colour
   behind it, from 200 m through a narrow lens so the view is nearly orthographic) and crops each picture to the building;
2. builds the stand-in: the low-polygon shell of the medium build (``build_massing``), each triangle textured from the picture of the
   direction its normal faces, by planar projection (the roof from the picture from above, a gable end from the side picture);
3. stands the full build, the stand-in and the current medium build (as the tiles draw it, flattened) in a row, turned to 0, 40 and 75
   degrees, and photographs the row from 40, 80, 160 and 320 m under the same light;
4. prints the mean absolute difference per colour channel, 0 to 255, of the stand-in and of the medium build from the full build over
   the building's silhouette, and writes a contact sheet to ``OUT_DIR/sheet-<pick>.png``.

The comparison is under ambient light, so it measures what the geometry and the baked picture lose, not the sun. See
``plans/2026-11-07-baked-stand-ins.md``.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from OpenGLContext import atomicfiles
from PIL import Image

from openglcontext_towns.bake import FAR_KEEP
from openglcontext_towns.bin.town import sample_plan, thieves_quarter
from openglcontext_towns.engine import MaterialCache, scene_nodes, write_scene
from openglcontext_towns.files import write_text
from openglcontext_towns.flatten import flatten_far
from openglcontext_towns.gallery import select_buildings
from openglcontext_towns.kit import kit_library
from openglcontext_towns.materials import Material
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.textures import texture_directory
from openglcontext_towns.tiles import CELLS, TownGeometry
from openglcontext_towns.town import Town
from openglcontext_towns.views import View

KEY = (1.0, 0.0, 1.0)
LIGHT = ['--no-shadows', '--lights', 'off', '--ibl-intensity', '3', '--background', '1,0,1']
DISTANCES = (40.0, 80.0, 160.0, 320.0)
TURNS = (0.0, 40.0, 75.0)
SPREAD = 26.0
PICTURE = 640


def capture(glb: Path, camera: str, out: Path, size: tuple[int, int]) -> None:
    subprocess.run(['oglc-view', str(glb), '--camera', camera, '--capture', str(out), '--capture-delay', '6', '--size', '%dx%d' % size, *LIGHT],
                   check=True, capture_output=True, timeout=300)


def silhouette(image: np.ndarray) -> np.ndarray:
    """Where the picture is not the key colour."""
    return np.abs(image - np.array([255.0, 0.0, 255.0])).sum(axis=2) > 90.0


def crop(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = silhouette(image)
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if not len(rows) or not len(cols):
        return image[:1, :1], mask[:1, :1]
    window = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    return image[window], mask[window]


def unlit(path: Path) -> None:
    """Make every material of the glb at ``path`` unlit (``KHR_materials_unlit``): a picture of it shows the surface's own colour, which the
    engine then lights once when the picture is drawn, rather than a picture already lit."""
    import struct
    data = path.read_bytes()
    length = struct.unpack('<I', data[12:16])[0]
    document = json.loads(data[20:20 + length])
    for material in document.get('materials', []):
        material.setdefault('extensions', {})['KHR_materials_unlit'] = {}
    document['extensionsUsed'] = sorted({*document.get('extensionsUsed', []), 'KHR_materials_unlit'})
    text = json.dumps(document, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    rest = data[20 + length:]
    body = struct.pack('<I4s', len(text), b'JSON') + text + rest
    atomicfiles.write_bytes(str(path), struct.pack('<4sII', b'glTF', 2, 12 + len(body)) + body)


def bounds(arrays: dict[str, dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    points = np.concatenate([part['positions'] for part in arrays.values()])
    return points.min(axis=0).astype('f8'), points.max(axis=0).astype('f8')


def bake(geometry: TownGeometry, library, spec, work: Path) -> tuple[dict[str, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """The five pictures of ``spec``'s full build, cropped to the building, and the bounds they are of."""
    component = geometry.house_component(spec, 0, 0.12)
    low, high = bounds(component.arrays)
    mesh = MeshBuilder(geometry._materials, cell=CELLS[0])
    mesh.place(component, np.eye(4))
    centre = (low + high) / 2.0
    size = high - low
    d = 200.0
    views = []
    for name, eye, extent in (('front', centre + np.array([0, 0, d]) + np.array([0, 0, size[2] / 2]), max(size[0], size[1])),
                              ('back', centre - np.array([0, 0, d]) - np.array([0, 0, size[2] / 2]), max(size[0], size[1])),
                              ('left', centre - np.array([d, 0, 0]) - np.array([size[0] / 2, 0, 0]), max(size[2], size[1])),
                              ('right', centre + np.array([d, 0, 0]) + np.array([size[0] / 2, 0, 0]), max(size[2], size[1])),
                              ('top', centre + np.array([0, d, 0.01]) + np.array([0, size[1] / 2, 0]), max(size[0], size[2]))):
        fov = math.degrees(2.0 * math.atan(extent * 0.62 / d))
        views.append(View(name, tuple(float(v) for v in eye), tuple(float(v) for v in centre), fov))
    path = work / 'bake.glb'
    write_scene(mesh.mesh(), library, path, views=views)
    unlit(path)
    pictures = {}
    for view in views:
        out = work / ('bake_%s.png' % view.name)
        capture(path, view.name, out, (PICTURE, PICTURE))
        pictures[view.name] = crop(np.asarray(Image.open(out).convert('RGB'), dtype='f8'))[0]
    return pictures, (low, high)


def uv_for(point: np.ndarray, normal: np.ndarray, low: np.ndarray, high: np.ndarray, rects: dict[str, tuple[float, float, float, float]]) -> tuple[float, float]:
    """The atlas coordinates of ``point``: planar projection along the direction ``normal`` faces most."""
    size = np.maximum(high - low, 1e-6)
    ax, ay, az = abs(normal[0]), abs(normal[1]), abs(normal[2])
    if ay >= ax and ay >= az and normal[1] > 0:
        name, u, v = 'top', (point[0] - low[0]) / size[0], (point[2] - low[2]) / size[2]
    elif az >= ax:
        name = 'front' if normal[2] >= 0 else 'back'
        u = (point[0] - low[0]) / size[0] if name == 'front' else (high[0] - point[0]) / size[0]
        v = (high[1] - point[1]) / size[1]
    else:
        name = 'right' if normal[0] >= 0 else 'left'
        u = (high[2] - point[2]) / size[2] if name == 'right' else (point[2] - low[2]) / size[2]
        v = (high[1] - point[1]) / size[1]
    x0, y0, x1, y1 = rects[name]
    return x0 + min(max(u, 0.0), 1.0) * (x1 - x0), y0 + min(max(v, 0.0), 1.0) * (y1 - y0)


def atlas_of(pictures: dict[str, np.ndarray]) -> tuple[Image.Image, dict[str, tuple[float, float, float, float]]]:
    """The five pictures in one image, each in a rectangle of the unit square: ``(u0, v0, u1, v1)`` with ``v`` down the image."""
    cell = 512
    names = ['front', 'back', 'left', 'right', 'top']
    sheet = Image.new('RGB', (cell * 3, cell * 2), (128, 128, 128))
    rects = {}
    for k, name in enumerate(names):
        picture = Image.fromarray(pictures[name].astype('u1')).resize((cell - 4, cell - 4), Image.Resampling.BICUBIC)
        col, row = k % 3, k // 3
        sheet.paste(picture, (col * cell + 2, row * cell + 2))
        rects[name] = ((col * cell + 2) / (cell * 3), (row * cell + 2) / (cell * 2), ((col + 1) * cell - 2) / (cell * 3), ((row + 1) * cell - 2) / (cell * 2))
    return sheet, rects


def shell(geometry: TownGeometry, spec, low: np.ndarray, high: np.ndarray, rects) -> dict[str, np.ndarray]:
    """The medium build's triangles as one set of positions, normals and atlas coordinates."""
    component = geometry.house_component(spec, 1, 0.12)
    positions, normals, uvs, indices = [], [], [], []
    base = 0
    for part in component.arrays.values():
        p, i = part['positions'].astype('f8'), part['indices'].astype('i8').reshape(-1, 3)
        for tri in i:
            face = np.cross(p[tri[1]] - p[tri[0]], p[tri[2]] - p[tri[0]])
            length = float(np.linalg.norm(face))
            if length < 1e-9:
                continue
            face /= length
            for corner in tri:
                positions.append(p[corner])
                normals.append(face)
                uvs.append(uv_for(p[corner], face, low, high, rects))
            indices.extend([base, base + 1, base + 2])
            base += 3
    return {'positions': np.array(positions, 'f4'), 'normals': np.array(normals, 'f4'), 'uvs': np.array(uvs, 'f4'), 'indices': np.array(indices, 'u4')}


def row(geometry: TownGeometry, library, spec, standin: dict[str, np.ndarray], turn: float, work: Path) -> Path:
    """A scene of the full build, the stand-in and the medium build at the origin's left, centre and right, turned ``turn`` degrees."""
    from opengl_extrusions import Primitive
    angle = math.radians(turn)
    spin = np.array([[math.cos(angle), 0.0, math.sin(angle)], [0.0, 1.0, 0.0], [-math.sin(angle), 0.0, math.cos(angle)]])
    full = geometry.house_component(spec, 0, 0.12)
    medium = geometry.house_component(spec, 1, 0.12)
    low, high = bounds(full.arrays)
    middle = (low + high) / 2.0
    meshes = [MeshBuilder(geometry._materials, cell=CELLS[0]) for _ in range(3)]
    for k, component in ((0, full), (2, medium)):
        matrix = np.eye(4)
        matrix[:3, :3] = spin
        matrix[:3, 3] = np.array([(k - 1) * SPREAD, 0.0, 0.0]) - spin @ np.array([middle[0], 0.0, middle[2]])
        meshes[k].place(component, matrix)
    matrix = np.eye(4)
    matrix[:3, :3] = spin
    matrix[:3, 3] = -spin @ np.array([middle[0], 0.0, middle[2]])
    primitive = Primitive({'POSITION': standin['positions'], 'NORMAL': standin['normals'], 'TEXCOORD_0': standin['uvs'],
                           'TANGENT': np.tile(np.array([1, 0, 0, 1], 'f4'), (len(standin['positions']), 1)),
                           'COLOR_0': np.ones((len(standin['positions']), 4), 'f4')}, standin['indices'], material=0, extras={'material': 'standin'})
    meshes[1].add_primitive('standin', primitive, matrix)
    medium_mesh = flatten_far(meshes[2].mesh(), library, FAR_KEEP[1])
    cache = MaterialCache(library)
    height = float((high - low)[1])
    views = []
    for d in DISTANCES:
        half = SPREAD + 14.0
        vfov = math.degrees(2.0 * math.atan((half / d) / 4.0))
        views.append(View('d%d' % d, (0.0, height / 2.0, d), (0.0, height / 2.0, 0.0), vfov))
    path = work / ('row_%d.glb' % int(turn))
    write_scene(meshes[0].mesh(), library, path, views=views, extra=[*scene_nodes(meshes[1].mesh(), cache), *scene_nodes(medium_mesh, cache)])
    return path


def to_linear(stored: np.ndarray) -> np.ndarray:
    return np.where(stored <= 0.04045, stored / 12.92, ((stored + 0.055) / 1.055) ** 2.4)


def to_stored(linear: np.ndarray) -> np.ndarray:
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * np.power(np.maximum(linear, 0.0), 1 / 2.4) - 0.055)


def mean_light(image: np.ndarray) -> np.ndarray:
    """The mean colour of the building in ``image`` in linear light."""
    return to_linear(image[silhouette(image)] / 255.0).mean(axis=0)


def calibrated(atlas: Image.Image, ratio: np.ndarray) -> Image.Image:
    """``atlas`` with its light scaled by ``ratio`` per channel: a picture lit by the viewer's ambient light is lit again when it is drawn."""
    linear = to_linear(np.asarray(atlas, dtype='f8') / 255.0) * ratio
    return Image.fromarray((np.clip(to_stored(np.clip(linear, 0.0, 1.0)), 0.0, 1.0) * 255.0).astype('u1'))


def difference(reference: np.ndarray, other: np.ndarray) -> float:
    a, mask_a = crop(reference)
    b, mask_b = crop(other)
    if a.shape[0] < 2 or a.shape[1] < 2 or b.shape[0] < 2 or b.shape[1] < 2:
        return 0.0
    b = np.asarray(Image.fromarray(b.astype('u1')).resize((a.shape[1], a.shape[0]), Image.Resampling.BICUBIC), dtype='f8')
    mask_b = np.asarray(Image.fromarray((mask_b * 255).astype('u1')).resize((a.shape[1], a.shape[0]))) > 127
    union = mask_a | mask_b
    return float(np.abs(a - b)[union].mean()) if union.any() else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path)
    parser.add_argument('--pick', nargs='+', default=['house'], help='kinds or trades to try: civic, inn, merchant, house, tavern ...')
    parser.add_argument('--seed', type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = sample_plan(args.seed, 420.0, 1300, 'fantasy', 4, 2.0).with_zone(thieves_quarter(420.0))
    town = Town(plan, RollingTerrain(args.seed + 100, relief=3.0))
    library = kit_library(texture_directory())
    atlas_file = Path(library.textures) / 'spike_standin_diff.png'
    geometry = TownGeometry(town, library, component_directory=None)
    results = {}
    chosen = select_buildings(town.buildings, len(town.buildings))
    for wanted in args.pick:
        spec = next(b for b in chosen if wanted in (b.kind, b.house.trade) and b.house.width > 5.0)
        work = args.out / wanted
        work.mkdir(exist_ok=True)
        pictures, (low, high) = bake(geometry, library, spec, work)
        atlas, rects = atlas_of(pictures)
        # the atlas is a texture of the library, kept beside the others under a name of its own while the spike runs
        atlas.save(atlas_file)
        library.add(Material('standin', texture='spike_standin', scale=1.0, metallic=0.0, roughness=0.9))
        geometry._materials['standin'] = library['standin']
        standin = shell(geometry, spec, low, high, rects)
        trial = row(geometry, library, spec, standin, 0.0, work)
        capture(trial, 'd80', work / 'trial.png', (1600, 400))
        image = np.asarray(Image.open(work / 'trial.png').convert('RGB'), dtype='f8')
        third = image.shape[1] // 3
        ratio = np.clip(mean_light(image[:, :third]) / np.maximum(mean_light(image[:, third:2 * third]), 1e-4), 0.05, 2.0)
        print('%-9s the stand-in drew %s times too light' % (wanted, np.round(1.0 / ratio, 2)), flush=True)
        calibrated(atlas, ratio).save(atlas_file)
        rows = []
        for turn in TURNS:
            glb = row(geometry, library, spec, standin, turn, work)
            for d in DISTANCES:
                out = work / ('row_%d_d%d.png' % (int(turn), int(d)))
                capture(glb, 'd%d' % d, out, (1600, 400))
                image = np.asarray(Image.open(out).convert('RGB'), dtype='f8')
                third = image.shape[1] // 3
                full, stand, medium = (image[:, k * third:(k + 1) * third] for k in range(3))
                rows.append({'turn': turn, 'distance': d, 'standin': difference(full, stand), 'medium': difference(full, medium)})
                print('%-9s turn %2d  %3d m   stand-in %5.1f   medium %5.1f' % (wanted, turn, d, rows[-1]['standin'], rows[-1]['medium']), flush=True)
        results[wanted] = rows
        pieces = [Image.open(work / ('row_%d_d%d.png' % (int(t), int(d)))) for t in TURNS for d in (40.0, 160.0)]
        sheet = Image.new('RGB', (1600, 400 * len(pieces)))
        for k, piece in enumerate(pieces):
            sheet.paste(piece, (0, 400 * k))
        sheet.save(args.out / ('sheet-%s.png' % wanted))
        library._materials.pop('standin', None)
    atlas_file.unlink(missing_ok=True)
    write_text(args.out / 'results.json', json.dumps(results, indent=1))
    for wanted, rows in results.items():
        for d in DISTANCES:
            at = [r for r in rows if r['distance'] == d]
            print('%-9s %3d m   stand-in %5.1f   medium %5.1f' % (wanted, d, np.mean([r['standin'] for r in at]), np.mean([r['medium'] for r in at])))


if __name__ == '__main__':
    main()
