"""Make the statues of the elvish cathedral from pictures: geometry from the image-to-geometry service, a head grafted from a close-up, and levels of detail.

    python tools/statues/make.py priestess --work /tmp/statues --service http://127.0.0.1:8000

Each statue is described by an entry of :data:`STATUES`. The run keeps what it makes in the ``--work`` directory and skips a step whose file is
already there, then writes ``src/openglcontext_towns/heroes/cathedral/statuary/<name>.glb``. ``README.md`` beside this file says what it needs.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import opengl_decimate
import pygltflib
from OpenGLContext.atomicfiles import staged_file
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from openglcontext_towns.glbmodel import Level, write_model
from openglcontext_towns.heroes.cathedral.statuary import Surface

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / 'src' / 'openglcontext_towns' / 'heroes' / 'cathedral' / 'statuary'
#: The height every generated mesh is scaled to while it is worked on; the asset keeps these units.
HEIGHT = 4.2


@dataclass(frozen=True)
class Ears:
    """Where the tips of the ears are: further than ``out`` from ``x`` sideways, between the heights ``low`` and ``high``."""

    x: float
    out: float
    low: float
    high: float

    def middle(self, points: np.ndarray) -> np.ndarray:
        pick = (np.abs(points[:, 0] - self.x) > self.out) & (points[:, 1] > self.low) & (points[:, 1] < self.high)
        found = points[pick].mean(0)
        found[0] = self.x
        return found


@dataclass(frozen=True)
class Neck:
    """Join the head to the body across a band ``half`` above and below the height ``cut``, fading from one to the other over ``ramp`` each way."""

    cut: float
    half: float
    ramp: float


@dataclass(frozen=True)
class Face:
    """Take only the face from the close-up: inside an ellipsoid at ``centre`` with the radii ``radii``."""

    centre: tuple[float, float, float]
    radii: tuple[float, float, float]

    def reach(self, points: np.ndarray) -> np.ndarray:
        """Each point's distance from the centre, 1 on the ellipsoid."""
        return np.linalg.norm((points - np.asarray(self.centre)) / np.asarray(self.radii), axis=1)


@dataclass(frozen=True)
class Head:
    """The close-up a statue's head is generated from, and how it is fitted to the body.

    The close-up is made by the service's image edit of ``crop`` (a box of the body's picture, in pixels).
    ``scale`` is the first guess of the head's size against the body's; None takes it from the span of the ears.
    ``from_heights`` and ``to_height`` limit the points the fit compares on the head and on the body; without them the face's ellipsoid does.
    """

    crop: tuple[int, int, int, int]
    size: tuple[int, int]
    prompt: str
    seed: int
    head_ears: Ears
    body_ears: Ears
    join: Neck | Face
    scale: float | None = None
    from_heights: tuple[float, float] | None = None
    to_height: float | None = None


@dataclass(frozen=True)
class Statue:
    prompt: str
    seed: int
    size: tuple[int, int]
    #: Triangles of each level, finest first. The levels of a grafted statue named in ``grafted`` take their parts' shares from it.
    levels: tuple[int, ...]
    head: Head | None = None
    #: For each of the first levels of a grafted statue: the triangles of each part of the join, in order.
    grafted: tuple[tuple[int, ...], ...] = ()


STUDIO = 'Museum sculpture photograph, plain flat dark grey background, soft even studio lighting.'
CLOSE = 'The whole head and the top of the shoulders fit inside the frame, front view, face looking straight at the camera. Plain flat dark grey background, soft directional studio lighting.'

STATUES: dict[str, Statue] = {
    'goddess': Statue(
        'Full-length white marble statue of a tall slender elven moon goddess. Serene beautiful face with high cheekbones, long pointed elf ears, very long wavy hair falling to her knees, '
        'a slim circlet with a crescent moon on her forehead. Finely carved flowing gown with deep folds. Both hands hold a flowering branch close against her chest. Standing upright on a '
        'low round marble base, front view, the whole figure from the top of the crown to the base visible with margin around it. ' + STUDIO,
        11, (832, 1472), levels=(50000, 10000, 1600, 600), grafted=((22000, 6000, 22000), (4600, 1200, 4200)),
        head=Head((266, 40, 578, 420), (832, 1013),
                  'Close-up museum photograph of this exact white marble elf goddess statue head and shoulders, front view, face looking straight at the camera. Crisply carved open eyes with '
                  'eyelids and irises, defined eyebrows, nose and lips, long pointed ears, the circlet with a crescent moon on the forehead, wavy hair with deeply carved strands. The whole head '
                  'including the crescent fits inside the frame. Plain flat dark grey background, soft directional studio lighting.',
                  5, head_ears=Ears(0.0, 1.30, 0.0, HEIGHT), body_ears=Ears(0.007, 0.285, 3.98, 4.15), join=Neck(3.62, 0.13, 0.10),
                  scale=0.23, from_heights=(1.2, 3.45), to_height=3.70)),
    'priestess': Statue(
        'Full-length white marble statue of a slender elven priestess standing upright. A long thin veil falls from the crown of her head over her shoulders and down her back to the ground, '
        'framing her face, head slightly bowed, eyes closed, long pointed elf ears. Finely carved flowing robes with deep vertical folds. Hands pressed together in prayer at her breast. '
        'Standing on a low round marble base, front view, the whole figure from the top of the head to the base visible with margin around it. ' + STUDIO,
        8, (832, 1472), levels=(12000, 3000, 600), grafted=((8000, 4000), (2200, 800)),
        head=Head((256, 60, 576, 380), (1024, 1024),
                  'Close-up museum photograph of this exact white marble elf priestess statue head, veil and long pointed ears. Crisply carved face with gently closed eyes, eyelids and lashes, '
                  'defined eyebrows, straight nose and soft lips. ' + CLOSE,
                  5, head_ears=Ears(0.0, 1.45, 2.75, 3.10), body_ears=Ears(0.0, 0.31, 3.87, 4.00), join=Face((0.0, 3.885, 0.17), (0.17, 0.23, 0.20)))),
    'acolyte': Statue(
        'Full-length white marble statue of a tall slender elven young man, an acolyte, standing upright. A deep hood and long cloak fall to the ground, his face calm inside the hood, long '
        'pointed elf ears. Finely carved long robes with deep vertical folds and a narrow sash. Both hands hold a shallow round offering bowl before his chest. Standing on a low round marble '
        'base, front view, the whole figure from the top of the hood to the base visible with margin around it. ' + STUDIO,
        3, (832, 1472), levels=(12000, 3000, 600), grafted=((8000, 4000), (2200, 800)),
        head=Head((256, 50, 576, 370), (1024, 1024),
                  'Close-up museum photograph of this exact white marble elf acolyte statue head, deep hood and long pointed ears. Crisply carved face of a young man with open eyes with eyelids '
                  'and irises, defined eyebrows, straight nose and lips. ' + CLOSE,
                  5, head_ears=Ears(-0.094, 1.28, 2.85, 3.10), body_ears=Ears(0.0, 0.24, 3.99, 4.12), join=Face((0.0, 3.955, 0.19), (0.14, 0.20, 0.19)))),
    'stag': Statue(
        'White marble statue of one elegant young stag standing still, head raised and turned a little to the viewer, thick sturdy branching antlers, slender legs, standing on a low flat '
        'oval marble base with leaves carved around its feet. Side view, the whole animal from the antler tips to the base visible with margin around it. ' + STUDIO,
        3, (1216, 1216), levels=(12000, 3000, 600)),
}


def _save(path: Path, data: bytes) -> None:
    """Write ``data`` as the whole of ``path``, or leave ``path`` as it was."""
    with staged_file(str(path)) as stream:
        stream.write(data)


def _save_picture(picture: Image.Image, path: Path) -> None:
    with staged_file(str(path)) as stream:
        picture.save(stream, format='PNG')


# ---- the service -----------------------------------------------------------------------------------------------------------------------

def _post(url: str, body: bytes, content_type: str) -> bytes:
    if not url.startswith(('http://', 'https://')):
        raise ValueError('the service is an http address, not %r' % url)
    request = urllib.request.Request(url, body, {'content-type': content_type})  # noqa: S310 the scheme is checked above
    with urllib.request.urlopen(request, timeout=900) as response:  # noqa: S310 the scheme is checked above
        return response.read()


def _multipart(fields: dict[str, str], name: str, picture: Path) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = io.BytesIO()
    for key, value in fields.items():
        out.write(('--%s\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n' % (boundary, key, value)).encode())
    out.write(('--%s\r\nContent-Disposition: form-data; name="%s"; filename="%s"\r\nContent-Type: image/png\r\n\r\n' % (boundary, name, picture.name)).encode())
    out.write(picture.read_bytes())
    out.write(('\r\n--%s--\r\n' % boundary).encode())
    return out.getvalue(), 'multipart/form-data; boundary=' + boundary


def draw_picture(service: str, statue: Statue, out: Path) -> None:
    """The statue's picture from its prompt."""
    body = json.dumps({'prompt': statue.prompt, 'size': '%dx%d' % statue.size, 'seed': statue.seed}).encode()
    answer = json.loads(_post(service + '/v1/images/generations', body, 'application/json'))
    _save(out, base64.b64decode(answer['data'][0]['b64_json']))


def draw_head(service: str, head: Head, picture: Path, out: Path) -> None:
    """A close-up of the head of the statue in ``picture``."""
    crop = out.with_name(out.stem + '_crop.png')
    _save_picture(Image.open(picture).crop(head.crop).resize(head.size, Image.Resampling.LANCZOS), crop)
    body, kind = _multipart({'prompt': head.prompt, 'seed': str(head.seed), 'size': '1024x1024'}, 'image[]', crop)
    answer = json.loads(_post(service + '/v1/images/edits', body, kind))
    _save(out, base64.b64decode(answer['data'][0]['b64_json']))


def model_geometry(service: str, picture: Path, out: Path, *, smooth: int = 10) -> None:
    """The surface of what ``picture`` shows, as a GLB."""
    body, kind = _multipart({'matte': 'isnet-general-use', 'depth': '9', 'steps': '20', 'smooth': str(smooth)}, 'image', picture)
    _save(out, _post(service + '/v1/3d/geometry', body, kind))


# ---- meshes ----------------------------------------------------------------------------------------------------------------------------

def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """A generated GLB's surface stood on y = 0 and centred, :data:`HEIGHT` tall: positions and triangles."""
    document = pygltflib.GLTF2().load(str(path))
    blob = document.binary_blob()

    def read(index: int) -> np.ndarray:
        accessor = document.accessors[index]
        view = document.bufferViews[accessor.bufferView]
        dtype = {5126: '<f4', 5125: '<u4', 5123: '<u2'}[accessor.componentType]
        width = {'SCALAR': 1, 'VEC3': 3}[accessor.type]
        data = np.frombuffer(blob, dtype, accessor.count * width, (view.byteOffset or 0) + (accessor.byteOffset or 0))
        return data.reshape(accessor.count, width) if width > 1 else data

    primitive = document.meshes[0].primitives[0]
    positions = read(primitive.attributes.POSITION).astype('f4').copy()
    triangles = read(primitive.indices).astype('u4').reshape(-1, 3)
    low, high = positions.min(0), positions.max(0)
    positions -= [(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2]
    positions *= HEIGHT / (high[1] - low[1])
    return positions, triangles


def normals_of(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """A unit normal for each vertex, its triangles weighted by area."""
    face = np.cross(positions[triangles[:, 1]] - positions[triangles[:, 0]], positions[triangles[:, 2]] - positions[triangles[:, 0]])
    normals = np.zeros_like(positions)
    for k in range(3):
        np.add.at(normals, triangles[:, k], face)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def compact(positions: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mesh with the vertices no triangle uses removed."""
    used, inverse = np.unique(triangles, return_inverse=True)
    return positions[used].astype('f4'), inverse.reshape(-1, 3).astype('u4')


def without_crumbs(positions: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mesh without loose pieces of under 0.4 % of its triangles."""
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(positions), len(positions)))
    _, label = connected_components(graph, directed=False)
    sizes = np.bincount(label[triangles[:, 0]], minlength=label.max() + 1)
    return compact(positions, triangles[sizes[label[triangles[:, 0]]] > 0.004 * len(triangles)])


def reduce(positions: np.ndarray, triangles: np.ndarray, count: int, **options: float) -> tuple[np.ndarray, np.ndarray]:
    """The mesh reduced to ``count`` triangles."""
    result = opengl_decimate.simplify({'POSITION': positions}, triangles.reshape(-1).astype('u4'),
                                      opengl_decimate.SimplifyOptions(target_count=count, **options))
    return np.asarray(result.attributes['POSITION'], 'f4'), np.asarray(result.indices, 'u4').reshape(-1, 3)


# ---- the graft -------------------------------------------------------------------------------------------------------------------------

def fit_head(head: Head, body: np.ndarray, close_up: np.ndarray) -> np.ndarray:
    """``close_up`` moved, turned and sized onto the body's head: a similarity fit of the nearest points, starting from the ears."""
    ours, theirs = head.head_ears.middle(close_up), head.body_ears.middle(body)

    def span(ears: Ears, points: np.ndarray) -> float:
        pick = (np.abs(points[:, 0] - ears.x) > ears.out) & (points[:, 1] > ears.low) & (points[:, 1] < ears.high)
        return float(points[pick, 0].max() - points[pick, 0].min())

    scale = head.scale or span(head.body_ears, body) / span(head.head_ears, close_up)
    matrix = np.eye(4)
    matrix[:3, :3] *= scale
    matrix[:3, 3] = theirs - scale * ours
    guessed = close_up * scale + matrix[:3, 3]
    if isinstance(head.join, Face):
        source = close_up[head.join.reach(guessed) < 1.5]
        target = body[head.join.reach(body) < 1.5]
    else:
        assert head.from_heights is not None and head.to_height is not None
        source = close_up[(close_up[:, 1] > head.from_heights[0]) & (close_up[:, 1] < head.from_heights[1])]
        target = body[body[:, 1] > head.to_height]
    rng = np.random.default_rng(1)
    source = source[rng.choice(len(source), min(8000, len(source)), replace=False)]
    target = target[rng.choice(len(target), min(8000, len(target)), replace=False)]
    tree = cKDTree(target)
    distances = np.zeros(1)
    for _step in range(120):
        moved = source @ matrix[:3, :3].T + matrix[:3, 3]
        # pairs both ways: every point of either head has to find a partner on the other, so neither can shrink away
        d1, i1 = tree.query(moved)
        d2, i2 = cKDTree(moved).query(target)
        a = np.concatenate([source, source[i2]])
        b = np.concatenate([target[i1], target])
        distances = np.concatenate([d1, d2])
        keep = distances < max(float(np.quantile(distances, 0.8)), 1e-3)
        a, b = a[keep], b[keep]
        ca, cb = a.mean(0), b.mean(0)
        u, sv, vt = np.linalg.svd((b - cb).T @ (a - ca) / len(a))
        sign = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
        rotation = u @ sign @ vt
        k = float((sv * np.diag(sign)).sum() / ((a - ca) ** 2).sum(1).mean())
        matrix = np.eye(4)
        matrix[:3, :3] = k * rotation
        matrix[:3, 3] = cb - k * rotation @ ca
    size = float(np.cbrt(np.linalg.det(matrix[:3, :3])))
    angle = np.degrees(np.arccos(np.clip((np.trace(matrix[:3, :3] / size) - 1) / 2, -1, 1)))
    print('head fitted: scale %.4f, turned %.1f degrees, median distance %.4f' % (size, angle, np.median(distances)))
    return (close_up @ matrix[:3, :3].T + matrix[:3, 3]).astype('f4')


def _signed_distance(points: np.ndarray, surface: np.ndarray, normals: np.ndarray) -> np.ndarray:
    gap, index = cKDTree(surface).query(points, k=6, workers=-1)
    plane = ((points[:, None, :] - surface[index]) * normals[index]).sum(2)
    weight = 1.0 / (gap + 0.001)
    signed = (plane * weight).sum(1) / weight.sum(1)
    far = gap[:, 0] > 0.012
    signed[far] = np.sign(signed[far]) * gap[far, 0]
    return signed


def _blended(meshes: list[tuple[np.ndarray, np.ndarray]], low: np.ndarray, high: np.ndarray, voxel: float, share) -> tuple[np.ndarray, np.ndarray]:
    """The surface of two meshes' distance fields mixed inside the box ``low`` to ``high``; ``share(points)`` is the second mesh's part, 0 to 1."""
    from skimage import measure

    axes = [np.arange(low[i], high[i] + voxel, voxel) for i in range(3)]
    shape = tuple(len(a) for a in axes)
    points = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    fields = []
    for positions, triangles in meshes:
        near = np.all((positions > low - 0.06) & (positions < high + 0.06), axis=1)
        fields.append(_signed_distance(points, positions[near], normals_of(positions, triangles)[near]))
    t = np.clip(share(points), 0.0, 1.0)
    t = t * t * (3 - 2 * t)
    field = ((1 - t) * fields[0] + t * fields[1]).reshape(shape)
    vertices, faces, _, _ = measure.marching_cubes(field, 0.0, spacing=(voxel,) * 3)
    vertices += low
    # outward is where the field grows
    corners = vertices[faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    gradient = np.stack(np.gradient(field), -1)
    cell = np.clip(((corners.mean(1) - low) / voxel).round().astype(int), 0, np.array(shape) - 1)
    if ((normal * gradient[cell[:, 0], cell[:, 1], cell[:, 2]]).sum(1) > 0).mean() < 0.5:
        faces = faces[:, ::-1]
    return vertices.astype('f4'), faces.copy().astype('u4')


def graft(head: Head, body: tuple[np.ndarray, np.ndarray], close_up: tuple[np.ndarray, np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
    """The parts of the joined statue: body, neck and head for a :class:`Neck`; body and face for a :class:`Face`."""
    positions, triangles = body
    moved = (fit_head(head, positions, close_up[0]), close_up[1])
    join = head.join
    if isinstance(join, Neck):
        band = [p[(p[:, 1] > join.cut - join.half) & (p[:, 1] < join.cut + join.half)] for p in (positions, moved[0])]
        both = np.concatenate(band)
        low, high = both.min(0) - 0.02, both.max(0) + 0.02
        low[1], high[1] = join.cut - join.half, join.cut + join.half
        neck = _blended([body, moved], low, high, 0.0035, lambda p: (p[:, 1] - (join.cut - join.ramp)) / (2 * join.ramp))
        under = triangles[(positions[:, 1] < join.cut - join.half + 0.012)[triangles].all(1)]
        over = moved[1][(moved[0][:, 1] > join.cut + join.half - 0.012)[moved[1]].all(1)]
        return [compact(positions, under), neck, compact(moved[0], over)]
    centre, radii = np.asarray(join.centre), np.asarray(join.radii)
    face = _blended([body, moved], centre - 1.15 * radii, centre + 1.15 * radii, 0.0025, lambda p: (1.0 - join.reach(p)) / 0.3)
    outside = triangles[join.reach(positions[triangles].mean(1)) >= 1.02]
    inside = face[1][join.reach(face[0][face[1]].mean(1)) < 1.07]
    return [compact(positions, outside), compact(face[0], inside)]


# ---- the levels ------------------------------------------------------------------------------------------------------------------------

def make_levels(statue: Statue, body: tuple[np.ndarray, np.ndarray], parts: list[tuple[np.ndarray, np.ndarray]] | None) -> list[Level]:
    """The levels, finest first, with their vertex normals. The levels past the grafted ones are the body as generated: one closed surface with no join to crack open."""
    out: list[Level] = []
    for level, count in enumerate(statue.levels):
        if parts is not None and level < len(statue.grafted):
            positions, triangles, offset = [], [], 0
            for part, share in zip(parts, statue.grafted[level], strict=True):
                p, t = reduce(*without_crumbs(*part), share, boundary_weight=4.0)
                positions.append(p)
                triangles.append(t + offset)
                offset += len(p)
            p, t = np.concatenate(positions), np.concatenate(triangles)
        else:
            p, t = reduce(*body, count)
        p, t = p.astype('f4'), t.astype('u4')
        out.append(Level(p, Surface(p, t.astype('i8')).normals(), t))
        print('level %d: %d triangles' % (level, len(t)))
    return out


def make(name: str, work: Path, service: str, *, new_pictures: bool = False) -> Path:
    """Make the statue ``name`` and write its asset; returns the asset's path."""
    statue = STATUES[name]
    work.mkdir(parents=True, exist_ok=True)
    picture = work / (name + '.png')
    if not picture.exists():
        if new_pictures:
            draw_picture(service, statue, picture)
        else:
            _save_picture(Image.open(HERE / 'pictures' / (name + '.jpg')), picture)
    raw = work / (name + '.glb')
    if not raw.exists():
        model_geometry(service, picture, raw)
    body = load(raw)
    parts = None
    if statue.head is not None:
        close_up = work / (name + '_head.png')
        if not close_up.exists():
            if new_pictures:
                draw_head(service, statue.head, picture, close_up)
            else:
                _save_picture(Image.open(HERE / 'pictures' / (name + '_head.jpg')), close_up)
        head_raw = work / (name + '_head.glb')
        if not head_raw.exists():
            model_geometry(service, close_up, head_raw, smooth=4)
        parts = graft(statue.head, body, load(head_raw))
    asset = ASSETS / (name + '.glb')
    ASSETS.mkdir(parents=True, exist_ok=True)
    write_model(asset, name, make_levels(statue, body, parts), roughness=0.45, tint=(0.74, 0.745, 0.76))
    return asset


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or '').split('\n')[0])
    parser.add_argument('names', nargs='+', choices=sorted(STATUES), help='the statues to make')
    parser.add_argument('--work', type=Path, required=True, help='where the pictures and the raw meshes are kept')
    parser.add_argument('--service', default='http://127.0.0.1:8000', help='the image and geometry server (default %(default)s)')
    parser.add_argument('--new-pictures', action='store_true', help='generate the pictures from the prompts instead of using those in pictures/')
    args = parser.parse_args(argv)
    for name in args.names:
        print(make(name, args.work, args.service.rstrip('/'), new_pictures=args.new_pictures))


if __name__ == '__main__':
    main()
