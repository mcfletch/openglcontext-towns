"""Make the organic models from pictures: a textured mesh from the image-to-3D service, reduced to levels of detail.

    python tools/organics/make.py ham imp --work /tmp/organics --service http://172.17.0.1:8000

Each model is described by an entry of :data:`subjects.SUBJECTS`. The mesh the service returns is kept in the ``--work`` directory and
reused while it is there; the run then writes ``<name>.glb``, with the skin inside it, into ``src/openglcontext_towns/heroes/organics/``.
``README.md`` beside this file says what it needs.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import opengl_decimate
import pygltflib
import xatlas
from OpenGLContext.atomicfiles import staged_file
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from subjects import STUDIO, SUBJECTS, Subject

from openglcontext_towns.glbmodel import Level, write_model
from openglcontext_towns.heroes.organics import LOOKS

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / 'src' / 'openglcontext_towns' / 'heroes' / 'organics'
PICTURES = HERE / 'pictures'
#: Points taken from the generated surface, with their colours, that the skins and vertex colours are read from.
SAMPLES = 1_200_000
#: The cosines of the angle between a surface's normal and +z that mark the rim (seen edge-on, where the picture's colours are reliable
#: but not the face's) and the far side (not seen at all).
RIM, FAR = (0.2, 0.65), 0.1
#: The number of the nearest rim samples whose median colour a point of the far side is given.
RIM_NEAREST = 96
#: How far a normal counts against a position when the nearest sample is looked for, so the two faces of a thin wing keep their own colours.
NORMAL_WEIGHT = 0.012


def _post(url: str, body: dict[str, object]) -> dict:
    if not url.startswith(('http://', 'https://')):
        raise ValueError('the service is an http address, not %r' % url)
    request = urllib.request.Request(url, json.dumps(body).encode(), {'content-type': 'application/json'})  # noqa: S310 the scheme is checked above
    with urllib.request.urlopen(request, timeout=900) as response:  # noqa: S310 the scheme is checked above
        return json.loads(response.read())


def draw_picture(service: str, subject: Subject, out: Path, *, style: str = STUDIO) -> None:
    """The subject's picture from its prompt, with ``style`` after it."""
    answer = _post(service + '/v1/images/generations', {'prompt': subject.prompt + ' ' + style, 'size': '1024x1024', 'seed': subject.seed})
    picture = Image.open(io.BytesIO(base64.b64decode(answer['data'][0]['b64_json']))).convert('RGB').resize((768, 768), Image.Resampling.LANCZOS)
    out.parent.mkdir(parents=True, exist_ok=True)
    with staged_file(str(out)) as stream:
        picture.save(stream, format='JPEG', quality=92)


def model_mesh(service: str, subject: Subject, picture: Path, out: Path) -> None:
    """The textured mesh of what ``picture`` shows, as a GLB."""
    if subject.hung:
        buffer = io.BytesIO()
        Image.open(picture).rotate(180).save(buffer, format='JPEG', quality=95)
        image = 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()
    else:
        image = 'data:image/jpeg;base64,' + base64.b64encode(picture.read_bytes()).decode()
    answer = _post(service + '/v1/3d/generations?format=glb&response_format=b64_json',
                   {'image': image, 'target_faces': 10000, 'texture_size': 1024, 'seed': subject.mesh_seed, 'rig': False, 'face_patch': False})
    with staged_file(str(out)) as stream:
        stream.write(base64.b64decode(answer['data'][0]['b64_json']))


# ---- reading ---------------------------------------------------------------------------------------------------------------------------

def load(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A generated GLB's positions, texture coordinates, triangles and colour picture (h, w, 3)."""
    document = pygltflib.GLTF2().load(str(path))
    blob = document.binary_blob()

    def read(index: int) -> np.ndarray:
        accessor = document.accessors[index]
        view = document.bufferViews[accessor.bufferView]
        dtype = {5126: '<f4', 5125: '<u4', 5123: '<u2'}[accessor.componentType]
        width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3}[accessor.type]
        data = np.frombuffer(blob, dtype, accessor.count * width, (view.byteOffset or 0) + (accessor.byteOffset or 0))
        return data.reshape(accessor.count, width)

    primitive = document.meshes[0].primitives[0]
    view = document.bufferViews[document.images[0].bufferView]
    start = view.byteOffset or 0
    picture = np.asarray(Image.open(io.BytesIO(blob[start:start + view.byteLength])).convert('RGB'))
    return (read(primitive.attributes.POSITION).astype('f8'), read(primitive.attributes.TEXCOORD_0).astype('f8'),
            read(primitive.indices).astype('i8').reshape(-1, 3), picture)


def orient(positions: np.ndarray, subject: Subject) -> np.ndarray:
    """The positions laid down, hung, pitched, rolled and turned as the subject asks."""
    p = positions.copy()
    if subject.lay:
        p = p[:, [0, 2, 1]] * (1.0, 1.0, -1.0)
    if subject.hung:
        p = p * (-1.0, -1.0, 1.0)
    a, b, angle = np.radians([subject.pitch, subject.roll, subject.turn])
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])
    about_z = np.array([[np.cos(b), -np.sin(b), 0.0], [np.sin(b), np.cos(b), 0.0], [0.0, 0.0, 1.0]])
    about_y = np.array([[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]])
    return p @ (about_y @ about_z @ about_x).T


def ground(positions: np.ndarray) -> np.ndarray:
    """The positions stood on y = 0, centred on x and z, their largest dimension 1."""
    low, high = positions.min(0), positions.max(0)
    return (positions - [(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2]) / (high - low).max()


def without_plate(positions: np.ndarray, uvs: np.ndarray, triangles: np.ndarray, share: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mesh without the triangles that lie within ``share`` of its height from the bottom, and without the vertices only they used."""
    if share <= 0.0:
        return positions, uvs, triangles
    below = positions[triangles][:, :, 1].max(axis=1) < positions[:, 1].min() + share * np.ptp(positions[:, 1])
    used, kept = np.unique(triangles[~below], return_inverse=True)
    return positions[used], uvs[used], kept.reshape(-1, 3)


# ---- meshes ----------------------------------------------------------------------------------------------------------------------------

def normals_of(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """A unit normal for each vertex, its triangles weighted by area; straight up for a vertex whose triangles have none."""
    face = np.cross(positions[triangles[:, 1]] - positions[triangles[:, 0]], positions[triangles[:, 2]] - positions[triangles[:, 0]])
    normals = np.zeros_like(positions)
    for k in range(3):
        np.add.at(normals, triangles[:, k], face)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(length > 1e-12, normals / np.maximum(length, 1e-12), (0.0, 1.0, 0.0))


def welded(positions: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The surface with the vertices a texture seam split joined again, and loose pieces of under 0.4 % of its triangles dropped."""
    _, first, inverse = np.unique(np.round(positions, 5), axis=0, return_index=True, return_inverse=True)
    positions, triangles = positions[first], inverse.reshape(-1)[triangles]
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(positions), len(positions)))
    _, label = connected_components(graph, directed=False)
    sizes = np.bincount(label[triangles[:, 0]], minlength=label.max() + 1)
    triangles = triangles[sizes[label[triangles[:, 0]]] > 0.004 * len(triangles)]
    used, inverse = np.unique(triangles, return_inverse=True)
    return positions[used], inverse.reshape(-1, 3)


def clustered(positions: np.ndarray, triangles: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The surface with its vertices merged by the cells of the finest grid that leaves at most ``count`` triangles.

    Where the coarsest grid, two cells an axis, leaves more than ``count``, its surface is returned.
    """
    low, size = positions.min(axis=0), np.ptp(positions, axis=0) + 1e-9
    best = None
    for cells in range(2, 65):
        cell = np.minimum((positions - low) / size * cells, cells - 1e-6).astype(int)
        _, first, inverse = np.unique(cell, axis=0, return_index=True, return_inverse=True)
        inverse = inverse.reshape(-1)
        merged = np.stack([np.bincount(inverse, positions[:, axis]) for axis in range(3)], axis=1) / np.bincount(inverse)[:, None]
        faces = inverse[triangles]
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
        _, keep = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        faces = faces[np.sort(keep)]
        if len(faces) > count and best is not None:
            break
        used, relabel = np.unique(faces, return_inverse=True)
        best = (merged[used], relabel.reshape(-1, 3))
        if len(faces) > count:
            break
    assert best is not None
    return best


def reduce(positions: np.ndarray, triangles: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The surface reduced to ``count`` triangles.

    A surface with tunnels or thin shells stops short of a small ``count`` in the quadric reduction, and is then merged by grid cells.
    """
    if len(triangles) <= count:
        return positions, triangles
    result = opengl_decimate.simplify({'POSITION': positions.astype('f4')}, triangles.reshape(-1).astype('u4'),
                                      opengl_decimate.SimplifyOptions(target_count=count, boundary_weight=3.0))
    positions, triangles = np.asarray(result.attributes['POSITION'], 'f8'), np.asarray(result.indices, 'i8').reshape(-1, 3)
    return clustered(positions, triangles, count) if len(triangles) > count else (positions, triangles)


def fitted(positions: np.ndarray, to: np.ndarray) -> np.ndarray:
    """``positions`` stretched along each axis to span the box of ``to``, which keeps a coarse level on the floor and as tall as the finest."""
    low, high = positions.min(axis=0), positions.max(axis=0)
    return (positions - low) / np.maximum(high - low, 1e-9) * (to.max(axis=0) - to.min(axis=0)) + to.min(axis=0)


# ---- colour ----------------------------------------------------------------------------------------------------------------------------

class Skin:
    """The generated surface's colour at any point near it."""

    def __init__(self, positions: np.ndarray, uvs: np.ndarray, triangles: np.ndarray, picture: np.ndarray, *, wrap: bool = False) -> None:
        rng = np.random.default_rng(1)
        corners = positions[triangles]
        face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        area = np.linalg.norm(face, axis=1)
        picked = rng.choice(len(triangles), SAMPLES, p=area / area.sum())
        r1, r2 = np.sqrt(rng.random(SAMPLES)), rng.random(SAMPLES)
        weight = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], axis=1)
        points = (corners[picked] * weight[:, :, None]).sum(1)
        uv = (uvs[triangles[picked]] * weight[:, :, None]).sum(1)
        height, width = picture.shape[:2]
        column = np.clip((uv[:, 0] * width).astype(int), 0, width - 1)
        row = np.clip((uv[:, 1] * height).astype(int), 0, height - 1)
        self.colours = picture[row, column]
        normals = face[picked] / np.maximum(area[picked, None], 1e-12)
        if wrap:
            rim = (normals[:, 2] > RIM[0]) & (normals[:, 2] < RIM[1])
            far = normals[:, 2] < FAR
            tree, colours, behind = cKDTree(points[rim]), self.colours[rim], np.flatnonzero(far)
            self.colours = self.colours.copy()
            for start in range(0, len(behind), 50_000):
                chunk = behind[start:start + 50_000]
                _, nearest = tree.query(points[chunk], k=RIM_NEAREST, workers=-1)
                self.colours[chunk] = np.median(colours[nearest], axis=1)
        self.tree = cKDTree(np.concatenate([points, normals * NORMAL_WEIGHT], axis=1))

    def at(self, points: np.ndarray, normals: np.ndarray, count: int = 1) -> np.ndarray:
        """The sRGB colour, 0 to 255, at each point: the mean of the ``count`` nearest samples."""
        _, index = self.tree.query(np.concatenate([points, normals * NORMAL_WEIGHT], axis=1), k=count, workers=-1)
        colours = self.colours[index].astype('f8')
        return colours if count == 1 else colours.mean(axis=1)


def linear(srgb: np.ndarray) -> np.ndarray:
    """sRGB values of 0 to 255 as linear light, which is what a glTF vertex colour holds."""
    s = srgb / 255.0
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def unwrap(positions: np.ndarray, triangles: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A texture layout for the surface: for each new vertex the vertex it came from, the new triangles and the coordinates."""
    atlas = xatlas.Atlas()
    atlas.add_mesh(positions.astype('f4'), triangles.astype('u4'))
    charts = xatlas.ChartOptions()
    charts.max_cost = 8.0
    pack = xatlas.PackOptions()
    pack.resolution = size
    pack.padding = 2
    atlas.generate(charts, pack)
    mapping, indices, uvs = atlas[0]
    return np.asarray(mapping, 'i8'), np.asarray(indices, 'i8'), np.asarray(uvs, 'f8')


def bake(skin: Skin, positions: np.ndarray, normals: np.ndarray, uvs: np.ndarray, triangles: np.ndarray, size: int) -> Image.Image:
    """The picture that gives the unwrapped surface the generated surface's colours."""
    texel = uvs * size - 0.5
    where, points, facing = [], [], []
    for triangle in triangles:
        a, b, c = texel[triangle]
        low = np.maximum(np.floor(np.minimum(np.minimum(a, b), c)).astype(int) - 1, 0)
        high = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c)).astype(int) + 1, size - 1)
        if np.any(high < low):
            continue
        xs, ys = np.meshgrid(np.arange(low[0], high[0] + 1), np.arange(low[1], high[1] + 1))
        grid = np.stack([xs.ravel(), ys.ravel()], axis=1)
        edges = np.array([b - a, c - a]).T
        determinant = np.linalg.det(edges)
        if abs(determinant) < 1e-9:
            continue
        v, w = np.linalg.solve(edges, (grid - a).T)
        weight = np.stack([1 - v - w, v, w], axis=1)
        # texels up to a little outside the triangle, so a seam has colour on both sides
        reach = 1.0 / max(np.sqrt(abs(determinant)), 1.0)
        inside = np.all(weight >= -reach, axis=1)
        weight = np.clip(weight[inside], 0.0, 1.0)
        weight /= weight.sum(axis=1, keepdims=True)
        where.append(grid[inside])
        points.append(weight @ positions[triangle])
        facing.append(weight @ normals[triangle])
    at = np.concatenate(where)
    colours = skin.at(np.concatenate(points), np.concatenate(facing), 3)
    image = np.zeros((size, size, 3))
    filled = np.zeros((size, size), bool)
    image[at[:, 1], at[:, 0]] = colours
    filled[at[:, 1], at[:, 0]] = True
    _, (rows, columns) = distance_transform_edt(~filled, return_indices=True)
    return Image.fromarray(image[rows, columns].round().astype(np.uint8))


# ---- the asset -------------------------------------------------------------------------------------------------------------------------

def convert(source: Path, subject: Subject) -> tuple[list[Level], Image.Image]:
    """The levels of detail of a generated mesh and the skin of the finest.

    The first level is textured. The two coarser levels carry a linear vertex colour in place of texture coordinates, so every
    distant model is drawn with one material. Every level spans the box of the generated mesh as :func:`ground` set it.
    """
    positions, uvs, triangles, picture = load(source)
    positions, uvs, triangles = without_plate(orient(positions, subject), uvs, triangles, subject.plate)
    positions = ground(positions)
    skin = Skin(positions, uvs, triangles, picture, wrap=subject.wrap)
    surface = welded(positions, triangles)
    fine, faces = reduce(*surface, subject.triangles)
    fine = fitted(fine, positions)
    normals = normals_of(fine, faces)
    mapping, laid, coordinates = unwrap(fine, faces, subject.texture)
    levels = [Level(fine[mapping].astype('f4'), normals[mapping].astype('f4'), laid.astype('u4'), coordinates.astype('f4'))]
    image = bake(skin, fine[mapping], normals[mapping], coordinates, laid, subject.texture)
    for count in (max(subject.triangles // 4, 100), min(max(subject.triangles // 48, 20), 60)):
        p, t = reduce(*surface, count)
        p = fitted(p, positions)
        n = normals_of(p, t)
        levels.append(Level(p.astype('f4'), n.astype('f4'), t.astype('u4'), None, linear(skin.at(p, n, 24)).astype('f4')))
    return levels, image


def make(name: str, work: Path, service: str, *, new_picture: bool = False, subject: Subject | None = None) -> Path:
    """Make the model ``name`` and write its asset; returns the path of its mesh.

    ``subject`` stands in for the entry of :data:`subjects.SUBJECTS`, which is what a run that tries another seed passes.
    """
    subject = subject or SUBJECTS[name]
    work.mkdir(parents=True, exist_ok=True)
    picture = PICTURES / (name + '.jpg')
    raw = work / (name + '.glb')
    if new_picture or not picture.exists():
        draw_picture(service, subject, picture)
        raw.unlink(missing_ok=True)
    if not raw.exists():
        model_mesh(service, subject, picture, raw)
    levels, image = convert(raw, subject)
    ASSETS.mkdir(parents=True, exist_ok=True)
    asset = ASSETS / (name + '.glb')
    skin = io.BytesIO()
    image.save(skin, format='JPEG', quality=90)
    look = LOOKS[name]
    write_model(asset, name, levels, skin=skin.getvalue(), roughness=look.roughness, alpha=look.alpha, emissive=look.emissive)
    return asset


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or '').split('\n')[0])
    parser.add_argument('names', nargs='*', help='the models to make (default: all of them)')
    parser.add_argument('--work', type=Path, required=True, help='where the generated meshes are kept')
    parser.add_argument('--service', default='http://172.17.0.1:8000', help='the image and mesh server (default %(default)s)')
    parser.add_argument('--new-pictures', action='store_true', help='draw the pictures from the prompts again')
    parser.add_argument('--seed', type=int, help='the picture\'s seed, in place of the subject\'s (the picture is drawn again)')
    parser.add_argument('--mesh-seed', type=int, help='the mesh\'s seed, in place of the subject\'s (the mesh is built again)')
    parser.add_argument('--pictures-only', action='store_true', help='draw the pictures that are missing and stop')
    args = parser.parse_args(argv)
    unknown = [name for name in args.names if name not in SUBJECTS]
    if unknown:
        parser.error('no model is named %s' % ', '.join(unknown))
    service = args.service.rstrip('/')
    for name in args.names or SUBJECTS:
        subject = SUBJECTS[name]
        if args.seed is not None:
            subject = dataclasses.replace(subject, seed=args.seed)
        if args.mesh_seed is not None:
            subject = dataclasses.replace(subject, mesh_seed=args.mesh_seed)
        redraw = args.new_pictures or args.seed is not None
        if args.pictures_only:
            picture = PICTURES / (name + '.jpg')
            if redraw or not picture.exists():
                draw_picture(service, subject, picture)
            print(picture, flush=True)
        else:
            if args.mesh_seed is not None:
                (args.work / (name + '.glb')).unlink(missing_ok=True)
            print(make(name, args.work, service, new_picture=redraw, subject=subject), flush=True)


if __name__ == '__main__':
    main()
