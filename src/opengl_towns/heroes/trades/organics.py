"""Organic models of the trades: carcasses, hams, fowl and fish, stored as meshes generated from pictures and set into a furnishing.

Each model is ``organics/<name>.npz`` beside this file, three levels of detail, and ``organics/<name>.jpg``, the skin of the
finest; ``tools/organics/make.py`` makes them from pictures drawn and meshed by the image-to-3D service. A stored model stands on
y = 0, centred on x and z, facing +z, with its largest dimension 1. :func:`stored` names the models present and
:func:`place_organic` sizes one, turns it and sets it into a :class:`~opengl_towns.frame.Frame`.

The finest level wears the model's own skin, the material ``org_<name>``. The coarser levels carry their colour in the vertices and
share the one material :data:`FAR`, so a distant rack of carcasses is a single draw.

:data:`ORGANICS` lists every model the trades' props use. One that is not stored yet is drawn as a stand-in of the same
proportions in a plain material, and :func:`pending` names it.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from importlib.resources import files
from io import BytesIO
from pathlib import Path

import numpy as np
from opengl_extrusions import Primitive

from opengl_towns.files import write_bytes
from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import face
from opengl_towns.materials import Material
from opengl_towns.meshbuilder import Vec

__all__ = ['FAR', 'ORGANICS', 'Level', 'Organic', 'Spec', 'stored', 'pending', 'load_organic', 'organic_materials', 'install_organics', 'place_organic']

#: The material of every coarse level.
FAR = 'org_far'


@dataclass(frozen=True)
class Spec:
    """A model the trades use: the proportions of its stand-in (width, height, depth) and the stand-in's material."""

    extent: tuple[float, float, float]
    material: str
    roughness: float = 0.6


#: Every model the trades' props place, with the proportions of the stand-in drawn until the model is stored.
ORGANICS: dict[str, Spec] = {
    'pig_carcass': Spec((0.52, 1.0, 0.57), 'meat_raw', 0.55),
    'sheep_carcass': Spec((0.67, 1.0, 0.21), 'meat_raw', 0.55),
    'beef_side': Spec((0.49, 1.0, 0.42), 'meat_raw', 0.55),
    'ham': Spec((0.25, 1.0, 0.36), 'ham', 0.6),
    'fowl': Spec((0.75, 0.4, 1.0), 'egg_cream', 0.6),
    'hare': Spec((0.58, 1.0, 0.38), 'wool_grey', 0.9),
    'fish_herring': Spec((0.31, 0.21, 1.0), 'fish_silver', 0.3),
    'fish_trout': Spec((0.22, 0.35, 1.0), 'fish_silver', 0.3),
    'fish_pike': Spec((0.27, 0.23, 1.0), 'fish_dark', 0.35),
}


@dataclass(frozen=True)
class Level:
    """One level of detail: ``uvs`` into the skin, or ``colours`` (linear RGB) at the vertices."""

    positions: np.ndarray
    normals: np.ndarray
    triangles: np.ndarray
    uvs: np.ndarray | None = None
    colours: np.ndarray | None = None


@dataclass(frozen=True)
class Organic:
    """A stored model: its levels, finest first."""

    name: str
    levels: tuple[Level, ...]

    @property
    def extent(self) -> np.ndarray:
        """The width, height and depth of the finest level."""
        return np.ptp(self.levels[0].positions, axis=0)


def _read(filename: str) -> bytes:
    return (files(__package__ or 'opengl_towns.heroes.trades') / 'organics' / filename).read_bytes()


@functools.cache
def stored() -> tuple[str, ...]:
    """The names of the models whose mesh is stored, sorted."""
    folder = files(__package__ or 'opengl_towns.heroes.trades') / 'organics'
    if not folder.is_dir():
        return ()
    return tuple(sorted(entry.name.removesuffix('.npz') for entry in folder.iterdir() if entry.name.endswith('.npz')))


def pending() -> tuple[str, ...]:
    """The models of :data:`ORGANICS` that are not stored, drawn as stand-ins."""
    have = set(stored())
    return tuple(name for name in ORGANICS if name not in have)


@functools.cache
def load_organic(name: str) -> Organic:
    """The stored model ``name``."""
    with np.load(BytesIO(_read(name + '.npz'))) as arrays:
        levels = tuple(Level(arrays['positions%d' % k], arrays['normals%d' % k], arrays['triangles%d' % k],
                             arrays.get('uvs%d' % k), arrays.get('colours%d' % k)) for k in range(3))
    return Organic(name, levels)


def organic_materials() -> list[Material]:
    """A material for each stored model's skin, and :data:`FAR`."""
    return [Material('org_' + name, texture='organic_' + name, roughness=ORGANICS[name].roughness if name in ORGANICS else 0.7, metallic=0.0)
            for name in stored()] + [Material(FAR, plain_roughness=0.7)]


def install_organics(textures: Path) -> None:
    """Write each stored model's skin into the texture folder ``textures``, where a material reads it."""
    textures = Path(textures)
    textures.mkdir(parents=True, exist_ok=True)
    for name in stored():
        skin = _read(name + '.jpg')
        path = textures / ('organic_%s_diff.jpg' % name)
        if not path.exists() or path.read_bytes() != skin:
            write_bytes(path, skin)


def _turn(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """The rotation that rolls about z, then pitches about x, then turns about y."""
    cy, sy, cx, sx, cz, sz = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    about_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    about_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return about_y @ about_x @ about_z


def place_organic(f: Frame, name: str, at: Vec, *, height: float | None = None, width: float | None = None, length: float | None = None,
                  yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, anchor: str = 'base') -> None:
    """Set the model ``name`` into the frame at the level its detail asks for.

    Exactly one size is given, in metres: the model's ``height``, its ``width``, or the ``length`` of its largest dimension, each
    measured before it is turned. It is rolled about z, pitched about x and turned about y, in radians, and then set so that
    ``at`` is under the middle of it (``anchor='base'``), over the middle of it (``'top'``, for what hangs) or at its centre
    (``'centre'``). A model that is not stored is drawn as its stand-in.
    """
    sizes = [value for value in (height, width, length) if value is not None]
    if len(sizes) != 1 or not sizes[0] > 0.0:
        raise ValueError('give one size above zero: height, width or length, not %r' % ((height, width, length),))
    if anchor not in ('base', 'top', 'centre'):
        raise ValueError("anchor is 'base', 'top' or 'centre', not %r" % (anchor,))
    if name not in stored():
        _stand_in(f, name, at, sizes[0], 'height' if height is not None else 'width' if width is not None else 'length', _turn(yaw, pitch, roll), anchor)
        return
    organic = load_organic(name)
    extent = organic.extent
    measured = extent[1] if height is not None else extent[0] if width is not None else extent.max()
    turn = _turn(yaw, pitch, roll)
    linear = turn * (sizes[0] / float(measured))
    # the finest level sets where it sits, so every level sits in the same place
    shape = organic.levels[0].positions @ linear.T
    low, high = shape.min(axis=0), shape.max(axis=0)
    seat = (low + high) / 2.0
    if anchor == 'base':
        seat[1] = low[1]
    elif anchor == 'top':
        seat[1] = high[1]
    level = organic.levels[min(f.detail, len(organic.levels) - 1)]
    local = level.positions @ linear.T + (np.asarray(at, dtype='f8') - seat)
    positions = local @ f.rotation.T + f.origin
    if f.mesh.warp is not None:
        positions = f.mesh.warp(positions)
    chosen = 'org_' + name
    colours = np.ones((len(positions), 4))
    if level.colours is not None:
        colours[:, :3] = level.colours
        chosen = FAR
    if f.mesh.color is not None:
        colours[:, :3] *= f.mesh.color(positions, f.mesh.materials[chosen])
    attributes = {'POSITION': positions.astype('f4'), 'NORMAL': (level.normals @ (f.rotation @ turn).T).astype('f4'),
                  'TEXCOORD_0': (level.uvs if level.uvs is not None else np.zeros((len(positions), 2))).astype('f4'),
                  'COLOR_0': colours.astype('f4')}
    f.mesh.add_primitive(chosen, Primitive(attributes, level.triangles.reshape(-1).astype('u4')))


def _stand_in(f: Frame, name: str, at: Vec, size: float, measure: str, turn: np.ndarray, anchor: str) -> None:
    """The stand-in for a model that is not stored: an ellipsoid of its proportions, in a plain material, set as the model would be."""
    spec = ORGANICS[name]
    extent = np.asarray(spec.extent, dtype='f8')
    scale = size / float(extent[1] if measure == 'height' else extent[0] if measure == 'width' else extent.max())
    half = extent * scale / 2.0
    # an ellipsoid's reach along each axis after the turn
    reach = np.sqrt(((turn * half) ** 2).sum(axis=1))
    low, high = -reach, reach
    seat = (low + high) / 2.0
    if anchor == 'base':
        seat[1] = low[1]
    elif anchor == 'top':
        seat[1] = high[1]
    centre = np.asarray(at, dtype='f8') - seat
    _turned_blob(f, spec.material, centre, half, turn)


def _turned_blob(f: Frame, material: str, centre: np.ndarray, half: np.ndarray, turn: np.ndarray) -> None:
    """An ellipsoid of half-sizes ``half`` turned by ``turn``, drawn through the frame."""
    columns, rows = (10, 6) if f.detail == 0 else (6, 4) if f.detail == 1 else (4, 2)

    def point(u: float, v: float) -> np.ndarray:
        phi, theta = np.pi * v, 2 * np.pi * u
        local = np.array([np.sin(phi) * np.cos(theta) * half[0], -np.cos(phi) * half[1], np.sin(phi) * np.sin(theta) * half[2]])
        return centre + turn @ local

    grid = [[point((i % columns) / columns, j / rows) for j in range(rows + 1)] for i in range(columns + 1)]
    for i in range(columns):
        for j in range(rows):
            quad = [grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]]
            kept = [c for k, c in enumerate(quad) if k == 0 or not np.allclose(c, quad[k - 1], atol=1e-9)]
            if len(kept) > 1 and np.allclose(kept[0], kept[-1], atol=1e-9):
                kept.pop()
            if len(kept) >= 3:
                face(f, material, kept, sum(kept) / len(kept) - centre)

