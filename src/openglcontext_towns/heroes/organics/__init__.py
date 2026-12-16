"""Organic models: stored meshes with painted skins, set into a furnishing.

Each model is ``<name>.glb`` beside this file (see :mod:`openglcontext_towns.glbmodel`): three levels of detail and, inside the file,
the skin of the finest. ``tools/organics/make.py`` makes them from pictures drawn and meshed by the image-to-3D service. A stored model stands on y = 0,
centred on x and z, facing +z, with its largest dimension 1. :func:`stored` names the models present and :func:`place_organic`
sizes one, turns it and sets it into a :class:`~openglcontext_towns.frame.Frame`.

The finest level wears the model's own skin, the material ``org_<name>``. The coarser levels carry their colour in the vertices and
share the one material :data:`FAR`, so a distant shelf of specimens or rack of carcasses is a single draw.

:data:`ORGANICS` lists the models the trades' props use. One that is not stored yet is drawn as a stand-in of the same
proportions in a plain material, and :func:`pending` names it.
"""
from __future__ import annotations

import functools
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
from opengl_extrusions import Primitive

from openglcontext_towns.files import write_bytes
from openglcontext_towns.frame import Frame
from openglcontext_towns.glbmodel import Level, read_model
from openglcontext_towns.heroes.furnishings_base import face
from openglcontext_towns.materials import Material
from openglcontext_towns.meshbuilder import Vec

__all__ = ['FAR', 'LOOKS', 'ORGANICS', 'VARIANTS', 'Look', 'Level', 'Organic', 'Spec', 'stored', 'pending', 'load_organic', 'organic_materials',
           'install_organics', 'place_organic']

#: The material of every coarse level.
FAR = 'org_far'


@dataclass(frozen=True)
class Look:
    """How a model's surface takes the light."""

    roughness: float = 0.7
    alpha: float = 1.0
    #: Draw both faces: thin leaves, whose far side shows between them. A surface seen through (``alpha`` under one) always does.
    double_sided: bool = False
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)


_WET = Look(0.42)
_SKIN = Look(0.55)
_FUR = Look(0.85)
_DRY = Look(0.8)
_BONE = Look(0.65)
_MEAT = Look(0.55)

#: How each model's surface looks, for every model ``tools/organics/subjects.py`` describes.
LOOKS: dict[str, Look] = {
    'imp': _SKIN, 'rat': _FUR, 'rat_up': _FUR, 'raven': Look(0.5), 'toad': _WET, 'snake': Look(0.4), 'spider': _FUR, 'eyeball_walker': Look(0.3),
    'eyeball': Look(0.2), 'bat': _FUR, 'bat_dried': _DRY, 'bat_wings': _DRY, 'jellyfish': Look(0.2, alpha=0.78, emissive=(0.05, 0.2, 0.17)),
    'tentacles': Look(0.3), 'owl': _FUR, 'skull': _BONE, 'skeleton': _BONE, 'fish_dried': Look(0.6), 'lizard_dried': _DRY, 'herbs': Look(0.92),
    'lavender': Look(0.92), 'chillies': Look(0.55), 'garlic': Look(0.75), 'mandrake': _DRY, 'frog_dried': _DRY, 'newt': _WET,
    'shrunken_head': _DRY, 'hand': _SKIN, 'pale_thing': _WET, 'apple': Look(0.4), 'loaf': Look(0.9), 'bone': _BONE, 'fang': Look(0.4),
    'root_claw': Look(0.7), 'mask': Look(0.25), 'feathers': Look(0.5), 'quills': Look(0.6), 'horn': Look(0.4), 'teeth_dish': Look(0.5),
    'pig_carcass': _MEAT, 'sheep_carcass': _MEAT, 'beef_side': _MEAT, 'ham': Look(0.6), 'fowl': Look(0.6), 'hare': Look(0.9),
    'fish_herring': Look(0.3), 'fish_trout': Look(0.3), 'fish_pike': Look(0.35), 'wyvern_skeleton': _BONE, 'eagle_finial': Look(0.85),
    'sheep': _FUR, 'pig': _SKIN, 'hen': Look(0.8), 'cow': Look(0.75),
    'cabbage': Look(0.9, double_sided=True), 'cabbage_white': Look(0.9, double_sided=True), 'lettuce': Look(0.9, double_sided=True), 'pumpkin': Look(0.75), 'squash': Look(0.8), 'onion_bulb': Look(0.7),
    'scarecrow': Look(0.95),
}

#: Materials that draw a model's skin in another tint: name to (model, tint).
VARIANTS: dict[str, tuple[str, tuple[float, float, float]]] = {
    'org_spider_dried': ('spider', (0.75, 0.6, 0.45)),
    'org_toad_pale': ('toad', (1.0, 0.95, 0.75)),
    'org_apple_rotten': ('apple', (0.3, 0.22, 0.16)),
    'org_lettuce_bronze': ('lettuce', (0.85, 0.5, 0.45)),
}


@dataclass(frozen=True)
class Spec:
    """A model the trades use: the proportions of its stand-in (width, height, depth) and the stand-in's material."""

    extent: tuple[float, float, float]
    material: str


#: The models the trades' props and the wayside pieces place, with the proportions of the stand-in drawn until the model is stored.
ORGANICS: dict[str, Spec] = {
    'pig_carcass': Spec((0.52, 1.0, 0.57), 'meat_raw'),
    'sheep_carcass': Spec((0.67, 1.0, 0.21), 'meat_raw'),
    'beef_side': Spec((0.49, 1.0, 0.42), 'meat_raw'),
    'ham': Spec((0.25, 1.0, 0.36), 'ham'),
    'fowl': Spec((0.75, 0.4, 1.0), 'egg_cream'),
    'hare': Spec((0.58, 1.0, 0.38), 'wool_grey'),
    'fish_herring': Spec((0.31, 0.21, 1.0), 'fish_silver'),
    'fish_trout': Spec((0.22, 0.35, 1.0), 'fish_silver'),
    'fish_pike': Spec((0.27, 0.23, 1.0), 'fish_dark'),
    'wyvern_skeleton': Spec((0.986, 0.446, 1.0), 'bone_weathered'),
    'eagle_finial': Spec((0.59, 1.0, 0.901), 'stone_warm'),
}


@dataclass(frozen=True)
class Organic:
    """A stored model: its levels, finest first, and the encoded JPEG the finest wears."""

    name: str
    levels: tuple[Level, ...]
    skin: bytes

    @property
    def extent(self) -> np.ndarray:
        """The width, height and depth of the finest level."""
        return np.ptp(self.levels[0].positions, axis=0)


def _read(filename: str) -> bytes:
    return (files(__name__) / filename).read_bytes()


@functools.cache
def stored() -> tuple[str, ...]:
    """The names of the models whose mesh is beside this file, sorted."""
    return tuple(sorted(entry.name.removesuffix('.glb') for entry in files(__name__).iterdir() if entry.name.endswith('.glb')))


def pending() -> tuple[str, ...]:
    """The models of :data:`ORGANICS` that are not stored, drawn as stand-ins."""
    have = set(stored())
    return tuple(name for name in ORGANICS if name not in have)


@functools.cache
def load_organic(name: str) -> Organic:
    """The stored model ``name``."""
    model = read_model(_read(name + '.glb'))
    if model.skin is None:
        raise ValueError('the model %s has no skin' % name)
    return Organic(name, model.levels, model.skin)


def organic_materials(names: Iterable[str] | None = None) -> list[Material]:
    """A material for each stored model's skin and for each tinted variant of one, and :data:`FAR`.

    ``names`` limits the list to those models, their variants and :data:`FAR`.
    """
    def skin(material: str, model: str, tint: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> Material:
        look = LOOKS[model]
        return Material(material, texture='organic_' + model, tint=tint, roughness=look.roughness, metallic=0.0, alpha=look.alpha,
                        emissive=look.emissive, double_sided=look.double_sided or look.alpha < 1.0)

    wanted = None if names is None else set(names)
    present = tuple(name for name in stored() if wanted is None or name in wanted)
    return ([skin('org_' + name, name) for name in present]
            + [skin(variant, model, tint) for variant, (model, tint) in VARIANTS.items() if model in present]
            + [Material(FAR, plain_roughness=0.7)])


def install_organics(textures: Path, names: Iterable[str] | None = None) -> None:
    """Write each stored model's skin into the texture folder ``textures``, where a material reads it; ``names`` limits it to those models."""
    textures = Path(textures)
    textures.mkdir(parents=True, exist_ok=True)
    wanted = None if names is None else set(names)
    for name in (n for n in stored() if wanted is None or n in wanted):
        skin = load_organic(name).skin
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
                  yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, anchor: str = 'base', material: str | None = None) -> None:
    """Set the model ``name`` into the frame at the level its detail asks for.

    Exactly one size is given, in metres: the model's ``height``, its ``width``, or the ``length`` of its largest dimension, each
    measured before it is turned. It is rolled about z, pitched about x and turned about y, in radians, and then set so that
    ``at`` is under the middle of it (``anchor='base'``), over the middle of it (``'top'``, for what hangs) or at its centre
    (``'centre'``). ``material`` names a tinted variant of the model's skin. A model of :data:`ORGANICS` that is not stored is drawn
    as its stand-in.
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
    chosen = material or 'org_' + name
    colours = np.ones((len(positions), 4))
    if level.colours is not None:
        colours[:, :3] = level.colours
        if material is not None:
            colours[:, :3] *= VARIANTS[material][1]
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

