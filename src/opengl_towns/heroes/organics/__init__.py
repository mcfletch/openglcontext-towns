"""The shop's living things, and the things that were: stored meshes with painted skins, placed into a furnishing.

Each model is ``<name>.npz`` beside this file, three levels of detail, and ``<name>.jpg``, the skin of the finest; they are made by
``tools/organics/make.py``. A stored model stands on y = 0, centred on x and z, facing +z, with its largest dimension 1.
:func:`stored` names the models present, and :func:`place_organic` sizes one, turns it and sets it into a
:class:`~opengl_towns.frame.Frame`.

The finest level wears the model's own skin, the material ``org_<name>``. The coarser levels carry their colour in the vertices and
share the one material :data:`FAR`, so a distant shelf of specimens is a single draw.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from importlib.resources import files
from io import BytesIO
from pathlib import Path

import numpy as np
from opengl_extrusions import Primitive
from OpenGLContext.atomicfiles import staged_file

from opengl_towns.frame import Frame
from opengl_towns.materials import Material
from opengl_towns.meshbuilder import Vec

__all__ = ['FAR', 'LOOKS', 'VARIANTS', 'Look', 'Level', 'Organic', 'stored', 'load_organic', 'organic_materials', 'install_organics',
           'place_organic']

#: The material of every coarse level.
FAR = 'org_far'


@dataclass(frozen=True)
class Look:
    """How a model's surface takes the light."""

    roughness: float = 0.7
    alpha: float = 1.0
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)


_WET = Look(0.42)
_SKIN = Look(0.55)
_FUR = Look(0.85)
_DRY = Look(0.8)
_BONE = Look(0.65)

#: How each model's surface looks, for every model ``tools/organics/subjects.py`` describes.
LOOKS: dict[str, Look] = {
    'imp': _SKIN, 'rat': _FUR, 'rat_up': _FUR, 'raven': Look(0.5), 'toad': _WET, 'snake': Look(0.4), 'spider': _FUR, 'eyeball_walker': Look(0.3),
    'eyeball': Look(0.2), 'bat': _FUR, 'bat_dried': _DRY, 'bat_wings': _DRY, 'jellyfish': Look(0.2, alpha=0.78, emissive=(0.05, 0.2, 0.17)),
    'tentacles': Look(0.3), 'owl': _FUR, 'skull': _BONE, 'skeleton': _BONE, 'fish_dried': Look(0.6), 'lizard_dried': _DRY, 'herbs': Look(0.92),
    'lavender': Look(0.92), 'chillies': Look(0.55), 'garlic': Look(0.75), 'mandrake': _DRY, 'frog_dried': _DRY, 'newt': _WET,
    'shrunken_head': _DRY, 'hand': _SKIN, 'pale_thing': _WET, 'apple': Look(0.4), 'loaf': Look(0.9), 'bone': _BONE, 'fang': Look(0.4),
    'root_claw': Look(0.7), 'mask': Look(0.25), 'feathers': Look(0.5), 'quills': Look(0.6), 'horn': Look(0.4), 'teeth_dish': Look(0.5),
}

#: Materials that draw a model's skin in another tint: name to (model, tint).
VARIANTS: dict[str, tuple[str, tuple[float, float, float]]] = {
    'org_spider_dried': ('spider', (0.75, 0.6, 0.45)),
    'org_toad_pale': ('toad', (1.0, 0.95, 0.75)),
    'org_apple_rotten': ('apple', (0.3, 0.22, 0.16)),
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
    return (files(__name__) / filename).read_bytes()


@functools.cache
def stored() -> tuple[str, ...]:
    """The names of the models whose mesh is beside this file, sorted."""
    return tuple(sorted(entry.name.removesuffix('.npz') for entry in files(__name__).iterdir() if entry.name.endswith('.npz')))


@functools.cache
def load_organic(name: str) -> Organic:
    """The stored model ``name``."""
    with np.load(BytesIO(_read(name + '.npz'))) as arrays:
        levels = tuple(Level(arrays['positions%d' % k], arrays['normals%d' % k], arrays['triangles%d' % k],
                             arrays.get('uvs%d' % k), arrays.get('colours%d' % k)) for k in range(3))
    return Organic(name, levels)


def organic_materials() -> list[Material]:
    """A material for each stored model's skin and for each tinted variant of one, and :data:`FAR`."""
    def skin(material: str, model: str, tint: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> Material:
        look = LOOKS[model]
        return Material(material, texture='organic_' + model, tint=tint, roughness=look.roughness, metallic=0.0, alpha=look.alpha,
                        emissive=look.emissive, double_sided=look.alpha < 1.0)

    present = stored()
    return ([skin('org_' + name, name) for name in present]
            + [skin(variant, model, tint) for variant, (model, tint) in VARIANTS.items() if model in present]
            + [Material(FAR, plain_roughness=0.7)])


def install_organics(textures: Path) -> None:
    """Write each stored model's skin into the texture folder ``textures``, where a material reads it."""
    textures = Path(textures)
    textures.mkdir(parents=True, exist_ok=True)
    for name in stored():
        skin = _read(name + '.jpg')
        path = textures / ('organic_%s_diff.jpg' % name)
        if not path.exists() or path.read_bytes() != skin:
            with staged_file(str(path)) as stream:
                stream.write(skin)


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
    (``'centre'``). ``material`` names a tinted variant of the model's skin.
    """
    sizes = [value for value in (height, width, length) if value is not None]
    if len(sizes) != 1 or not sizes[0] > 0.0:
        raise ValueError('give one size above zero: height, width or length, not %r' % ((height, width, length),))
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
    elif anchor != 'centre':
        raise ValueError("anchor is 'base', 'top' or 'centre', not %r" % (anchor,))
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
