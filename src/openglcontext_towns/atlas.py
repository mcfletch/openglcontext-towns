"""The wall pictures of a tile packed into one picture.

A medium build gives each building a picture for each wall (:mod:`openglcontext_towns.elevation`), and a tile of thirty buildings would draw
a hundred primitives for them, one for each picture, which is more than the same tile built in full. :func:`atlas_pictures` lays the
pictures of a tile side by side in one image, moves each primitive's texture coordinates into the picture's place in it, and joins
those primitives into one that wears the image, so the walls of a tile cost one draw.

A picture's companion of light (``_emi.png``, the lit windows) is packed the same way into the atlas's own.

Each picture has a border of its own edge pixels around it, so a texture sample that reaches past the picture's edge, as bilinear
filtering and the first mip levels do, finds the same colour and not a neighbour's. The image is :data:`SIDES` pixels wide, the
smallest that holds the pictures; a tile whose pictures do not fit the largest has each reduced by the same factor until they do.
"""
from __future__ import annotations

import hashlib
from dataclasses import replace
from math import ceil
from pathlib import Path

import numpy as np
from opengl_extrusions import Mesh, Primitive
from OpenGLContext import atomicfiles
from PIL import Image

from openglcontext_towns.elevation import VIEWS, emissive_path
from openglcontext_towns.materials import Material, MaterialLibrary

__all__ = ['atlas_pictures', 'PICTURE_PREFIXES', 'SIDES', 'GUTTER']

#: The materials of wall pictures begin with the view they show.
PICTURE_PREFIXES = tuple('%s_' % view for view in VIEWS)
#: The widths of an atlas in pixels, the least first; its height is what the pictures use.
SIDES = (1024, 2048, 4096)
#: The pixels of a picture's own edge repeated round it in the atlas.
GUTTER = 4
#: The factors the pictures are reduced by, in turn, until a tile's fit the largest atlas.
REDUCTIONS = (1.0, 0.75, 0.5, 0.35, 0.25, 0.18, 0.12)
_ATTRIBUTES = ('POSITION', 'NORMAL', 'TEXCOORD_0', 'TANGENT', 'COLOR_0')


def _shelves(sizes: list[tuple[int, int]], side: int) -> tuple[list[tuple[int, int]], int] | None:
    """Where each rectangle of ``sizes`` (width, height) goes in rows across ``side`` pixels, tallest first, and the height the rows use; None
    where they use more than ``side``."""
    places: list[tuple[int, int]] = [(0, 0)] * len(sizes)
    x = y = shelf = 0
    for k in sorted(range(len(sizes)), key=lambda k: -sizes[k][1]):
        w, h = sizes[k]
        if w > side:
            return None
        if x + w > side:
            x, y, shelf = 0, y + shelf, 0
        places[k] = (x, y)
        x += w
        shelf = max(shelf, h)
    return (places, y + shelf) if y + shelf <= side else None


def _path(library: MaterialLibrary, name: str) -> Path | None:
    """The colour map of the material ``name``, or None where it has none."""
    if name not in library or library[name].texture is None:
        return None
    path = library.colour_path(library[name])
    return path if path.exists() else None


def atlas_pictures(mesh: Mesh, library: MaterialLibrary, prefixes: tuple[str, ...] = PICTURE_PREFIXES) -> Mesh:
    """``mesh`` with the primitives whose material begins with one of ``prefixes`` and has a picture joined into one, wearing an atlas of those pictures.

    The atlas is written to the library's texture directory under a name made from its content, and registered as a material of the library.
    A mesh with fewer than two such materials is returned as it is.
    """
    pictured = [p for p in mesh.primitives if p.extras['material'].startswith(prefixes) and _path(library, p.extras['material']) is not None]
    names = sorted({p.extras['material'] for p in pictured})
    if len(names) < 2:
        return mesh
    images: dict[str, Image.Image] = {}
    lights: dict[str, Path] = {}
    for name in names:
        path = _path(library, name)
        assert path is not None
        with Image.open(path) as image:
            images[name] = image.convert('RGBA')
        if emissive_path(path).is_file():
            lights[name] = emissive_path(path)
    for factor in REDUCTIONS:
        sizes = {n: (max(1, ceil(im.width * factor)), max(1, ceil(im.height * factor))) for n, im in images.items()}
        padded = [(w + 2 * GUTTER, h + 2 * GUTTER) for w, h in sizes.values()]
        fitted = next(((side, packed) for side in SIDES if (packed := _shelves(padded, side)) is not None), None)
        if fitted is not None:
            break
    else:
        return mesh
    side, (places, used) = fitted
    height = ceil(used / 64) * 64
    atlas = np.zeros((height, side, 4), dtype='u1')
    glow = np.zeros((height, side, 4), dtype='u1')
    glowing = False
    where: dict[str, tuple[int, int, int, int]] = {}
    for (name, image), (x, y) in zip(images.items(), places, strict=True):
        w, h = sizes[name]
        shown = image if (w, h) == image.size else image.resize((w, h), Image.Resampling.BOX)
        atlas[y:y + h + 2 * GUTTER, x:x + w + 2 * GUTTER] = np.pad(np.asarray(shown), ((GUTTER, GUTTER), (GUTTER, GUTTER), (0, 0)), mode='edge')
        where[name] = (x + GUTTER, y + GUTTER, w, h)
        if name in lights:
            with Image.open(lights[name]) as lit:
                shown = lit.convert('RGBA').resize((w, h), Image.Resampling.BOX)
            glow[y:y + h + 2 * GUTTER, x:x + w + 2 * GUTTER] = np.pad(np.asarray(shown), ((GUTTER, GUTTER), (GUTTER, GUTTER), (0, 0)), mode='edge')
            glowing = True
    tag = 'atlas_' + hashlib.sha1(atlas.tobytes() + (glow.tobytes() if glowing else b'')).hexdigest()[:20]
    target = library.textures / ('%s_diff.png' % tag)
    if not target.exists():
        for image, path in ((atlas, target), *(((glow, emissive_path(target)),) if glowing else ())):
            with atomicfiles.staged_file(str(path)) as out:
                Image.fromarray(image, 'RGBA').save(out, format='PNG', compress_level=1)
    if tag not in library:
        library.add(Material(tag, texture=tag, scale=1.0, metallic=0.0, roughness=0.9))
    joined: dict[str, list[np.ndarray]] = {k: [] for k in _ATTRIBUTES}
    indices: list[np.ndarray] = []
    count = 0
    for primitive in pictured:
        x, y, w, h = where[primitive.extras['material']]
        n = len(primitive.positions)
        uv = np.clip(primitive.attributes['TEXCOORD_0'], 0.0, 1.0)
        joined['TEXCOORD_0'].append(np.stack([(x + uv[:, 0] * w) / side, (y + uv[:, 1] * h) / height], axis=1).astype('f4'))
        for k in ('POSITION', 'NORMAL', 'TANGENT'):
            joined[k].append(primitive.attributes[k])
        joined['COLOR_0'].append(primitive.attributes['COLOR_0'] if 'COLOR_0' in primitive.attributes else np.ones((n, 4), dtype='f4'))
        indices.append((primitive.indices if primitive.indices is not None else np.arange(n)).astype('u4') + np.uint32(count))
        count += n
    kept = [p for p in mesh.primitives if not any(p is q for q in pictured)]
    kept.append(Primitive({k: np.concatenate(v) for k, v in joined.items()}, np.concatenate(indices), material=len(kept), extras={'material': tag}))
    materials = [{'name': p.extras['material']} for p in kept]
    kept = [replace(p, material=k) if hasattr(p, '__dataclass_fields__') else p for k, p in enumerate(kept)]
    return Mesh(kept, mesh.name, materials)
