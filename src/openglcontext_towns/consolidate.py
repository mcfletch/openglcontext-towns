"""Fewer, larger primitives: materials that differ only in tint are drawn as one, the tint carried in the vertex colours.

The engine pays for each primitive a viewer draws, in matrices, state changes and a draw call, whatever its size, and a tile of
the town uses several dozen materials of which most are one texture in another colour: eight plaster tones, four oaks, the roof
tiles in three reds. :func:`consolidate` joins all primitives that have one texture, one set of surface factors and one kind of
edge into a single primitive whose vertex colours are the vertex colours it had times the tint of the material it came from. A
material whose colour map has a glow picture beside it (``<name>_emi.png``) is joined only with materials of that same map, which
the joined material keeps.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from opengl_extrusions import Mesh, Primitive
from PIL import Image

from openglcontext_towns.elevation import emissive_path
from openglcontext_towns.materials import Material, MaterialLibrary

__all__ = ['consolidate', 'merge_key']


#: Materials drawn as another that looks near enough: the stones and the weathered oak, whose own pictures a tile would pay a draw for.
SIMILAR = {'stone_step': 'stone_granite', 'stone_rubble': 'stone_granite', 'stone_warm': 'stone_granite', 'oak_weathered': 'oak_mid',
           'plaster_damaged': 'plaster_worn', 'cobble_grey': 'cobble_warm', 'flagstone': 'stone_dark'}


def _roughness(m: Material) -> float:
    """A plain material's roughness, in steps of a quarter, so the matte ones are one."""
    return round(m.plain_roughness * 4) / 4 if m.texture is None else round(m.roughness, 2)


def merge_key(m: Material) -> tuple[Any, ...]:
    """What two materials must share to be drawn as one: the picture, the surface factors and the kind of edge.

    The tint and the graded colour map are not in it (the tint goes to the vertex colours), nor are the scale and grain, which went into
    the UVs when the mesh was built, or whether a surface is two-sided: a group of both is drawn two-sided.
    """
    return (m.texture, _roughness(m), round(m.metallic, 2) if m.texture else 0.0, m.mask, m.alpha, m.emissive, m.emissive_strength,
            round(m.plain_metallic, 1))


_MEANS: dict[Path, np.ndarray] = {}


def _mean_colour(path: Path) -> np.ndarray:
    """The average colour of a picture, from a 16 by 16 reduction."""
    if path not in _MEANS:
        with Image.open(path) as image:
            small = image.convert('RGB').resize((16, 16), Image.Resampling.BOX)
        _MEANS[path] = np.asarray(small, dtype='f8').reshape(-1, 3).mean(axis=0) / 255.0
    return _MEANS[path]


def effective_tint(m: Material, library: MaterialLibrary) -> tuple[float, float, float]:
    """The tint of ``m`` with the grade of its own colour map folded in: the map's mean colour over its texture's, times the tint."""
    if not m.diffuse or not m.texture:
        return m.tint
    graded, base = library.colour_path(m), library.colour_path(replace(m, diffuse=None))
    if not graded.exists() or not base.exists() or graded == base:
        return m.tint
    ratio = np.clip(_mean_colour(graded) / np.maximum(_mean_colour(base), 1e-3), 0.0, 2.0)
    tint = np.asarray(m.tint) * ratio
    return (float(tint[0]), float(tint[1]), float(tint[2]))


def _glow_map(m: Material, library: MaterialLibrary) -> str | None:
    """The name of ``m``'s colour map where a glow picture goes with it, else None."""
    if m.texture is None or not emissive_path(library.colour_path(m)).exists():
        return None
    return m.diffuse or m.texture


def _tint_on(m: Material, base: Material, library: MaterialLibrary) -> tuple[float, float, float]:
    """The colour that makes ``base``'s surface look like ``m``: ``m``'s own tint with its colour map's grade, over ``base``'s grade."""
    own = effective_tint(m, library)
    if m.texture is None or base.texture is None or m.texture == base.texture:
        return own
    mine, theirs = library.colour_path(replace(m, diffuse=None)), library.colour_path(replace(base, diffuse=None))
    if not mine.exists() or not theirs.exists():
        return own
    ratio = np.clip(_mean_colour(mine) / np.maximum(_mean_colour(theirs), 1e-3), 0.0, 2.0)
    out = np.asarray(own) * ratio
    return (float(out[0]), float(out[1]), float(out[2]))


def consolidate(mesh: Mesh, library: MaterialLibrary) -> Mesh:
    """``mesh`` with its primitives joined wherever their materials differ only in tint.

    The joined primitives are named for the first material of each group in the library, under a name made from it, with the tint
    removed from the material and put into the vertex colours; a group with a two-sided surface in it is two-sided.
    """
    groups: dict[tuple[Any, ...], list[Primitive]] = {}
    names: dict[tuple[Any, ...], str] = {}
    two_sided: dict[tuple[Any, ...], bool] = {}
    for primitive in mesh.primitives:
        name = primitive.extras['material']
        material = library[SIMILAR.get(name, name)] if SIMILAR.get(name, name) in library else library[name]
        key = (*merge_key(material), _glow_map(material, library))
        groups.setdefault(key, []).append(primitive)
        names.setdefault(key, material.name)
        two_sided[key] = two_sided.get(key, False) or material.double_sided
    merged: list[Primitive] = []
    materials: list[dict[str, str]] = []
    for index, (key, primitives) in enumerate(groups.items()):
        first = library[names[key]]
        glow = key[-1]
        name = 'joined:' + first.name + (':two-sided' if two_sided[key] else '')
        if name not in library:
            library.add(replace(first, name=name, tint=(1.0, 1.0, 1.0), diffuse=glow, double_sided=two_sided[key]))
        parts: dict[str, list[np.ndarray]] = {k: [] for k in ('POSITION', 'NORMAL', 'TEXCOORD_0', 'TANGENT', 'COLOR_0')}
        indices: list[np.ndarray] = []
        count = 0
        for p in primitives:
            source = library[p.extras['material']]
            tint = np.array([*(source.tint if glow else _tint_on(source, first, library)), 1.0], dtype='f4')
            colours = p.attributes['COLOR_0'] if 'COLOR_0' in p.attributes else np.ones((len(p.positions), 4), dtype='f4')
            parts['COLOR_0'].append((colours * tint).astype('f4'))
            for k in ('POSITION', 'NORMAL', 'TEXCOORD_0', 'TANGENT'):
                parts[k].append(p.attributes[k])
            indices.append((p.indices if p.indices is not None else np.arange(len(p.positions))).astype('u4') + np.uint32(count))
            count += len(p.positions)
        merged.append(Primitive({k: np.concatenate(v) for k, v in parts.items()}, np.concatenate(indices), material=index, extras={'material': name}))
        materials.append({'name': name})
    return Mesh(merged, mesh.name, materials)
