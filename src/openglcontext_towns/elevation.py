"""A building's walls as pictures, for the medium and far builds to wear.

The medium build of a building is its walls and roof as a few quads. A wall wears a picture instead of repeated painted bays: the full build seen
square from the front, the back or a side, in the colours of its materials (a texture's colour map, the material's tint and the vertex colours
of the weathering), so the windows, shutters, timbers, balcony, door and sign are where the full build has them. A picture carries albedo only;
the engine lights the wall as it lights the full build.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from OpenGLContext import atomicfiles
from PIL import Image

from openglcontext_towns.materials import Material, MaterialLibrary

__all__ = ['PIXELS_PER_METRE', 'VIEWS', 'emissive_path', 'render_pictures', 'render_view', 'write_view']

#: How many pixels of the picture are a metre of wall, and the factor it is drawn larger by before it is reduced, which smooths the edges.
PIXELS_PER_METRE = 40
SUPERSAMPLE = 2
#: The walls a building is seen from: the front looks along -z at +z, the back the other way, and a side along -x or +x.
VIEWS = ('front', 'back', 'left', 'right')
#: A triangle faces the street when its normal points this far toward +z or more.
FACING = 0.05
#: A material gives off light in a picture when its brightest emissive channel is this much or more: the faint fill of a room seen through glass
#: stays with the colour picture, and only lit windows and lamps get a picture of light.
GLOW_MIN = 0.2


def _stored(linear: np.ndarray) -> np.ndarray:
    """Linear light in 0 to 1 as sRGB values in 0 to 1."""
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)


#: Triangles whose box on the canvas is no larger than this many pixels each way are drawn as one pixel at their middle, all together.
SMALL = 3
#: The most texels across a material's picture on the canvas, and the fewest.
TEXELS = (16, 512)


def _picture(material: Material, library: MaterialLibrary, scale: float) -> np.ndarray | None:
    """A material's colour map in linear light, reduced to about the size its tile covers on the canvas (``scale`` pixels a metre), or None for a
    material with no map."""
    if material.texture is None:
        return None
    path = library.colour_path(material)
    if not path.exists():
        return None
    key = (path, round(material.scale * scale))
    if key not in _PICTURES:
        size = int(np.clip(round(material.scale * scale), *TEXELS))
        with Image.open(path) as image:
            reduced = np.asarray(image.convert('RGB').resize((size, size), Image.Resampling.BOX), dtype='f4') / 255.0
        _PICTURES[key] = np.where(reduced <= 0.04045, reduced / 12.92, ((reduced + 0.055) / 1.055) ** 2.4).astype('f4')
    return _PICTURES[key]


_PICTURES: dict[tuple[Path, int], np.ndarray] = {}


def _seen(corners: np.ndarray, view: str, span: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For triangles ``corners`` (n, 3, 3), how far along the picture each corner is in metres, how near the viewer it is, and the normal's
    component toward the viewer, as seen from ``view`` of a building whose walls span ``span`` along the picture's axis (x for the front and the
    back, z for the sides)."""
    lo, hi = span
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    x, z = corners[:, :, 0], corners[:, :, 2]
    if view == 'front':
        return x - lo, z, normals[:, 2]
    if view == 'back':
        return hi - x, -z, -normals[:, 2]
    if view == 'right':
        return hi - z, x, normals[:, 0]
    return z - lo, -x, -normals[:, 0]


def render_view(arrays: Mapping[str, Mapping[str, Any]], library: MaterialLibrary, view: str, span: tuple[float, float], height: float) -> Image.Image:
    """The colour picture of :func:`render_pictures`."""
    return render_pictures(arrays, library, view, span, height)[0]


def render_pictures(arrays: Mapping[str, Mapping[str, Any]], library: MaterialLibrary, view: str, span: tuple[float, float],
                    height: float) -> tuple[Image.Image, Image.Image | None]:
    """The picture of a building seen from ``view`` (one of :data:`VIEWS`), ``span[1] - span[0]`` metres across and ``height`` up: ``arrays`` is a
    component's triangles by material (positions, texture coordinates, colours and indices), ``span`` the building's extent along x for the front
    and the back and along z for the sides. Each triangle that faces the viewer is drawn with its material's colour map sampled at its texture
    coordinates, times the material's tint and the colours of its vertices, the nearest on top. The second result is the picture of the light the
    emissive materials (lit windows) give off, black elsewhere, and None where no emissive triangle shows."""
    width = span[1] - span[0]
    scale = PIXELS_PER_METRE * SUPERSAMPLE
    cols, rows = max(1, round(width * scale)), max(1, round(height * scale))
    canvas = np.zeros((rows, cols, 3), dtype='f4')
    depth = np.full((rows, cols), -np.inf, dtype='f4')
    covered = np.zeros((rows, cols), dtype=bool)
    glow = np.zeros((rows, cols, 3), dtype='f4')
    small: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for name, part in arrays.items():
        material = library[name]
        tint = np.asarray(material.tint, dtype='f4')
        emission = np.asarray(material.emissive, dtype='f4') if max(material.emissive) >= GLOW_MIN else np.zeros(3, dtype='f4')
        picture = _picture(material, library, scale)
        positions = np.asarray(part['positions'], dtype='f8')
        triangles = np.asarray(part['indices']).reshape(-1, 3)
        corners = positions[triangles]                                                # (n, 3, 3)
        across, near, toward = _seen(corners, view, span)
        lengths = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        facing = np.nonzero(toward > FACING * np.maximum(lengths, 1e-12))[0]
        if not len(facing):
            continue
        uvs = np.asarray(part['uvs'], dtype='f8')[triangles]                          # (n, 3, 2)
        shade = np.asarray(part['colors'], dtype='f4')[triangles][..., :3].mean(axis=1) * tint
        px = across * scale
        py = (height - corners[:, :, 1]) * scale
        pz = near
        for k in facing:
            x0, x1 = int(np.floor(px[k].min())), int(np.ceil(px[k].max()))
            y0, y1 = int(np.floor(py[k].min())), int(np.ceil(py[k].max()))
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, cols - 1), min(y1, rows - 1)
            if x1 < x0 or y1 < y0:
                continue
            if x1 - x0 <= SMALL and y1 - y0 <= SMALL:
                cx, cy = float(px[k].mean()), float(py[k].mean())
                if 0 <= cx < cols and 0 <= cy < rows:
                    uv = uvs[k].mean(axis=0)
                    colour = shade[k] if picture is None else picture[int((uv[1] % 1.0) * len(picture)) % len(picture),
                                                                      int((uv[0] % 1.0) * picture.shape[1]) % picture.shape[1]] * shade[k]
                    small.append((np.array([int(cy), int(cx)]), np.array([float(pz[k].mean())]), colour, emission))
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            ax, ay, bx, by, cx_, cy_ = px[k, 0], py[k, 0], px[k, 1], py[k, 1], px[k, 2], py[k, 2]
            d = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_)
            if abs(d) < 1e-9:
                continue
            w0 = ((by - cy_) * (gx - cx_) + (cx_ - bx) * (gy - cy_)) / d
            w1 = ((cy_ - ay) * (gx - cx_) + (ax - cx_) * (gy - cy_)) / d
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            z = w0 * pz[k, 0] + w1 * pz[k, 1] + w2 * pz[k, 2]
            region = (slice(y0, y1 + 1), slice(x0, x1 + 1))
            nearer = inside & (z >= depth[region])
            if not nearer.any():
                continue
            if picture is None:
                colour = np.broadcast_to(shade[k], gx.shape + (3,))
            else:
                u = (w0 * uvs[k, 0, 0] + w1 * uvs[k, 1, 0] + w2 * uvs[k, 2, 0]) % 1.0
                v = (w0 * uvs[k, 0, 1] + w1 * uvs[k, 1, 1] + w2 * uvs[k, 2, 1]) % 1.0
                colour = picture[(v * picture.shape[0]).astype(int) % picture.shape[0], (u * picture.shape[1]).astype(int) % picture.shape[1]] * shade[k]
            canvas[region][nearer] = colour[nearer]
            glow[region][nearer] = emission
            depth[region][nearer] = z[nearer]
            covered[region] |= nearer
    if small:
        order = np.argsort([d[0] for _i, d, _c, _e in small])
        for index in order:
            (cell, z, colour, emission) = small[index]
            if z[0] >= depth[cell[0], cell[1]]:
                canvas[cell[0], cell[1]] = colour
                glow[cell[0], cell[1]] = emission
                depth[cell[0], cell[1]] = z[0]
                covered[cell[0], cell[1]] = True
    average = canvas[covered].mean(axis=0) if covered.any() else np.array([0.5, 0.5, 0.5], dtype='f4')
    canvas[~covered] = average
    stored = (_stored(canvas) * 255.0 + 0.5).astype('u1')
    size = (max(1, round(width * PIXELS_PER_METRE)), max(1, round(height * PIXELS_PER_METRE)))
    image = Image.fromarray(stored, 'RGB').resize(size, Image.Resampling.LANCZOS)
    if not glow.any():
        return image, None
    return image, Image.fromarray((_stored(glow) * 255.0 + 0.5).astype('u1'), 'RGB').resize(size, Image.Resampling.LANCZOS)


def write_view(path: Path, arrays: Mapping[str, Mapping[str, Any]], library: MaterialLibrary, view: str, span: tuple[float, float], height: float) -> None:
    """Write the picture of :func:`render_view` to ``path`` as a PNG, the whole file or none of it. Where lit windows show, the picture of their light
    is written beside it, ``<name>_diff.png`` having ``<name>_emi.png``; a stale one from an earlier picture of the same name is removed."""
    image, glow = render_pictures(arrays, library, view, span, height)
    with atomicfiles.staged_file(str(path)) as out:
        image.save(out, format='PNG')
    companion = emissive_path(path)
    if glow is None:
        companion.unlink(missing_ok=True)
        return
    with atomicfiles.staged_file(str(companion)) as out:
        glow.save(out, format='PNG')


def emissive_path(picture: Path) -> Path:
    """The picture of the light that goes with the colour picture ``picture``, which is named ``<name>_diff.png``."""
    return picture.with_name(picture.name.removesuffix('_diff.png') + '_emi.png')
