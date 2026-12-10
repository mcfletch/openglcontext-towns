"""Shared drawing tools for the hero artwork: wrap-around noise, Voronoi cells, height-to-normal, curves and texture sets.

Every picture is made from float fields in 0 to 1 (colour) and an arbitrary height field.
:func:`write_picture` turns a :class:`Picture` into the files of one texture set.
"""
from __future__ import annotations

import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

__all__ = ['Picture', 'Painter', 'seeded', 'fbm', 'streaks', 'blur', 'smoothstep', 'ramp', 'mix', 'weighted_voronoi',
           'normal_from_height', 'cavity', 'write_picture', 'Sketch', 'curve', 'ribbon_polygon', 'scatter_sites',
           'rune_strokes', 'wrap_lines']

Array = np.ndarray


@dataclass
class Picture:
    """The fields of one texture set. Colour, ambient occlusion, roughness and metal are 0 to 1."""

    #: ``(size, size, 3)`` sRGB colour.
    colour: Array
    #: ``(size, size)`` height; the normal map is its slope.
    height: Array
    #: Tangent of the tilt the steepest 5 percent of the picture gives the normal map.
    strength: float = 1.0
    ao: Array | float = 1.0
    roughness: Array | float = 0.8
    metallic: Array | float = 0.0
    #: ``(size, size, 3)`` light the picture gives off, or ``None``.
    emissive: Array | None = None
    #: Whether the picture repeats, so slopes are taken around the edges.
    wrap: bool = True
    #: ``(size, size)`` opacity 0 to 1 of a picture with openings in it (a cut-out, or a blend), or ``None`` for an opaque one.
    alpha: Array | None = None


#: Draws one picture at ``size`` pixels square.
Painter = Callable[[int], Picture]


def seeded(name: str) -> np.random.Generator:
    """A generator whose stream depends only on ``name``."""
    return np.random.default_rng(zlib.crc32(name.encode()))


# ---------------------------------------------------------------- fields


def _frequencies(shape: tuple[int, int]) -> tuple[Array, Array]:
    ky = np.fft.fftfreq(shape[0])[:, None] * shape[0]
    kx = np.fft.rfftfreq(shape[1])[None, :] * shape[1]
    return ky, kx


def _spectral(shape: tuple[int, int], rng: np.random.Generator, gain: Callable[[Array, Array], Array]) -> Array:
    white = rng.standard_normal(shape).astype('f4')
    spectrum = np.fft.rfft2(white)
    ky, kx = _frequencies(shape)
    field = np.fft.irfft2(spectrum * gain(ky, kx), s=shape).astype('f4')
    field -= field.mean()
    deviation = field.std()
    return field / deviation if deviation > 0 else field


def fbm(size: int | tuple[int, int], rng: np.random.Generator, low: float = 2.0, high: float | None = None,
        slope: float = 1.0) -> Array:
    """Wrap-around fractal noise of zero mean and unit deviation.

    ``low`` and ``high`` are cycles across the picture; amplitude falls as ``1 / cycles ** slope`` between them.
    """
    shape = (size, size) if isinstance(size, int) else size
    top = high if high is not None else min(shape) / 2.0

    def gain(ky: Array, kx: Array) -> Array:
        k = np.sqrt(kx * kx + ky * ky)
        shaped = np.maximum(k, low) ** -slope
        return np.where(k <= top, shaped, 0.0).astype('f4') * (k > 0)

    return _spectral(shape, rng, gain)


def streaks(size: int | tuple[int, int], rng: np.random.Generator, across: float, along: float,
            axis: str = 'y') -> Array:
    """Wrap-around noise in streaks: ``across`` cycles over the picture at right angles to them and ``along`` cycles
    in their own direction (Gaussian cut-offs). ``axis`` is the direction the streaks run, ``'y'`` or ``'x'``."""
    shape = (size, size) if isinstance(size, int) else size

    def gain(ky: Array, kx: Array) -> Array:
        return np.exp(-((kx / across) ** 2 + (ky / along) ** 2)).astype('f4') * ((kx > 0) | (ky > 0))

    field = _spectral(shape, rng, gain)
    return field if axis == 'y' else field.T.copy()


def _fast_length(n: int) -> int:
    """The smallest length of at least ``n`` whose only prime factors are 2, 3 and 5, which FFTs handle quickly."""
    while True:
        m = n
        for prime in (2, 3, 5):
            while m % prime == 0:
                m //= prime
        if m == 1:
            return n
        n += 1


def blur(field: Array, sigma: float, wrap: bool = True) -> Array:
    """Gaussian blur of a 2D or 3D field by ``sigma`` pixels; edges wrap or repeat their last row."""
    if sigma <= 0:
        return field
    if field.ndim == 3:
        return np.stack([blur(field[..., i], sigma, wrap) for i in range(field.shape[2])], axis=2)
    if wrap:
        work = field.astype('f4')
        pad = 0
        shape = work.shape
    else:
        pad = int(sigma * 3) + 1
        work = np.pad(field.astype('f4'), pad, mode='edge')
        shape = (_fast_length(work.shape[0]), _fast_length(work.shape[1]))
    ky, kx = _frequencies(shape)
    kernel = np.exp(-2.0 * (np.pi * sigma) ** 2 * ((kx / shape[1]) ** 2 + (ky / shape[0]) ** 2)).astype('f4')
    out = np.fft.irfft2(np.fft.rfft2(work, s=shape) * kernel, s=shape).astype('f4')
    if not pad:
        return out
    return out[pad:pad + field.shape[0], pad:pad + field.shape[1]]


def smoothstep(low: Array | float, high: Array | float, value: Array) -> Array:
    """0 below ``low``, 1 above ``high``, smooth between."""
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(a: Array | float, b: Array | float, t: Array | float) -> Array:
    """``a`` where ``t`` is 0 and ``b`` where it is 1."""
    return np.asarray(a + (b - a) * t)


def ramp(t: Array, stops: Sequence[tuple[float, Sequence[float]]]) -> Array:
    """Colour at ``t`` along ``stops`` of ``(position, (r, g, b))`` with channels 0 to 255; returns 0 to 1."""
    positions = np.array([s[0] for s in stops], dtype='f4')
    colours = np.array([s[1] for s in stops], dtype='f4') / 255.0
    flat = np.clip(t, positions[0], positions[-1]).ravel()
    out = np.stack([np.interp(flat, positions, colours[:, i]) for i in range(3)], axis=1)
    return out.reshape(t.shape + (3,)).astype('f4')


def scatter_sites(rng: np.random.Generator, radii: Sequence[float], *, gap: float = 0.9, tries: int = 40) -> Array:
    """Place discs of the given radii (unit square, wrapping) without overlap; returns rows of ``x, y, r``.

    Radii are placed largest first; a disc that finds no room after ``tries`` attempts is dropped.
    """
    placed = np.zeros((0, 3), dtype='f8')
    for r in sorted(radii, reverse=True):
        for _ in range(tries):
            p = rng.random(2)
            if len(placed):
                d = np.abs(placed[:, :2] - p)
                d = np.minimum(d, 1.0 - d)
                if np.any(np.hypot(d[:, 0], d[:, 1]) < (placed[:, 2] + r) * gap):
                    continue
            placed = np.vstack([placed, [p[0], p[1], r]])
            break
    return placed


def weighted_voronoi(size: int, sites: Array, *, buckets: int = 8) -> tuple[Array, Array, Array]:
    """Additively weighted Voronoi cells on a wrapping square.

    ``sites`` holds ``x, y, weight`` rows in the unit square. Returns the index of the nearest site by
    ``distance - weight`` for every pixel, and the distance in pixels from that pixel to the cell's edge
    and from the pixel to its site's rim (``distance - weight``).
    """
    while size % buckets:
        buckets -= 1
    per = size // buckets
    bucket_of = np.floor(sites[:, :2] * buckets).astype(int) % buckets
    cells: dict[tuple[int, int], list[int]] = {}
    for i, (bx, by) in enumerate(bucket_of):
        cells.setdefault((int(bx), int(by)), []).append(i)
    ident = np.zeros((size, size), dtype='i4')
    edge = np.zeros((size, size), dtype='f4')
    rim = np.zeros((size, size), dtype='f4')
    py, px = np.mgrid[0:per, 0:per].astype('f4')
    px = (px + 0.5).ravel()
    py = (py + 0.5).ravel()
    for by in range(buckets):
        for bx in range(buckets):
            near: list[int] = []
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    near.extend(cells.get(((bx + ox) % buckets, (by + oy) % buckets), []))
            idx = np.array(sorted(set(near)), dtype=int)
            sx, sy, sw = sites[idx, 0] * size, sites[idx, 1] * size, sites[idx, 2] * size
            gx = px + bx * per
            gy = py + by * per
            dx = np.abs(gx[:, None] - sx[None, :])
            dy = np.abs(gy[:, None] - sy[None, :])
            dx = np.minimum(dx, size - dx)
            dy = np.minimum(dy, size - dy)
            weighted = np.hypot(dx, dy) - sw[None, :]
            order = np.argpartition(weighted, 1, axis=1)[:, :2]
            first = np.take_along_axis(weighted, order, axis=1)
            swap = first[:, 0] > first[:, 1]
            first[swap] = first[swap][:, ::-1]
            order[swap] = order[swap][:, ::-1]
            block = (slice(by * per, (by + 1) * per), slice(bx * per, (bx + 1) * per))
            ident[block] = idx[order[:, 0]].reshape(per, per)
            edge[block] = ((first[:, 1] - first[:, 0]) / 2.0).reshape(per, per)
            rim[block] = first[:, 0].reshape(per, per)
    return ident, edge, rim


def cavity(height: Array, radius: float, amount: float, wrap: bool = True) -> Array:
    """Ambient occlusion from height: 1 on level ground, lower where the surface sits below its surroundings."""
    return np.clip(1.0 - amount * (blur(height, radius, wrap) - height), 0.0, 1.0)


def normal_from_height(height: Array, strength: float, wrap: bool = True) -> Array:
    """OpenGL-convention normals (green up) as 0 to 255 bytes from a height field.

    ``strength`` is the slope, as a tangent, that the steepest 5 percent of the picture reaches; the rest is scaled with
    it, so the same value reads alike at any picture size.
    """
    h = height.astype('f4')
    if wrap:
        gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5
        gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5
    else:
        gy, gx = np.gradient(h)
    reference = float(np.percentile(np.hypot(gx, gy)[::2, ::2], 95))
    scale = strength / reference if reference > 1e-12 else 0.0
    normal = np.stack([-gx * scale, gy * scale, np.ones_like(gx)], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    return np.clip((normal * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype('u1')


def _bytes(field: Array) -> Array:
    return np.clip(field * 255.0 + 0.5, 0, 255).astype('u1')


def write_picture(directory: Path, name: str, picture: Picture) -> None:
    """Write ``<name>_diff.png`` (with an alpha channel where the picture has openings), ``_nor_gl.jpg``, ``_arm.jpg`` and, if the picture glows, ``_emi.png``."""
    directory = Path(directory)
    colour = _bytes(picture.colour)
    if picture.alpha is not None:
        colour = np.concatenate([colour, _bytes(picture.alpha)[..., None]], axis=2)
    Image.fromarray(colour).save(directory / ('%s_diff.png' % name))
    size = picture.height.shape
    normal = normal_from_height(picture.height, picture.strength, picture.wrap)
    Image.fromarray(normal).save(directory / ('%s_nor_gl.jpg' % name), quality=92, subsampling=0)
    arm = np.stack([np.broadcast_to(np.asarray(channel, dtype='f4'), size)
                    for channel in (picture.ao, picture.roughness, picture.metallic)], axis=2)
    Image.fromarray(_bytes(arm)).save(directory / ('%s_arm.jpg' % name), quality=92, subsampling=0)
    if picture.emissive is not None:
        Image.fromarray(_bytes(picture.emissive)).save(directory / ('%s_emi.png' % name))


# ---------------------------------------------------------------- curves and sketches


def curve(points: Sequence[tuple[float, float]], closed: bool = False, per: int = 10) -> Array:
    """Catmull-Rom spline through ``points``, ``per`` samples to each span; returns ``(n, 2)``."""
    p = np.asarray(points, dtype='f8')
    n = len(p)
    if n < 3:
        return p
    ext = np.vstack([p[-1], p, p[0], p[1]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    spans = n if closed else n - 1
    t = np.linspace(0, 1, per, endpoint=False)[:, None]
    out = []
    for i in range(spans):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    if not closed:
        out.append(p[-1:])
    return np.vstack(out)


def ribbon_polygon(points: Sequence[tuple[float, float]], widths: Sequence[float], per: int = 10) -> Array:
    """The outline of a smooth stroke through ``points`` whose full width at each point is ``widths``."""
    line = curve(points, per=per)
    along = np.linspace(0, len(points) - 1, len(line))
    width = np.interp(along, np.arange(len(points)), widths)
    tangent = np.gradient(line, axis=0)
    length = np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent = tangent / np.maximum(length, 1e-9)
    side = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1) * (width / 2.0)[:, None]
    left = line + side
    right = line - side
    return np.vstack([left, right[::-1]])


class Sketch:
    """A set of antialiased masks drawn in picture units (picture height is 1) at ``supersample`` times the size.

    ``width`` and ``height`` are the picture's pixels; ``aspect`` is width over height in picture units.
    """

    def __init__(self, height: int, aspect: float = 1.0, supersample: int = 2) -> None:
        self.height = height
        self.width = max(1, round(height * aspect))
        self.ss = supersample
        self.aspect = aspect

    def mask(self) -> Image.Image:
        """A new empty mask."""
        return Image.new('L', (self.width * self.ss, self.height * self.ss), 0)

    def _px(self, points: Array | Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        scale = self.height * self.ss
        return [(float(x) * scale, float(y) * scale) for x, y in points]

    def polygon(self, mask: Image.Image, points: Sequence[tuple[float, float]], value: int = 255, smooth: bool = True,
                per: int = 8) -> None:
        """Fill the closed outline through ``points`` (a smooth curve unless ``smooth`` is false)."""
        outline = curve(points, closed=True, per=per) if smooth else np.asarray(points)
        ImageDraw.Draw(mask).polygon(self._px(outline), fill=value)

    def ribbon(self, mask: Image.Image, points: Sequence[tuple[float, float]], widths: Sequence[float] | float,
               value: int = 255) -> None:
        """Fill a stroke through ``points`` with round ends, ``widths`` in picture units (one value or one per point)."""
        w = [widths] * len(points) if isinstance(widths, (int, float)) else list(widths)
        draw = ImageDraw.Draw(mask)
        draw.polygon(self._px(ribbon_polygon(points, w)), fill=value)
        scale = self.height * self.ss
        for (x, y), width in ((points[0], w[0]), (points[-1], w[-1])):
            r = width * scale / 2.0
            draw.ellipse([x * scale - r, y * scale - r, x * scale + r, y * scale + r], fill=value)

    def line(self, mask: Image.Image, points: Sequence[tuple[float, float]], width: float, value: int = 255) -> None:
        """A polyline of constant ``width`` through the points as given, without smoothing."""
        scale = self.height * self.ss
        pts = self._px(points)
        draw = ImageDraw.Draw(mask)
        draw.line(pts, fill=value, width=max(1, round(width * scale)), joint='curve')
        r = max(0.5, width * scale / 2.0)
        for x, y in (pts[0], pts[-1]):
            draw.ellipse([x - r, y - r, x + r, y + r], fill=value)

    def ellipse(self, mask: Image.Image, centre: tuple[float, float], rx: float, ry: float, value: int = 255) -> None:
        """Fill an ellipse."""
        scale = self.height * self.ss
        cx, cy = centre[0] * scale, centre[1] * scale
        ImageDraw.Draw(mask).ellipse([cx - rx * scale, cy - ry * scale, cx + rx * scale, cy + ry * scale], fill=value)

    def field(self, mask: Image.Image, soften: float = 0.0) -> Array:
        """The mask at the picture's size, 0 to 1, optionally softened by ``soften`` pixels."""
        small = mask.resize((self.width, self.height), Image.Resampling.BOX)
        if soften > 0:
            small = small.filter(ImageFilter.GaussianBlur(soften))
        return np.asarray(small, dtype='f4') / 255.0


def wrap_lines(size: int, lines: Sequence[Sequence[tuple[float, float]]], width: float, value: int = 255) -> Array:
    """A wrap-around mask (0 to 1) of polylines given in pixels, each drawn again where it crosses an edge."""
    image = Image.new('L', (size, size), 0)
    draw = ImageDraw.Draw(image)
    for points in lines:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        for oy in (-size, 0, size):
            for ox in (-size, 0, size):
                if max(xs) + ox < -width or min(xs) + ox > size + width or max(ys) + oy < -width or min(ys) + oy > size + width:
                    continue
                draw.line([(x + ox, y + oy) for x, y in points], fill=value, width=max(1, round(width)))
    return np.asarray(image, dtype='f4') / 255.0


_RUNES: tuple[tuple[tuple[tuple[float, float], ...], ...], ...] = (
    (((0.2, 0.0), (0.2, 1.0)), ((0.2, 0.3), (0.8, 0.0)), ((0.2, 0.6), (0.8, 0.3))),
    (((0.2, 0.0), (0.2, 1.0)), ((0.2, 0.0), (0.8, 0.3), (0.2, 0.55))),
    (((0.2, 0.0), (0.2, 1.0)), ((0.2, 0.0), (0.8, 0.25), (0.8, 0.45), (0.2, 0.7))),
    (((0.2, 0.0), (0.2, 1.0)), ((0.2, 0.2), (0.8, 0.5), (0.2, 0.8))),
    (((0.5, 0.0), (0.5, 1.0)), ((0.1, 0.35), (0.5, 0.6), (0.9, 0.35))),
    (((0.5, 0.0), (0.5, 1.0)), ((0.5, 0.0), (0.9, 0.3)), ((0.5, 0.45), (0.9, 0.75))),
    (((0.15, 0.0), (0.15, 1.0)), ((0.85, 0.0), (0.85, 1.0)), ((0.15, 0.2), (0.85, 0.8))),
    (((0.5, 0.0), (0.1, 0.5), (0.5, 1.0), (0.9, 0.5), (0.5, 0.0)),),
    (((0.2, 0.0), (0.2, 1.0)), ((0.2, 0.5), (0.8, 0.0)), ((0.2, 0.5), (0.8, 1.0))),
    (((0.5, 0.0), (0.5, 1.0)), ((0.1, 0.2), (0.5, 0.5)), ((0.9, 0.2), (0.5, 0.5))),
    (((0.2, 0.0), (0.8, 0.5), (0.2, 1.0)),),
    (((0.2, 0.0), (0.2, 1.0)), ((0.2, 0.1), (0.8, 0.45), (0.2, 0.8)), ((0.2, 1.0), (0.8, 0.7))),
)


def rune_strokes(index: int) -> tuple[tuple[tuple[float, float], ...], ...]:
    """The strokes of rune-like mark ``index`` (wrapping), each a polyline in a unit box with y down."""
    return _RUNES[index % len(_RUNES)]
