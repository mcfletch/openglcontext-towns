"""Stained glass: six lancet windows of the beasts and a rose window, drawn as cut pieces between lead came."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PIL import Image, ImageDraw

from openglcontext_towns.heroes.artwork_beasts import BEASTS, Beast, render_beast
from openglcontext_towns.heroes.artwork_core import Picture, blur, fbm, seeded, smoothstep

__all__ = ['glass_beast', 'glass_rose']

Array = np.ndarray

ASPECT = 9.0 / 16.0

GLASS: dict[str, tuple[int, int, int]] = {
    'ruby': (178, 22, 38), 'cobalt': (28, 62, 160), 'emerald': (24, 128, 66), 'amber': (232, 152, 34),
    'violet': (104, 44, 142), 'white': (232, 232, 220), 'sky': (98, 160, 208), 'teal': (28, 130, 140),
    'rose': (214, 92, 112), 'olive': (140, 150, 50), 'smoke': (120, 112, 118),
}

#: Per beast: the background lattice colours and, by part kind, the glass its pieces are cut from.
_WINDOWS: dict[str, tuple[tuple[str, ...], dict[str, tuple[str, ...]]]] = {
    'dragon': (('cobalt', 'cobalt', 'sky'),
               {'body': ('emerald',), 'tail': ('emerald',), 'leg': ('emerald',), 'belly': ('amber',),
                'wing': ('violet', 'rose'), 'bone': ('ruby',), 'head': ('emerald',), 'horn': ('white',),
                'fire': ('ruby', 'amber', 'amber'), 'spine': ('ruby',), 'eye': ('amber',)}),
    'wyvern': (('ruby', 'ruby', 'rose'),
               {'body': ('teal',), 'tail': ('teal',), 'leg': ('teal',), 'belly': ('white',),
                'wing': ('amber', 'olive'), 'bone': ('violet',), 'head': ('teal',), 'horn': ('white',),
                'tongue': ('ruby',), 'spine': ('amber',), 'eye': ('amber',)}),
    'serpent': (('violet', 'violet', 'cobalt'),
                {'body': ('amber',), 'belly': ('white',), 'fin': ('ruby',), 'head': ('amber',),
                 'tongue': ('ruby',), 'water': ('cobalt', 'teal', 'sky', 'cobalt'), 'eye': ('ruby',)}),
    'wolf': (('emerald', 'emerald', 'olive'),
             {'body': ('white', 'smoke'), 'tail': ('white', 'smoke'), 'leg': ('white', 'smoke'),
              'head': ('white',), 'mane': ('amber',), 'ear': ('amber',), 'mouth': ('ruby',), 'nose': ('violet',),
              'eye': ('amber',)}),
    'basilisk': (('cobalt', 'teal', 'sky'),
                 {'body': ('amber', 'olive'), 'tail': ('emerald',), 'leg': ('amber',), 'head': ('amber',),
                  'feather': ('white', 'sky', 'white'), 'comb': ('ruby',), 'beak': ('white',),
                  'wattle': ('ruby',), 'tongue': ('ruby',), 'spine': ('ruby',), 'eye': ('ruby',)}),
    'griffin': (('ruby', 'violet', 'rose'),
                {'body': ('amber',), 'tail': ('amber',), 'leg': ('amber',), 'foreleg': ('white',),
                 'head': ('white',), 'mane': ('white',), 'beak': ('amber',), 'ear': ('amber',),
                 'feather': ('white', 'sky', 'white', 'cobalt'), 'tuft': ('ruby',), 'eye': ('ruby',)}),
}

#: Parts of these kinds are cut into several pieces; small parts stay whole.
_CUT = {'body', 'wing', 'head', 'tail', 'leg', 'fire', 'water', 'mane', 'foreleg', 'belly'}


def _nearest(height: int, width: int, count: int, rng: np.random.Generator) -> Array:
    """Index of the nearest of ``count`` random sites at each pixel: irregular cells for cutting glass."""
    sites = rng.random((count, 2)) * (width, height)
    y, x = np.mgrid[0:height, 0:width].astype('f4')
    best = np.full((height, width), 1e9, dtype='f4')
    cell = np.zeros((height, width), dtype='i4')
    for i, (sx, sy) in enumerate(sites):
        d = (x - sx) ** 2 + (y - sy) ** 2
        closer = d < best
        best = np.where(closer, d, best)
        cell = np.where(closer, i, cell)
    return cell


def _up(field: Array, factor: int) -> Array:
    return np.repeat(np.repeat(field, factor, axis=0), factor, axis=1)


def _lead(ids: Array, scale: float) -> Array:
    """Coverage (0 to 1) of lead came, about 6 px at 1024 high, along every boundary between piece ids."""
    edge = np.zeros(ids.shape, dtype='f4')
    edge[:, :-1] += ids[:, :-1] != ids[:, 1:]
    edge[:-1, :] += ids[:-1, :] != ids[1:, :]
    edge = np.clip(edge, 0, 1)
    sigma = max(1.2, 3.0 * scale)
    half = 3.0 * scale * 2.0
    peak = 1.0 / (sigma * np.sqrt(2 * np.pi))
    level = peak * np.exp(-(half ** 2) / (2 * sigma ** 2))
    return smoothstep(level * 0.8, level * 1.25, blur(edge, sigma, False))


def _down(field: Array, factor: int) -> Array:
    h, w = field.shape[0] // factor, field.shape[1] // factor
    return field[:h * factor, :w * factor].reshape(h, factor, w, factor).mean(axis=(1, 3))


def _finish(size: int, ids: Array, base: Array, paint: Array, rng: np.random.Generator, ss: int, scale: float = 1.0,
            solid: Array | None = None) -> Picture:
    """Turn a map of piece ids and their colours into the textures of a window.

    ``base`` is ``(h, w, 3)`` at 1x and ``solid``, if given, marks where the window is opaque lead.
    """
    lead = _down(_lead(ids, scale * ss / 2.0), ss)
    if solid is not None:
        lead = np.maximum(lead, solid)
    h, w = lead.shape
    streak = fbm((h, w), rng, 2, 40, 1.0)
    glass = base * (0.86 + 0.16 * streak[..., None])
    glass = np.clip(glass, 0, 1)
    # bubbles: small bright discs in the glass
    bubbles = Image.new('L', (w, h), 0)
    pen = ImageDraw.Draw(bubbles)
    for _ in range(int(60 * (h / 1024))):
        cx, cy = rng.random() * w, rng.random() * h
        r = rng.uniform(1.0, 3.0) * h / 1024
        pen.ellipse([cx - r, cy - r, cx + r, cy + r], fill=int(rng.integers(120, 255)))
    bub = np.asarray(bubbles, dtype='f4') / 255.0
    glass = np.clip(glass + 0.22 * bub[..., None] * (1.0 - glass * 0.5), 0, 1)
    glass = glass * (1.0 - 0.7 * paint[..., None])
    lead_rgb = np.array([0.075, 0.075, 0.085], dtype='f4') + 0.05 * fbm((h, w), rng, 8, 120, 0.6)[..., None]
    colour = glass * (1.0 - lead[..., None]) + lead_rgb * lead[..., None]
    emissive = glass * 0.55 * (1.0 - lead[..., None])
    unevenness = 0.12 * fbm((h, w), rng, 3, 30, 1.2) + 0.06 * fbm((h, w), rng, 30, 120, 0.4)
    ridge = blur(lead, 1.6 * scale, False)
    height = ridge + 0.06 * unevenness * (1.0 - lead)
    rough = 0.1 * (1.0 - lead) + 0.6 * lead
    metal = 0.8 * lead
    ao = 1.0 - 0.25 * lead
    square = (size, size)

    def fit(a: Array) -> Array:
        if a.ndim == 3:
            return np.stack([fit(a[..., i]) for i in range(3)], axis=2)
        return np.asarray(Image.fromarray(a.astype('f4'), mode='F').resize(square, Image.Resampling.BILINEAR), dtype='f4')

    return Picture(np.clip(fit(colour), 0, 1), fit(height), strength=1.2, ao=fit(ao), roughness=fit(rough),
                   metallic=fit(metal), emissive=np.clip(fit(emissive), 0, 1), wrap=False)


def _colours(ids: Array, chooser: Callable[[int], tuple[float, float, float]]) -> Array:
    """Colour each distinct id with ``chooser(id)``; returns ``(h, w, 3)`` of 0 to 1."""
    unique, inverse = np.unique(ids, return_inverse=True)
    table = np.array([chooser(int(i)) for i in unique], dtype='f4') / 255.0
    return table[inverse.reshape(ids.shape)]


def _hash_colour(colour: tuple[int, int, int], key: int, spread: float = 0.12) -> tuple[float, float, float]:
    r = np.random.default_rng(key & 0xFFFFFF)
    tone = 1.0 + r.uniform(-spread, spread)
    shift = r.uniform(-spread * 0.5, spread * 0.5, 3)
    red, green, blue = (float(np.clip(c * tone * (1 + s), 0, 255)) for c, s in zip(colour, shift, strict=True))
    return red, green, blue


def glass_beast(size: int, name: str) -> Picture:
    """A lancet window (9 wide, 16 high) with the beast ``name`` in glass against a lattice, in a coloured border."""
    rng = seeded('glass_' + name)
    background, kinds = _WINDOWS[name]
    beast: Beast = BEASTS[name]
    ss = 2
    height = size
    width = round(size * ASPECT)
    scale = size / 1024.0
    layers = render_beast(beast, height, ASPECT, offset=(0.0, 9.0), scale=0.86, ss=ss, mark_width=0.55, seed=3)
    H2, W2 = height * ss, width * ss
    y, x = np.mgrid[0:H2, 0:W2].astype('f4')
    px = x / (height * ss)
    py = y / (height * ss)
    # background: quarries, a lattice of diamonds
    d = 0.075
    qi = np.floor((px + py) / d).astype('i4')
    qj = np.floor((px - py) / d).astype('i4')
    ids = 1_000_000 + (qi + 200) * 1000 + (qj + 200)
    lattice = np.zeros(ids.shape, dtype='i2')
    lattice[:] = ((qi % 3 == 0) & (qj % 3 == 0)) * 2 + ((qi + qj) % 2 == 1) * 1
    # border: alternating blocks round the window with a thin line inside
    margin = 0.034
    inner = 0.05
    edge_d = np.minimum(np.minimum(px, ASPECT - px), np.minimum(py, 1.0 - py))
    along = np.where(np.minimum(px, ASPECT - px) < np.minimum(py, 1.0 - py), py, px)
    block = np.floor(along / 0.07).astype('i4')
    in_border = edge_d < margin
    in_line = (edge_d >= margin) & (edge_d < inner)
    ids = np.where(in_border, 2_000_000 + block * 4 + (np.minimum(px, ASPECT - px) < np.minimum(py, 1.0 - py)), ids)
    ids = np.where(in_line, 3_000_000, ids)
    # a roundel at the head of the window: a star of eight wedges
    cx, cy, radius = ASPECT / 2, 0.095, 0.058
    r = np.hypot(px - cx, py - cy)
    theta = np.arctan2(py - cy, px - cx)
    wedge = np.floor((theta + np.pi) / (np.pi / 4)).astype('i4')
    in_round = r < radius
    ids = np.where(in_round & (r > radius * 0.35), 4_000_000 + wedge * 2 + (r > radius * 0.7), ids)
    ids = np.where(r <= radius * 0.35, 4_100_000, ids)
    # the beast
    cells = _up(_nearest(height, width, 56, rng), ss)
    label = layers.label.astype('i4')
    covered = label >= 0
    part_kind = np.array([p.kind for p in beast.parts] + [''])
    cuttable = np.isin(part_kind, list(_CUT))[label]
    ids = np.where(covered, 5_000_000 + label * 100 + np.where(cuttable, cells, 0), ids)

    def chooser(i: int) -> tuple[float, float, float]:
        if i >= 5_000_000:
            index = (i - 5_000_000) // 100
            part = beast.parts[index]
            choices = kinds.get(part.kind, ('white',))
            return _hash_colour(GLASS[choices[(i % 100) % len(choices)]], i, 0.1)
        if i >= 4_000_000:
            if i == 4_100_000:
                return _hash_colour(GLASS['white'], i, 0.04)
            return _hash_colour(GLASS[('amber', 'ruby', 'white', 'cobalt')[(i % 4)]], i, 0.06)
        if i >= 3_000_000:
            return _hash_colour(GLASS['white'], i, 0.04)
        if i >= 2_000_000:
            return _hash_colour(GLASS[('ruby', 'amber')[((i - 2_000_000) // 1 + (i - 2_000_000) // 4) % 2]], i, 0.08)
        q = 1_000_000
        cell = i - q
        a, b = divmod(cell, 1000)
        kind = int(((a - 200) % 3 == 0) and ((b - 200) % 3 == 0)) * 2 + ((a + b - 400) % 2 == 1) * 1
        return _hash_colour(GLASS[background[min(kind, 2)]], i, 0.1)

    base = _colours(ids[::ss, ::ss], chooser)
    paint = _down(((layers.marks > 0)).astype('f4'), ss) * 0.9
    paint = np.clip(paint + 0.0, 0, 1)
    return _finish(size, ids, base, paint, rng, ss, scale=scale)


def glass_rose(size: int) -> Picture:
    """A round window of twelve petals round a boss, inside a ring of roundels, with dark lead in the corners."""
    rng = seeded('glass_rose')
    ss = 2
    n = size
    y, x = np.mgrid[0:n * ss, 0:n * ss].astype('f4')
    px = (x / (n * ss) - 0.5) * 2.0
    py = (y / (n * ss) - 0.5) * 2.0
    r = np.hypot(px, py)
    theta = np.arctan2(py, px)
    ids = np.zeros(r.shape, dtype='i4')
    sector = np.floor((theta + np.pi) / (2 * np.pi / 12)).astype('i4') % 12
    local = ((theta + np.pi) / (2 * np.pi / 12)) % 1.0 - 0.5
    # boss: six wedges round a centre
    boss = r < 0.13
    ids = np.where(boss, 10 + np.floor((theta + np.pi) / (np.pi / 3)).astype('i4'), ids)
    ids = np.where(r < 0.045, 9, ids)
    # twelve petals, each a lens from the boss to the ring, with a wedge of background between them
    t = np.clip((r - 0.14) / (0.5 - 0.14), 0, 1)
    half_width = 0.46 * np.clip(np.sin(np.pi * t ** 0.8), 0.0, 1.0) ** 0.8
    in_petal = (r >= 0.14) & (r < 0.5) & (np.abs(local) < half_width)
    ids = np.where((r >= 0.14) & (r < 0.5), 100 + sector * 2 + 1, ids)
    ids = np.where(in_petal, 100 + sector * 2, ids)
    # petal tips: small trefoil roundels
    inner_dot = in_petal & (np.abs(local) < half_width * 0.35) & (r > 0.24) & (r < 0.42)
    ids = np.where(inner_dot, 300 + sector, ids)
    # ring of twenty-four segments, then twelve roundels in the rim
    ring = (r >= 0.5) & (r < 0.66)
    seg = np.floor((theta + np.pi) / (2 * np.pi / 24)).astype('i4') % 24
    ids = np.where(ring, 400 + seg, ids)
    rim = (r >= 0.66) & (r < 0.94)
    rim_sector = np.floor((theta + np.pi) / (2 * np.pi / 12) + 0.5).astype('i4') % 12
    centre_angle = rim_sector * (2 * np.pi / 12) - np.pi
    cr = 0.8
    dx = px - cr * np.cos(centre_angle) * 1.0
    dy = py - cr * np.sin(centre_angle) * 1.0
    roundel = np.hypot(dx, dy) < 0.11
    ids = np.where(rim, 600 + rim_sector, ids)
    ids = np.where(rim & roundel, 700 + rim_sector, ids)
    ids = np.where(r >= 0.94, 900, ids)

    def chooser(i: int) -> tuple[float, float, float]:
        if i == 900:
            return (22.0, 22.0, 26.0)
        if i == 9:
            return _hash_colour(GLASS['white'], i, 0.04)
        if i < 100:
            return _hash_colour(GLASS[('ruby', 'amber', 'cobalt')[i % 3]], i, 0.08)
        if i < 300:
            sector_i = (i - 100) // 2
            key = ('ruby', 'cobalt', 'emerald')[sector_i % 3] if (i - 100) % 2 == 0 else ('amber', 'violet', 'amber')[sector_i % 3]
            return _hash_colour(GLASS[key], i, 0.1)
        if i < 400:
            return _hash_colour(GLASS['white'], i, 0.05)
        if i < 600:
            return _hash_colour(GLASS[('cobalt', 'amber', 'ruby', 'emerald')[(i - 400) % 4]], i, 0.1)
        if i < 700:
            return _hash_colour(GLASS[('violet', 'teal')[(i - 600) % 2]], i, 0.1)
        return _hash_colour(GLASS[('amber', 'white', 'rose')[(i - 700) % 3]], i, 0.08)

    base = _colours(ids[::ss, ::ss], chooser)
    corners = _down((r >= 0.94).astype('f4'), ss)
    return _finish(size, ids, base, np.zeros(base.shape[:2], dtype='f4'), rng, ss, scale=size / 1024.0, solid=corners)

