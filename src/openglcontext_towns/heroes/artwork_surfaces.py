"""Tiling surfaces of the hero artwork: worn floor, bar top, smoked plaster and velvet."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.heroes.artwork_core import (
    Picture,
    blur,
    cavity,
    fbm,
    mix,
    ramp,
    seeded,
    smoothstep,
    streaks,
    wrap_lines,
)

__all__ = ['oak_grain', 'floor_worn', 'bar_top', 'plaster_smoked', 'velvet']

Array = np.ndarray

# ---------------------------------------------------------------- wood


_OAK = [(0.0, (40, 24, 12)), (0.35, (74, 47, 25)), (0.7, (112, 76, 41)), (1.0, (156, 112, 64))]


def oak_grain(size: int, rng: np.random.Generator, plank: Array, across: Array, rings: float, axis: str) -> tuple[Array, Array]:
    """Oak grain for planks: a tone 0 (dark) to 1 (pale) and the height of the ridges grain leaves.

    ``across`` is 0 to 1 over each plank's width and ``rings`` the growth lines that cross a plank; ``axis`` is the
    direction the planks run.
    """
    count = int(plank.max()) + 1
    offset = rng.uniform(0, 30, count)[plank]
    warp = streaks(size, rng, 10.0, 1.4, axis)
    fine = streaks(size, rng, 110.0, 7.0, axis)
    phase = across * rings + offset + 1.7 * warp + 0.2 * fine
    line = (1.0 - np.abs(np.sin(np.pi * phase))) ** 3
    pores = np.clip(0.5 + 0.3 * streaks(size, rng, 260.0, 45.0, axis), 0, 1)
    tone = 0.55 - 0.34 * line * (0.65 + 0.35 * pores) + 0.08 * warp + 0.06 * fine
    tone = tone * rng.uniform(0.82, 1.16, count)[plank]
    return np.clip(tone, 0, 1), 0.7 * line + 0.3 * pores


def _plank_layout(size: int, rng: np.random.Generator, count: int, axis: str) -> tuple[Array, Array, Array]:
    """Plank index, position across the plank (0 to 1) and the distance in pixels to the nearest plank edge or butt joint.

    Planks run along ``axis`` and have one butt joint each (the plank above or beside it joins at another place).
    """
    y, x = np.mgrid[0:size, 0:size].astype('f4') + 0.5
    across_axis, along_axis = (x, y) if axis == 'y' else (y, x)
    width = size / count
    column = np.floor(across_axis / width).astype(int)
    across = across_axis / width - column
    joint = rng.random(count) * size
    cut = rng.uniform(0.3, 0.7, count) * size
    along = (along_axis - joint[column]) % size
    plank = column * 2 + (along >= cut[column]).astype(int)
    d_joint = np.minimum(np.abs(along), np.abs(along - size))
    d_joint = np.minimum(d_joint, np.abs(along - cut[column]))
    d_edge = np.minimum(across, 1.0 - across) * width
    return plank, across, np.minimum(d_edge, d_joint)


def _blotches(size: int, rng: np.random.Generator, low: float, high: float, floor: float, ceiling: float) -> Array:
    """Soft wrap-around patches, 0 to 1, between the cut levels ``floor`` and ``ceiling`` of the noise."""
    return smoothstep(floor, ceiling, 0.5 + 0.28 * fbm(size, rng, low, high, 1.2))


def floor_worn(size: int) -> Picture:
    """Heavy oak planks 28 cm wide running along the tile's y axis, scuffed, pegged and polished in patches; 2 m to the tile."""
    rng = seeded('floor_worn')
    columns = 7
    scale = size / 1024
    plank, across, edge = _plank_layout(size, rng, columns, 'y')
    tone, ridges = oak_grain(size, rng, plank, across, 9.0, 'y')
    colour = ramp(tone, _OAK)
    face = smoothstep(2.2 * scale, 7.0 * scale, edge)
    # dished and polished patches wherever feet gather: blotches, not a path, so the tile repeats
    polish = _blotches(size, rng, 2, 8, 0.25, 0.85)
    colour = mix(colour, colour * np.array([1.3, 1.22, 1.1], dtype='f4') + 0.02, (0.6 * polish)[..., None])
    stain = _blotches(size, rng, 3, 16, 0.66, 0.95) * 0.55
    colour = colour * (1.0 - 0.5 * stain)[..., None] * np.array([1.0, 0.96, 0.92], dtype='f4') ** stain[..., None]
    dirt = np.array([0.05, 0.038, 0.028], dtype='f4') * (0.7 + 0.6 * fbm(size, rng, 6, 80, 0.3)[..., None])
    colour = mix(dirt, colour, face[..., None])
    lines = []
    for _ in range(190):
        x0, y0 = rng.random(2) * size
        angle = rng.normal(np.pi / 2, 0.9)
        length = rng.uniform(10, 70) * scale
        lines.append([(x0, y0), (x0 + np.cos(angle) * length, y0 + np.sin(angle) * length)])
    scuff = blur(wrap_lines(size, lines, max(1.0, 1.4 * scale)), 0.6)
    colour = np.clip(colour + 0.13 * scuff[..., None] * (1.0 - 0.6 * polish[..., None]), 0, 1)
    # square nail heads along the joists, and pegs
    y, x = np.mgrid[0:size, 0:size].astype('f4')
    width = size / columns
    heads = np.zeros((size, size), dtype='f4')
    for c in range(columns):
        for row in (np.arange(4) + 0.5) * size / 4:
            cx = (c + 0.5 + rng.choice([-0.3, 0.3])) * width
            cy = row + rng.normal(0, 0.01 * size)
            heads = np.maximum(heads, np.clip(1.6 - np.maximum(np.abs(x - cx), np.abs(y - cy)) / (3.0 * scale), 0, 1))
    colour = mix(colour, np.array([0.09, 0.08, 0.075], dtype='f4') * (0.8 + 0.6 * polish[..., None]), (heads > 0.5)[..., None] * 1.0)
    height = 0.05 * ridges * (1.0 - 0.7 * polish) + 0.55 * face + 0.05 * heads + 0.12 * blur(fbm(size, rng, 2, 10, 1.5), 3) - 0.06 * polish
    ao = cavity(height, size / 80.0, 2.0)
    rough = np.clip(0.8 - 0.4 * polish + 0.1 * stain + 0.1 * scuff - 0.05 * ridges, 0.25, 1.0)
    return Picture(np.clip(colour * (0.55 + 0.45 * ao[..., None]), 0, 1), height, strength=0.9, ao=ao,
                   roughness=np.where(face > 0.5, rough, 1.0), metallic=0.4 * (heads > 0.5))


def bar_top(size: int) -> Picture:
    """Dark polished oak planks along x, ring-stained and scratched, worn pale in a band centred on the tile's edge row."""
    rng = seeded('bar_top')
    scale = size / 1024
    plank, across, edge = _plank_layout(size, rng, 3, 'x')
    tone, ridges = oak_grain(size, rng, plank, across, 14.0, 'x')
    colour = ramp(tone * 0.95, [(0.0, (26, 14, 8)), (0.4, (68, 40, 21)), (0.75, (112, 72, 40)), (1.0, (150, 104, 60))])
    face = smoothstep(0.8 * scale, 3.0 * scale, edge)
    colour = colour * (0.3 + 0.7 * face)[..., None]
    y, x = np.mgrid[0:size, 0:size].astype('f4')
    # ring stains left by tankards: a dark rim with a faint stain inside, some overlapping
    stains = np.zeros((size, size), dtype='f4')
    for _ in range(16):
        cx, cy = rng.random(2) * size
        r = rng.uniform(0.028, 0.046) * size
        strength = rng.uniform(0.5, 1.0)
        phase = rng.uniform(0, 6.3)
        gap_depth = rng.uniform(0.0, 0.9)
        for oy in (-size, 0, size):
            for ox in (-size, 0, size):
                if abs(cx + ox - size / 2) > size / 2 + 2 * r or abs(cy + oy - size / 2) > size / 2 + 2 * r:
                    continue
                d = np.hypot(x - cx - ox, y - cy - oy)
                arc = 1.0 - gap_depth * smoothstep(0.2, 0.9, np.sin(np.arctan2(y - cy - oy, x - cx - ox) + phase))
                ring = np.exp(-((d - r) / (0.13 * r + 0.8)) ** 2) * arc
                halo = 0.3 * np.exp(-((d - r) / (0.5 * r)) ** 2)
                stains = np.maximum(stains, strength * np.maximum(ring, np.maximum(halo, 0.2 * (d < r))))
    colour = colour * (1.0 - 0.62 * stains)[..., None]
    scratches = []
    for _ in range(300):
        x0, y0 = rng.random(2) * size
        angle = rng.normal(0.0, 0.8)
        length = rng.uniform(10, 100) * scale
        scratches.append([(x0, y0), (x0 + np.cos(angle) * length, y0 + np.sin(angle) * length)])
    scratch = blur(wrap_lines(size, scratches, max(1.0, 1.2 * scale)), 0.5)
    colour = np.clip(colour + 0.1 * scratch[..., None] * np.array([1.0, 0.85, 0.65], dtype='f4'), 0, 1)
    # the front edge, where forearms rest, is worn pale in a band centred on the tile's last and first rows
    edge_distance = np.minimum(y, size - 1 - y) / size
    band = 1.0 - smoothstep(0.02, 0.085, edge_distance + 0.025 * fbm(size, rng, 3, 14, 1.0))
    band = np.clip(band * (0.9 + 0.1 * fbm(size, rng, 4, 16, 0.5)), 0, 1)
    pale = ramp(0.5 + 0.3 * (tone - 0.5), [(0, (118, 80, 44)), (1, (170, 122, 72))])
    colour = mix(colour, pale, (0.85 * band * face)[..., None])
    height = 0.05 * ridges * (1 - band) + 0.5 * face - 0.15 * band + 0.05 * blur(fbm(size, rng, 3, 14, 1.4), 2) - 0.08 * stains - 0.1 * scratch
    ao = cavity(height, size / 90.0, 2.0)
    sheen = _blotches(size, rng, 3, 14, 0.35, 0.8)
    rough = np.clip(0.55 - 0.2 * sheen + 0.18 * stains - 0.25 * scratch + 0.1 * band, 0.3, 0.7)
    return Picture(np.clip(colour * (0.7 + 0.3 * ao[..., None]), 0, 1), height, strength=0.7, ao=ao,
                   roughness=np.where(face > 0.4, rough, 0.7))


def plaster_smoked(size: int) -> Picture:
    """Warm plaster greyed by smoke, with hairline cracks, damp stains and trowelled lumps; 2 m to the tile."""
    rng = seeded('plaster_smoked')
    lumps = blur(fbm(size, rng, 2, 12, 1.6), 2.0) + 0.25 * fbm(size, rng, 12, 60, 1.2)
    fine = fbm(size, rng, 60, 500, 0.3)
    base = ramp(np.clip(0.5 + 0.22 * lumps + 0.03 * fine, 0, 1), [(0, (182, 170, 150)), (0.5, (206, 194, 170)), (1, (224, 214, 192))])
    smoke = smoothstep(0.0, 1.0, 0.5 + 0.3 * fbm(size, rng, 1.5, 5, 1.6) + 0.08 * fbm(size, rng, 5, 30, 1.0))
    colour = mix(base, base * np.array([0.58, 0.56, 0.54], dtype='f4') + 0.015, (0.55 * smoke)[..., None])
    damp = 0.5 + 0.3 * fbm(size, rng, 2, 8, 1.4)
    blotch = smoothstep(0.45, 1.05, blur(damp, 9.0) + 0.06 * fbm(size, rng, 10, 40, 1.0))
    tide = np.exp(-((blur(damp, 6.0) - 0.66) / 0.035) ** 2)
    colour = colour * (1.0 - 0.16 * blotch[..., None]) * (1.0 - 0.05 * tide[..., None]) + np.array([0.02, 0.012, -0.006], dtype='f4') * tide[..., None]
    cracks = []
    for _ in range(9):
        x0, y0 = rng.random(2) * size
        angle = rng.uniform(0, 2 * np.pi)
        pts = [(x0, y0)]
        for _ in range(int(rng.integers(14, 40))):
            angle += rng.normal(0, 0.45)
            step = rng.uniform(6, 16) * size / 1024
            x0 += np.cos(angle) * step
            y0 += np.sin(angle) * step
            pts.append((x0, y0))
        cracks.append(pts)
    crack = blur(wrap_lines(size, cracks, max(1.0, size / 600.0)), 0.5)
    colour = colour * (1.0 - 0.4 * crack[..., None])
    height = 0.3 * blur(lumps, 2.0) + 0.006 * fine - 0.5 * crack
    ao = cavity(height, size / 60.0, 0.5)
    return Picture(np.clip(colour, 0, 1), height, strength=0.25, ao=np.clip(ao * (1 - 0.2 * crack), 0, 1),
                   roughness=np.clip(0.92 - 0.1 * smoke, 0, 1))


def velvet(size: int, tone: tuple[int, int, int]) -> Picture:
    """Pile cloth in ``tone`` with crushed streaks and soft patches of lighter and darker pile."""
    rng = seeded('velvet_%d_%d_%d' % tone)
    patch = fbm(size, rng, 1.5, 6, 1.0)
    crush = streaks(size, rng, 14.0, 3.0)
    fibre = fbm(size, rng, 40, size / 2, 0.2)
    shade = 1.0 + 0.09 * patch + 0.07 * crush + 0.05 * fibre
    base = np.array(tone, dtype='f4') / 255.0
    sheen = np.clip(0.5 + 0.5 * patch, 0, 1) ** 2 * 0.07
    colour = base[None, None] * shade[..., None] + sheen[..., None] * np.array([1.0, 0.85, 0.85], dtype='f4')
    height = 0.5 * patch + 0.35 * crush + 0.25 * fibre
    return Picture(np.clip(colour, 0, 1), height, strength=0.4, ao=np.clip(0.88 + 0.12 * shade, 0, 1), roughness=0.9)
