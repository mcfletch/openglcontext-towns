"""Livestock in the farm pens and loose in the farmyards: which animals stand where.

The functions here are arithmetic over a pen's outline and a seed and hold no GL. :func:`stock` answers the animals of one pen,
:func:`yard_stock` the hens and pigs loose beside the yard pieces, and :func:`furniture` and :func:`wallow` the fixed things inside
a pen that an animal keeps clear of or wades in. ``HeroGeometry`` turns each :class:`Placed` into a call to
:func:`~openglcontext_towns.heroes.organics.place_organic`.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.organics import install_organics, organic_materials, place_organic
from openglcontext_towns.herotown.layout import Placement
from openglcontext_towns.herotown.village import Pen
from openglcontext_towns.materials import Material
from openglcontext_towns.rng import Stream

__all__ = ['BREEDS', 'Breed', 'Placed', 'draw', 'furniture', 'gate_side', 'livestock_materials', 'stock', 'wallow', 'yard_stock']

Array = np.ndarray
#: The height of the ground at (x, z), metres.
Ground = Callable[[float, float], float]
#: A disc on the ground: x, z and radius, metres.
Disc = tuple[float, float, float]

@dataclass(frozen=True)
class Breed:
    """A kind of livestock: its stored model, its height and the ground it takes (radius) in metres, the pen area that keeps one animal
    (``per_head``, square metres) and the fewest and most a pen holds."""

    model: str
    height: float
    radius: float
    per_head: float
    fewest: int
    most: int


#: The stored model of each kind of pen and the ground one animal needs. Heights are the model's, in metres, including the head.
BREEDS: dict[str, Breed] = {
    'sheep': Breed('sheep', height=0.7, radius=0.5, per_head=22.0, fewest=3, most=6),
    'pigs': Breed('pig', height=0.8, radius=0.6, per_head=35.0, fewest=2, most=4),
    'cattle': Breed('cow', height=1.4, radius=0.95, per_head=60.0, fewest=1, most=2),
    'hens': Breed('hen', height=0.35, radius=0.25, per_head=9.0, fewest=4, most=8),
}

#: Where the pen's fixed things stand, as offsets of the pen's middle (x, z) and their radii, metres.
TROUGH = (0.0, 0.0, 1.25)
HAY = (1.6, -1.2, 1.6)
CART = (-1.5, 1.5, 1.9)
WALLOW = (-2.2, 0.8, 1.1)
#: How near the fence, in metres beyond an animal's own radius, it stands.
FENCE_MARGIN = 0.35
#: The ground inside the gate that an animal keeps clear, as a distance in from the gate's middle and a radius, metres.
GATE_CLEAR = (0.9, 1.3)
#: The yard pieces animals gather at and the radius each takes, metres; how many hens stand about each, and the chance of one pig.
YARD_RADIUS = {'dung_heap': 1.5, 'wood_stack': 1.7}
YARD_HENS = {'dung_heap': (2, 4), 'wood_stack': (1, 3)}
YARD_PIG = {'dung_heap': 0.5}
#: How far beyond a yard piece's radius an animal stands, nearest and farthest, metres.
YARD_REACH = (0.4, 2.2)


@dataclass(frozen=True)
class Placed:
    """One animal: its stored model, where its feet are (``y`` is the ground), the way it faces and its height in metres."""

    model: str
    x: float
    y: float
    z: float
    yaw: float
    height: float


def livestock_materials(textures: Path) -> list[Material]:
    """The materials of the livestock models, and :data:`~openglcontext_towns.heroes.organics.FAR`; their skins are written into ``textures``."""
    models = [breed.model for breed in BREEDS.values()]
    install_organics(textures, models)
    return organic_materials(models)


def draw(frame: Frame, placed: Sequence[Placed], origin: float = 0.0) -> None:
    """Set each animal of ``placed`` into ``frame``, whose floor is at height ``origin``, at the level of detail the frame names.

    Hens are left out at the farthest detail, where each is under a pixel.
    """
    for a in placed:
        if frame.detail >= 2 and a.model == 'hen':
            continue
        place_organic(frame, a.model, (a.x, a.y - origin, a.z), height=a.height, yaw=a.yaw)


def gate_side(pen: Pen) -> int:
    """The index of the polygon edge that holds the pen's gate, the one lying toward the direction the gate faces."""
    poly = pen.polygon
    toward = poly.mean(axis=0) + np.array([math.sin(pen.gate), math.cos(pen.gate)]) * 20.0
    return int(np.argmin([np.hypot(*((poly[i] + poly[(i + 1) % len(poly)]) / 2.0 - toward)) for i in range(len(poly))]))


def furniture(pen: Pen) -> tuple[Disc, ...]:
    """The discs the pen's trough, hay rick and (for cattle) cart take up; animals keep clear of them."""
    c = pen.polygon.mean(axis=0)
    things = [TROUGH, HAY] + ([CART] if pen.kind == 'cattle' else [])
    return tuple((float(c[0]) + dx, float(c[1]) + dz, r) for dx, dz, r in things)


def wallow(pen: Pen) -> Disc | None:
    """The pigs' wallow, a patch of mud, or None in a pen of another kind."""
    if pen.kind != 'pigs':
        return None
    c = pen.polygon.mean(axis=0)
    return float(c[0]) + WALLOW[0], float(c[1]) + WALLOW[1], WALLOW[2]


def _clearance(poly: Array, x: float, z: float) -> float:
    """How far inside the convex outline ``poly`` the point (x, z) is; negative outside."""
    edges = np.roll(poly, -1, axis=0) - poly
    sign = 1.0 if float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])) > 0.0 else -1.0
    across = (edges[:, 0] * (z - poly[:, 1]) - edges[:, 1] * (x - poly[:, 0])) / np.maximum(np.hypot(edges[:, 0], edges[:, 1]), 1e-9)
    return float((across * sign).min())


def _scatter(poly: Array, count: int, radius: float, blocked: Sequence[Disc], stream: Stream, tries: int = 400) -> list[tuple[float, float]]:
    """Up to ``count`` places for animals of ``radius`` inside ``poly``, clear of the fence, of ``blocked`` and of each other."""
    low, high = poly.min(axis=0), poly.max(axis=0)
    taken: list[Disc] = list(blocked)
    out: list[tuple[float, float]] = []
    for _ in range(count):
        for _ in range(tries):
            x, z = stream.uniform(float(low[0]), float(high[0])), stream.uniform(float(low[1]), float(high[1]))
            if _clearance(poly, x, z) < radius + FENCE_MARGIN:
                continue
            if any(math.hypot(x - bx, z - bz) < br + radius for bx, bz, br in taken):
                continue
            taken.append((x, z, radius))
            out.append((x, z))
            break
    return out


def _animal(breed: Breed, x: float, z: float, stream: Stream, ground: Ground) -> Placed:
    return Placed(breed.model, x, float(ground(x, z)), z, stream.uniform(0.0, math.tau), breed.height * stream.uniform(0.92, 1.08))


def stock(pen: Pen, seed: int, ground: Ground) -> tuple[Placed, ...]:
    """The animals standing in ``pen``: its kind's breed, a number that follows the pen's area, each clear of the fence, the trough, the hay
    and the gate and of one another.

    The same ``seed`` and pen give the same animals. A pigs' pen has one pig in the wallow.
    """
    breed = BREEDS[pen.kind]
    poly = pen.polygon
    s = Stream(seed, 'livestock', pen.id)
    area = float(abs(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])) / 2.0)
    count = min(max(round(area / breed.per_head * s.uniform(0.8, 1.2)), breed.fewest), breed.most)
    side = gate_side(pen)
    a, b = poly[side], poly[(side + 1) % len(poly)]
    inward = poly.mean(axis=0) - (a + b) / 2.0
    inward /= max(float(np.hypot(*inward)), 1e-9)
    mouth = (a + b) / 2.0 + inward * GATE_CLEAR[0]
    blocked = [*furniture(pen), (float(mouth[0]), float(mouth[1]), GATE_CLEAR[1])]
    placed: list[Placed] = []
    mud = wallow(pen)
    if mud is not None:
        # one pig lies in the wallow
        w = s.child('wallow')
        angle, reach = w.uniform(0.0, math.tau), w.uniform(0.0, mud[2] * 0.4)
        placed.append(_animal(breed, mud[0] + math.cos(angle) * reach, mud[1] + math.sin(angle) * reach, w, ground))
        blocked.append((mud[0], mud[1], breed.radius * 0.9))
    for k, (x, z) in enumerate(_scatter(poly, count - len(placed), breed.radius, blocked, s.child('spread'))):
        placed.append(_animal(breed, x, z, s.child('animal', k), ground))
    return tuple(placed)


def yard_stock(features: Sequence[Placement], seed: int, ground: Ground) -> tuple[Placed, ...]:
    """Hens, and now and then a pig, loose round the farmyard pieces among ``features`` (the dung heaps and wood stacks)."""
    out: list[Placed] = []
    for piece in features:
        if piece.kind not in YARD_HENS:
            continue
        s = Stream(seed, 'yard-stock', piece.kind, piece.x, piece.z)
        low, high = YARD_HENS[piece.kind]
        wanted = [(BREEDS['hens'], s.integer(low, high))]
        if s.chance(YARD_PIG.get(piece.kind, 0.0)):
            wanted.append((BREEDS['pigs'], 1))
        radius = YARD_RADIUS[piece.kind]
        taken: list[Disc] = [(piece.x, piece.z, radius)]
        for breed, count in wanted:
            for j in range(count):
                for _ in range(40):
                    angle, reach = s.uniform(0.0, math.tau), radius + s.uniform(*YARD_REACH)
                    x, z = piece.x + math.cos(angle) * reach, piece.z + math.sin(angle) * reach
                    if all(math.hypot(x - bx, z - bz) >= br + breed.radius for bx, bz, br in taken):
                        taken.append((x, z, breed.radius))
                        out.append(_animal(breed, x, z, s.child(breed.model, j), ground))
                        break
    return tuple(out)
