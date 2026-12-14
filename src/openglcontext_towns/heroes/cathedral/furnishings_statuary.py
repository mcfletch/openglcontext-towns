"""The statues of the elvish cathedral: the generated figures of :mod:`~openglcontext_towns.heroes.cathedral.statuary`, each on a moulded plinth of its own."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.pieces import piece
from openglcontext_towns.heroes.cathedral.statuary import carve, statue_levels
from openglcontext_towns.heroes.furnishings_workshop_shapes import skin

__all__ = ['statue_on_plinth']

CARVED = 'marble_carved'
#: The segments round a plinth at each level of detail.
_ROUND = (40, 20, 8)


def _plinth(f: Frame, radii: tuple[float, float], height: float) -> None:
    """An oval plinth of the radii ``(x, z)``: a spreading foot, a waisted shaft and a moulded top that is flat where the figure stands."""
    rim = min(0.12, 0.2 * height)
    profile = [(1.08, 0.0), (1.08, 0.6 * rim), (0.98, rim), (0.9, 1.6 * rim), (0.88, height - 1.8 * rim), (0.96, height - rim), (1.06, height - 0.7 * rim), (1.06, height), (0.0, height)]
    if f.detail == 2:
        profile = [(1.08, 0.0), (0.9, rim), (0.9, height - rim), (1.06, height), (0.0, height)]
    theta = np.linspace(0.0, 2.0 * math.pi, _ROUND[min(f.detail, 2)] + 1)
    grid = np.zeros((len(theta), len(profile), 3))
    for j, (reach, y) in enumerate(profile):
        grid[:, j] = np.stack([radii[0] * reach * np.cos(theta), np.full(len(theta), y), radii[1] * reach * np.sin(theta)], axis=1)
    skin(f, CARVED, grid, around=((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)), closed=True)


def statue_on_plinth(f: Frame, name: str, *, height: float, plinth: float, finest: int = 0) -> None:
    """The figure ``name``, ``height`` metres tall, on a plinth ``plinth`` metres high sized to the figure's own base.

    ``finest`` is the level of the figure drawn at the piece's finest detail, for one that is small enough to do without the first.
    """
    levels = statue_levels(name)
    surface = levels[min(finest + f.detail, len(levels) - 1)]
    whole = levels[0].positions
    scale = height / float(np.ptp(whole[:, 1]))
    base = whole[whole[:, 1] < whole[:, 1].min() + 0.03 * np.ptp(whole[:, 1])]
    radii = (float(np.abs(base[:, 0]).max()) * scale, float(np.abs(base[:, 2]).max()) * scale)
    _plinth(f, radii, plinth)
    carve(f, surface, height=height, base=plinth)


@piece('elf_statue_goddess_high', (1.55, 4.8, 1.74), 'the Silver Huntress 3.8 m high, a flowering bough held to her breast and a crescent on her brow, on a plinth 1 m high',
       kind='statue', budget=51000, tags=('deity', 'goddess'))
def goddess_high(f: Frame) -> None:
    statue_on_plinth(f, 'goddess', height=3.8, plinth=1.0)


@piece('elf_statue_goddess_small', (0.37, 1.05, 0.41), 'the Silver Huntress 0.9 m high on a low plinth, small enough for a niche', kind='statue', budget=10700, tags=('deity', 'goddess'))
def goddess_small(f: Frame) -> None:
    statue_on_plinth(f, 'goddess', height=0.9, plinth=0.15, finest=1)


@piece('elf_statue_priestess', (0.8, 2.35, 0.64), 'an elf of her train, veiled to the ground, her eyes closed and her hands together, on a plinth 0.3 m high', kind='statue', budget=12700,
       tags=('deity', 'attendant'))
def priestess(f: Frame) -> None:
    statue_on_plinth(f, 'priestess', height=2.05, plinth=0.3)


@piece('elf_statue_acolyte', (0.87, 2.25, 0.91), 'an elf of her train, hooded, an offering bowl in his hands, on a plinth 0.3 m high', kind='statue', budget=12700, tags=('deity', 'attendant'))
def acolyte(f: Frame) -> None:
    statue_on_plinth(f, 'acolyte', height=1.95, plinth=0.3)


@piece('elf_statue_stag', (1.87, 2.55, 1.39), 'the white stag of the legends, its head raised, on a plinth 0.35 m high', kind='statue', budget=12700, tags=('deity', 'stag'))
def stag(f: Frame) -> None:
    statue_on_plinth(f, 'stag', height=2.2, plinth=0.35)
