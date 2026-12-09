"""The registry of the magic shop's furnishings, and the strange components that stand on its shelves.

A piece is a function that draws a model at the origin of a :class:`~opengl_towns.frame.Frame`, as in
:mod:`opengl_towns.heroes.furnishings_base`. Pieces that can be bought or sold are items: :func:`item` registers one with the facts a game
reads from the node that places it (``extras.item``: name, kind, price and tags). The shop's own registry is ``SHOP_PIECES``; its models are
built by :func:`shop_model`, each at three levels, the coarsest a single box.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import Furnishing, bar, box, revolve
from opengl_towns.heroes.model import Model, build_model
from opengl_towns.materials import MaterialLibrary

__all__ = ['SHOP_PIECES', 'SHOP_ITEMS', 'Item', 'piece', 'item', 'shop_model', 'sphere', 'LEVELS']

#: The levels every piece is built at.
LEVELS = (0, 1, 2)


@dataclass(frozen=True)
class Item:
    """What a game reads of something that can be bought or sold: its kind, display name, price in copper and tags."""

    kind: str
    name: str
    price: int
    tags: tuple[str, ...] = field(default_factory=tuple)


#: Every piece of the shop by name.
SHOP_PIECES: dict[str, Furnishing] = {}
#: The pieces that are items, by name.
SHOP_ITEMS: dict[str, Item] = {}


def piece(name: str, size: tuple[float, float, float], notes: str) -> Callable[[Callable[[Frame], None]], Callable[[Frame], None]]:
    """Register the decorated builder as the piece ``name`` of the given size (width, height, depth)."""

    def register(build: Callable[[Frame], None]) -> Callable[[Frame], None]:
        if name in SHOP_PIECES:
            raise ValueError('piece %r is registered twice' % name)
        SHOP_PIECES[name] = Furnishing(name, build, size, notes)
        return build

    return register


def item(name: str, size: tuple[float, float, float], display: str, price: int, tags: Sequence[str], mass: str, notes: str = '') -> Callable[[Callable[[Frame], None]], Callable[[Frame], None]]:
    """Register the decorated builder as an item: a piece that is also for sale.

    ``mass`` is the material of the single box the coarsest level is drawn as. A level 0 or 1 builder draws the item standing on the floor
    and centred on its footprint.
    """

    def register(build: Callable[[Frame], None]) -> Callable[[Frame], None]:
        w, h, d = size

        def drawn(frame: Frame) -> None:
            if frame.detail >= 2:
                frame.box(mass, np.array([-w / 2, 0.0, -d / 2]), np.eye(3), (w, h, d), faces='xXYzZ')
                return
            build(frame)

        piece(name, size, notes or display)(drawn)
        SHOP_ITEMS[name] = Item(name, display, price, tuple(tags))
        return build

    return register


def shop_model(library: MaterialLibrary, name: str) -> Model:
    """The piece ``name`` built at levels 0, 1 and 2."""
    return build_model(library, name, SHOP_PIECES[name].build, levels=LEVELS)


def sphere(f: Frame, material: str, centre: Sequence[float], radius: float, count: int = 10, *, squash: float = 1.0) -> None:
    """A ball of ``radius`` about ``centre``, ``squash`` times as tall as it is wide."""
    rings = 4 if f.detail == 0 else 3
    cx, cy, cz = centre
    profile = [(radius * math.sin(math.pi * k / rings), -radius * squash * math.cos(math.pi * k / rings)) for k in range(rings + 1)]
    revolve(f, material, (cx, cy, cz), profile, count if f.detail == 0 else max(5, count // 2))


def glass_jar(f: Frame, x: float, y: float, z: float, radius: float, height: float, liquid: str, *, lid: str = 'oak_mid', fill: float = 0.82,
              label: str | None = 'label_neat') -> None:
    """A jar of clear glass with a cork lid, filled to ``fill`` of its height with ``liquid`` and wearing a paper ``label`` on its front."""
    n = 12 if f.detail == 0 else 7
    r, h = radius, height
    revolve(f, 'jar_glass', (x, y, z), [(0.0, 0.0), (r * 0.9, 0.0), (r, h * 0.08), (r, h * 0.8), (r * 0.7, h * 0.92), (r * 0.62, h * 0.96), (r * 0.62, h)], n)
    revolve(f, liquid, (x, y + 0.004, z), [(0.0, 0.0), (r * 0.9, 0.0), (r * 0.96, h * 0.08), (r * 0.96, h * fill), (0.0, h * fill)], n)
    if lid and f.detail == 0:
        revolve(f, lid, (x, y + h - 0.004, z), [(r * 0.66, 0.0), (r * 0.66, h * 0.1), (0.0, h * 0.1)], n)
    if label and f.detail == 0:
        half = r * 0.62
        zf = z + r * 0.985
        f.quad(label, (x - half, y + h * 0.3, zf), (x + half, y + h * 0.3, zf), (x + half, y + h * 0.3 + 2 * half / 0.8, zf), (x - half, y + h * 0.3 + 2 * half / 0.8, zf),
               uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])


def vial(f: Frame, x: float, y: float, z: float, liquid: str, *, radius: float = 0.022, height: float = 0.12) -> None:
    """A small stoppered vial of a glowing liquid."""
    n = 8 if f.detail == 0 else 5
    r, h = radius, height
    revolve(f, 'jar_glass', (x, y, z), [(0.0, 0.0), (r, 0.0), (r, h * 0.62), (r * 0.5, h * 0.78), (r * 0.42, h * 0.95), (r * 0.5, h), (0.0, h)], n)
    revolve(f, liquid, (x, y + 0.003, z), [(0.0, 0.0), (r * 0.88, 0.0), (r * 0.88, h * 0.56), (0.0, h * 0.58)], n)
    if f.detail == 0:
        revolve(f, 'oak_mid', (x, y + h - 0.004, z), [(r * 0.4, 0.0), (r * 0.4, h * 0.12), (0.0, h * 0.12)], 6)


# ------------------------------------------------------------------------------------------------ the components


@item('eye_jar', (0.11, 0.2, 0.11), 'Jar of preserved eyes', 45, ('component', 'eye', 'preserved'), 'glass_clear', 'a jar of green brine with three eyes looking out')
def eye_jar(f: Frame) -> None:
    glass_jar(f, 0.0, 0.0, 0.0, 0.055, 0.2, 'liquid_green', fill=0.88)
    for k, (dx, dy, dz) in enumerate(((0.0, 0.07, 0.0), (0.025, 0.12, 0.012), (-0.02, 0.15, -0.01))):
        sphere(f, 'eyeball', (dx, dy, dz), 0.022)
        if f.detail == 0:
            sphere(f, 'glint_green' if k % 2 else 'glint_amber', (dx * 0.9, dy, dz + 0.017), 0.012, 6)


@item('jar_odd', (0.11, 0.2, 0.11), 'Jar, label in another hand', 1, ('component', 'unlabelled', 'unknown'), 'jar_glass', 'a jar of dark violet liquid with a pale thing in it, its label in a tall angular hand')
def jar_odd(f: Frame) -> None:
    glass_jar(f, 0.0, 0.0, 0.0, 0.055, 0.2, 'liquid_violet', fill=0.9, label='label_spiky')
    sphere(f, 'fur_dark', (0.0, 0.1, 0.0), 0.03, 8)
    if f.detail == 0:
        sphere(f, 'glint_green', (0.0, 0.11, 0.028), 0.008, 5)


@item('monkey_head', (0.14, 0.17, 0.1), 'Shrunken monkey head', 120, ('component', 'monkey', 'cursed'), 'skin_dried', 'a dried head on a cord, the lips sewn shut')
def monkey_head(f: Frame) -> None:
    sphere(f, 'skin_dried', (0.0, 0.1, 0.0), 0.05, 10, squash=1.15)
    box(f, 'fur_dark', (-0.052, 0.14, -0.052), (0.052, 0.17, 0.052), bevel=0.01)
    for sx in (-1.0, 1.0):
        sphere(f, 'skin_dried', (sx * 0.055, 0.1, 0.0), 0.016, 6)
        if f.detail == 0:
            sphere(f, 'plain_dark', (sx * 0.02, 0.115, 0.043), 0.008, 5)
    if f.detail == 0:
        box(f, 'bone', (-0.025, 0.063, 0.045), (0.025, 0.071, 0.05))
        bar(f, 'rope_silk', (0.0, 0.0, 0.0), (0.0, 0.05, 0.0), 0.01, 0.01)
    box(f, 'oak_dark', (-0.04, 0.0, -0.04), (0.04, 0.03, 0.04), bevel=0.005)


@item('vial_teal', (0.044, 0.12, 0.044), 'Vial of teal shimmer', 30, ('potion', 'shimmer'), 'glint_teal', 'a vial of a liquid that shimmers teal')
def vial_teal(f: Frame) -> None:
    vial(f, 0.0, 0.0, 0.0, 'liquid_teal')


@item('vial_violet', (0.044, 0.12, 0.044), 'Vial of violet shimmer', 38, ('potion', 'shimmer'), 'glint_violet', 'a vial of a liquid that shimmers violet')
def vial_violet(f: Frame) -> None:
    vial(f, 0.0, 0.0, 0.0, 'liquid_violet')


@item('vial_amber', (0.044, 0.12, 0.044), 'Vial of amber shimmer', 25, ('potion', 'shimmer'), 'glint_amber', 'a vial of a liquid that shimmers amber')
def vial_amber(f: Frame) -> None:
    vial(f, 0.0, 0.0, 0.0, 'liquid_amber')


@item('vial_green', (0.044, 0.12, 0.044), 'Vial of green shimmer', 34, ('potion', 'shimmer'), 'glint_green', 'a vial of a liquid that shimmers green')
def vial_green(f: Frame) -> None:
    vial(f, 0.0, 0.0, 0.0, 'liquid_green')


@item('guano_bowl', (0.22, 0.1, 0.22), 'Bowl of bat guano', 6, ('component', 'bat', 'reagent'), 'clay_pot', 'a clay bowl heaped with dark balls')
def guano_bowl(f: Frame) -> None:
    n = 12 if f.detail == 0 else 7
    r, h = 0.11, 0.06
    revolve(f, 'clay_pot', (0.0, 0.0, 0.0), [(r * 0.4, 0.0), (r * 0.72, h * 0.35), (r, h), (r * 0.9, h), (r * 0.62, h * 0.4)], n)
    stream = np.random.default_rng(3)
    for _k in range(12 if f.detail == 0 else 6):
        a = stream.uniform(0, 2 * math.pi)
        d = stream.uniform(0, r * 0.62)
        sphere(f, 'guano', (d * math.cos(a), h * 0.55 + 0.02 * (1 - d / r), d * math.sin(a)), 0.026, 6)


@item('mandrake_root', (0.17, 0.22, 0.07), 'Mandrake root', 80, ('component', 'plant', 'scream'), 'root', 'a forked root shaped like a small person')
def mandrake_root(f: Frame) -> None:
    sphere(f, 'root', (0.0, 0.17, 0.0), 0.035, 8, squash=1.2)
    box(f, 'root', (-0.03, 0.07, -0.025), (0.03, 0.14, 0.025), bevel=0.01)
    for sx in (-1.0, 1.0):
        bar(f, 'root', (sx * 0.02, 0.08, 0.0), (sx * 0.035, 0.0, 0.01), 0.025, 0.02)
        bar(f, 'root', (sx * 0.03, 0.13, 0.0), (sx * 0.075, 0.07, 0.02), 0.018, 0.016)
    for k in range(3):
        bar(f, 'leaf_dark', (0.0, 0.2, 0.0), (-0.03 + k * 0.03, 0.22, 0.0), 0.014, 0.005)


@item('dried_frogs', (0.24, 0.03, 0.15), 'Dried frogs, a string', 12, ('component', 'frog'), 'frog_dried', 'three flattened frogs strung on a cord')
def dried_frogs(f: Frame) -> None:
    for k in range(3):
        x = -0.065 + k * 0.065
        box(f, 'frog_dried', (x - 0.025, 0.0, -0.05), (x + 0.025, 0.014, 0.05), bevel=0.004)
        sphere(f, 'frog_dried', (x, 0.012, 0.056), 0.016, 6)
        for sx in (-1.0, 1.0):
            bar(f, 'frog_dried', (x + sx * 0.02, 0.01, 0.03), (x + sx * 0.05, 0.01, 0.06), 0.012, 0.006)
            bar(f, 'frog_dried', (x + sx * 0.02, 0.01, -0.04), (x + sx * 0.045, 0.01, -0.075), 0.012, 0.006)
    bar(f, 'rope_silk', (-0.1, 0.014, 0.0), (0.1, 0.014, 0.0), 0.006, 0.006)


@item('newt_jar', (0.1, 0.16, 0.1), 'Jar of newts', 18, ('component', 'newt', 'preserved'), 'glass_clear', 'a jar of spirits with a newt coiled in it')
def newt_jar(f: Frame) -> None:
    glass_jar(f, 0.0, 0.0, 0.0, 0.05, 0.16, 'liquid_amber')
    for k in range(5):
        a = k * 1.1
        sphere(f, 'newt', (0.025 * math.cos(a), 0.04 + 0.018 * k, 0.025 * math.sin(a)), 0.014, 6)
    sphere(f, 'newt', (0.03, 0.14, 0.0), 0.016, 6)


@item('spider_bundle', (0.14, 0.2, 0.14), 'Bundle of dried spiders', 22, ('component', 'spider'), 'bone', 'spiders tied head to heel on a stick')
def spider_bundle(f: Frame) -> None:
    bar(f, 'oak_dark', (0.0, 0.0, 0.0), (0.0, 0.2, 0.0), 0.012, 0.012)
    for k in range(8):
        a = k * 0.8
        y = 0.04 + 0.02 * k
        sphere(f, 'crow', (0.03 * math.cos(a), y, 0.03 * math.sin(a)), 0.016, 6)
        if f.detail == 0:
            for s in range(4):
                bar(f, 'crow', (0.03 * math.cos(a), y, 0.03 * math.sin(a)), (0.06 * math.cos(a + 0.3 * s - 0.5), y - 0.015, 0.06 * math.sin(a + 0.3 * s - 0.5)), 0.004, 0.004)


@item('teeth_dish', (0.15, 0.07, 0.15), 'Dish of teeth and small bones', 15, ('component', 'bone'), 'bone', 'a brass dish of teeth, knucklebones and a few small skulls')
def teeth_dish(f: Frame) -> None:
    revolve(f, 'brass', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.04, 0.0), (0.075, 0.03), (0.075, 0.035), (0.0, 0.035)], 12 if f.detail == 0 else 7)
    rng = np.random.default_rng(11)
    for _k in range(14 if f.detail == 0 else 6):
        a, d = rng.uniform(0, 6.28), rng.uniform(0.0, 0.055)
        box(f, 'bone', (d * math.cos(a) - 0.008, 0.03, d * math.sin(a) - 0.008), (d * math.cos(a) + 0.008, 0.042, d * math.sin(a) + 0.008), bevel=0.003)
    sphere(f, 'bone', (0.0, 0.05, 0.0), 0.02, 7)


@item('feather_cup', (0.1, 0.28, 0.1), 'Cup of raven feathers', 14, ('component', 'feather'), 'crow', 'a pewter cup with a bunch of long black feathers')
def feather_cup(f: Frame) -> None:
    revolve(f, 'pewter', (0.0, 0.0, 0.0), [(0.03, 0.0), (0.04, 0.012), (0.045, 0.07), (0.04, 0.07), (0.034, 0.012)], 9 if f.detail == 0 else 6)
    for k in range(7 if f.detail == 0 else 4):
        a = k * 0.9
        bar(f, 'crow', (0.0, 0.05, 0.0), (0.04 * math.cos(a), 0.27, 0.04 * math.sin(a)), 0.016, 0.003)


@item('bottled_light', (0.1, 0.2, 0.1), 'Bottled light', 160, ('component', 'light', 'rare'), 'glint_amber', 'a corked bottle with a pale flame trapped in it')
def bottled_light(f: Frame) -> None:
    glass_jar(f, 0.0, 0.0, 0.0, 0.05, 0.2, 'jar_glass', fill=0.8, lid='oak_mid')
    sphere(f, 'light_orb', (0.0, 0.1, 0.0), 0.032, 8, squash=1.3)


@item('crystal_cluster', (0.14, 0.16, 0.12), 'Crystal cluster', 70, ('component', 'crystal'), 'crystal_violet', 'a fist of violet crystals on a dark stone')
def crystal_cluster(f: Frame) -> None:
    box(f, 'stone_dark', (-0.06, 0.0, -0.05), (0.06, 0.03, 0.05), bevel=0.008)
    rng = np.random.default_rng(5)
    for k in range(7):
        x, z = rng.uniform(-0.045, 0.045), rng.uniform(-0.035, 0.035)
        h = rng.uniform(0.07, 0.15)
        lean = rng.uniform(-0.03, 0.03)
        bar(f, 'crystal_violet' if k % 3 else 'crystal_teal', (x, 0.02, z), (x + lean, 0.02 + h, z), 0.024, 0.024)
        if f.detail == 0:
            bar(f, 'crystal_violet', (x + lean, 0.02 + h, z), (x + lean, 0.03 + h, z), 0.012, 0.012)


@item('seed_sack', (0.22, 0.2, 0.18), 'Sack of strange seeds', 28, ('component', 'seed'), 'sack', 'an open sack of seeds, some of which are moving')
def seed_sack(f: Frame) -> None:
    revolve(f, 'sack', (0.0, 0.0, 0.0), [(0.07, 0.0), (0.1, 0.05), (0.1, 0.12), (0.085, 0.17), (0.09, 0.2), (0.07, 0.2), (0.0, 0.14)], 10 if f.detail == 0 else 6)
    rng = np.random.default_rng(9)
    for _k in range(10 if f.detail == 0 else 4):
        sphere(f, 'glint_green', (rng.uniform(-0.05, 0.05), 0.16 + rng.uniform(0, 0.02), rng.uniform(-0.05, 0.05)), 0.01, 5)


@item('bat_wings', (0.2, 0.03, 0.15), 'Pair of bat wings', 9, ('component', 'bat'), 'fur_dark', 'two folded bat wings tied with thread')
def bat_wings(f: Frame) -> None:
    for sz in (-1.0, 1.0):
        box(f, 'fur_dark', (-0.1, 0.0, sz * 0.035 - 0.03), (0.1, 0.012, sz * 0.035 + 0.03), bevel=0.003)
        bar(f, 'bone', (-0.1, 0.012, sz * 0.035), (0.1, 0.014, sz * 0.05), 0.006, 0.006)
    box(f, 'rope_silk', (-0.01, 0.0, -0.075), (0.01, 0.03, 0.075))


@item('toad_jar', (0.13, 0.2, 0.13), 'Jar with something moving', 65, ('component', 'live', 'unknown'), 'glass_clear', 'a jar with a pale thing in it that is never quite where it was')
def toad_jar(f: Frame) -> None:
    glass_jar(f, 0.0, 0.0, 0.0, 0.065, 0.2, 'liquid_violet', fill=0.9)
    sphere(f, 'frog_dried', (0.0, 0.08, 0.0), 0.04, 8, squash=0.8)
    for k in range(5):
        a = k * 1.25
        bar(f, 'frog_dried', (0.0, 0.08, 0.0), (0.05 * math.cos(a), 0.12 + 0.02 * k, 0.05 * math.sin(a)), 0.01, 0.01)
    sphere(f, 'eyeball', (0.02, 0.09, 0.035), 0.012, 6)


@item('skull_candle', (0.12, 0.22, 0.12), 'Skull candle', 20, ('candle', 'skull'), 'bone', 'a small skull with a green candle melted into it')
def skull_candle(f: Frame) -> None:
    sphere(f, 'bone', (0.0, 0.05, 0.0), 0.05, 10, squash=0.95)
    box(f, 'bone', (-0.03, 0.0, -0.02), (0.03, 0.03, 0.045), bevel=0.006)
    if f.detail == 0:
        for sx in (-1.0, 1.0):
            sphere(f, 'plain_dark', (sx * 0.02, 0.06, 0.042), 0.013, 6)
    revolve(f, 'wax_green', (0.0, 0.085, 0.0), [(0.022, 0.0), (0.022, 0.12), (0.0, 0.122)], 8 if f.detail == 0 else 5)
    if f.detail == 0:
        revolve(f, 'flame_green', (0.0, 0.207, 0.0), [(0.0, 0.0), (0.008, 0.005), (0.011, 0.016), (0.006, 0.03), (0.0, 0.045)], 6)


@item('candle_violet', (0.05, 0.14, 0.05), 'Violet candle', 4, ('candle',), 'wax_violet', 'a candle that burns violet')
def candle_violet(f: Frame) -> None:
    revolve(f, 'wax_violet', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.022, 0.0), (0.02, 0.1), (0.0, 0.102)], 8 if f.detail == 0 else 5)
    if f.detail == 0:
        revolve(f, 'flame_violet', (0.0, 0.1, 0.0), [(0.0, 0.0), (0.008, 0.005), (0.011, 0.016), (0.006, 0.03), (0.0, 0.045)], 6)


@item('mortar_pestle', (0.16, 0.12, 0.16), 'Mortar and pestle', 30, ('tool',), 'stone_dark', 'a black stone mortar with a stained pestle')
def mortar_pestle(f: Frame) -> None:
    revolve(f, 'stone_dark', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.05, 0.0), (0.075, 0.03), (0.08, 0.075), (0.065, 0.075), (0.05, 0.03), (0.0, 0.025)], 12 if f.detail == 0 else 7)
    bar(f, 'stone_dark', (0.0, 0.03, 0.0), (0.03, 0.12, -0.02), 0.026, 0.026)


@item('horn_cup', (0.1, 0.18, 0.1), 'Horn of something', 40, ('component', 'horn'), 'bone', 'a curled horn on a brass foot')
def horn_cup(f: Frame) -> None:
    box(f, 'brass', (-0.04, 0.0, -0.04), (0.04, 0.02, 0.04), bevel=0.005)
    for k in range(6):
        t = k / 5.0
        bar(f, 'bone', (0.03 * math.sin(t * 3.0), 0.02 + 0.15 * t, 0.0), (0.03 * math.sin((t + 0.18) * 3.0), 0.02 + 0.15 * (t + 0.18), 0.0), 0.04 * (1.0 - 0.6 * t), 0.04 * (1.0 - 0.6 * t))


@item('stuffed_raven', (0.16, 0.44, 0.29), 'Stuffed raven', 90, ('creature', 'raven'), 'crow', 'a raven on a turned perch, one glass eye')
def stuffed_raven(f: Frame) -> None:
    box(f, 'oak_dark', (-0.08, 0.0, -0.08), (0.08, 0.02, 0.08), bevel=0.006)
    bar(f, 'oak_dark', (0.0, 0.02, 0.0), (0.0, 0.2, 0.0), 0.025, 0.025)
    bar(f, 'oak_dark', (-0.07, 0.2, 0.0), (0.07, 0.2, 0.0), 0.02, 0.02)
    revolve(f, 'crow', (0.0, 0.22, 0.0), [(0.0, 0.0), (0.045, 0.03), (0.055, 0.1), (0.035, 0.2), (0.0, 0.22)], 9 if f.detail == 0 else 5)
    sphere(f, 'crow', (0.0, 0.4, 0.04), 0.035, 8)
    box(f, 'bone', (-0.012, 0.385, 0.07), (0.012, 0.4, 0.12), bevel=0.003)
    bar(f, 'crow', (0.0, 0.25, -0.03), (0.0, 0.2, -0.17), 0.05, 0.012)
    if f.detail == 0:
        sphere(f, 'glint_amber', (0.028, 0.405, 0.062), 0.009, 5)


@item('herb_bundle', (0.12, 0.35, 0.12), 'Hanging herbs', 3, ('component', 'herb'), 'leaf_dark', 'a bunch of dried herbs hung by a cord')
def herb_bundle(f: Frame) -> None:
    bar(f, 'rope_silk', (0.0, 0.3, 0.0), (0.0, 0.35, 0.0), 0.008, 0.008)
    for k in range(9 if f.detail == 0 else 4):
        a = k * 0.7
        bar(f, 'leaf_dark' if k % 2 else 'hay', (0.0, 0.3, 0.0), (0.05 * math.cos(a), 0.0, 0.05 * math.sin(a)), 0.02, 0.01)
