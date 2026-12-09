"""What moves in the magic shop, as data: which node does what, how far, how fast and when it starts.

The plan is arithmetic over the layouts, with no mesh and no glTF. :func:`motion_plan` gives every moving thing a :class:`Move` and every
hanging piece a :class:`Hang`; :mod:`opengl_towns.heroes.shop.build` makes the nodes the plan names and
:func:`animation` turns the moves into one glTF animation.

Everything loops. The animation is ``DURATION`` seconds long and every period divides it, so each motion is back where it began at the
end. A hanging piece, a swinging sign and a balance are slow, a few degrees; no two pieces of a kind share a phase, and each starts
a different way, so nothing moves in unison. Nothing that carries a collider moves: the collision mesh is the rest pose, and what swings
is out of reach or small.

The parts that move on their own (a pendulum, a ring, a flame) are the ``parts`` of the model that draws them
(:meth:`opengl_towns.frame.Frame.split`); ``PARTS`` says what each does. A piece that hangs by one point moves as a whole: a
pivot node at that point holds it (:class:`Hang`).
"""
from __future__ import annotations

import math
import zlib
from collections import defaultdict
from dataclasses import dataclass

from opengl_towns.heroes.furnishings_shop import SHOP_PIECES
from opengl_towns.heroes.furnishings_workshop_bounds import BOUNDS
from opengl_towns.heroes.furnishings_workshop_shapes import WORKSHOP
from opengl_towns.heroes.shop import pieces  # noqa: F401 - importing registers the pieces
from opengl_towns.heroes.shop.cellar_layout import cellar_layout
from opengl_towns.heroes.shop.layout import Placement, layout
from opengl_towns.heroes.shop.plan import ShopPlan
from opengl_towns.heroes.shop.workshop_layout import workshop_lamps, workshop_layout

__all__ = ['DURATION', 'Hang', 'Move', 'MotionPlan', 'PartMove', 'PARTS', 'MATERIAL_PULSES', 'motion_plan', 'pivot_name', 'light_name']

#: The animation's length in seconds: every period divides it, so the loop closes.
DURATION = 60.0

GOLDEN = 0.6180339887498949

#: The kinds of motion, and what each takes from a :class:`Move`: ``swing`` and ``spin`` turn a node (``amount`` radians each side of rest for a swing),
#: ``bob`` moves it along ``axis`` (``amount`` metres), ``flicker`` and ``pulse`` vary a property (``amount`` of its value, either side) and ``scroll`` slides a texture.
KINDS = ('swing', 'spin', 'bob', 'flicker', 'pulse', 'scroll')


@dataclass(frozen=True)
class Move:
    """One thing moving: the ``target`` (a node, a light's node or a material by its name in the library), the ``channel`` it moves
    and the motion's size, ``period`` in seconds (negative runs it the other way) and ``phase`` in cycles."""

    target: str
    channel: str
    kind: str
    axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    amount: float = 0.0
    period: float = 0.0
    phase: float = 0.0
    #: A flicker's rate range in changes a second, and its seed.
    rate: tuple[float, float] = (3.0, 6.0)
    seed: int = 0
    #: A scroll's velocity in texture widths a second.
    velocity: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class Hang:
    """A piece that hangs by a point ``top`` metres above its origin: a pivot node sits there and holds it."""

    node: str
    top: float


@dataclass(frozen=True)
class PartMove:
    """What one part of a model does, for every node that places the model."""

    kind: str
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    amount: float = 0.0
    period: float = 0.0
    channel: str = ''
    rate: tuple[float, float] = (3.0, 6.0)
    #: Parts of one node that name the same ``sync`` start together: the beam of a balance and the pans that hang from it.
    sync: str = ''


@dataclass(frozen=True)
class MotionPlan:
    hangs: tuple[Hang, ...] = ()
    moves: tuple[Move, ...] = ()

    def targets(self) -> set[str]:
        """The nodes and lights the moves name."""
        return {m.target for m in self.moves if not m.target.startswith('material:')}


def pivot_name(node: str) -> str:
    """The name of the node that holds a hanging piece at its pivot."""
    return node + '-pivot'


def light_name(lamp: str) -> str:
    """The name of the node that carries the lamp ``lamp``."""
    return 'light-' + lamp


def _radians(degrees: float) -> float:
    return math.radians(degrees)


#: How far a pan hangs from the balance's pin, in metres.
SCALES_ARM = 0.15

#: What each part of each model does. The pendulum of the clock, the flames of the fire, the rings of the gyroscope and the rest turn, swing or flicker about their pivots.
PARTS: dict[str, dict[str, PartMove]] = {
    'shop-sign': {'board': PartMove('swing', (1.0, 0.0, 0.0), _radians(4.0), 7.5)},
    'shop_scales': {
        'beam': PartMove('swing', (0.0, 0.0, 1.0), _radians(5.0), 12.0, sync='balance'),
        'pan_left': PartMove('bob', (0.0, 1.0, 0.0), -SCALES_ARM * math.sin(_radians(5.0)), 12.0, 'translation', sync='balance'),
        'pan_right': PartMove('bob', (0.0, 1.0, 0.0), SCALES_ARM * math.sin(_radians(5.0)), 12.0, 'translation', sync='balance'),
    },
    'shop_fire': {'flame%d' % k: PartMove('flicker', amount=0.22, channel='scale', rate=(3.0, 6.0)) for k in range(5)},
    'store_hoist': {'tackle': PartMove('swing', (1.0, 0.0, 0.0), _radians(2.0), 12.0)},
    'ws_clock_bare': {
        'pendulum': PartMove('swing', (0.0, 0.0, 1.0), _radians(7.0), 2.0),
        'gear0': PartMove('spin', period=30.0), 'gear1': PartMove('spin', period=-20.0), 'gear2': PartMove('spin', period=-15.0), 'gear3': PartMove('spin', period=20.0),
        'gear4': PartMove('spin', period=-12.0), 'gear5': PartMove('spin', period=12.0), 'gear6': PartMove('spin', period=-10.0),
    },
    'ws_gyroscope': {'outer': PartMove('spin', (0.0, 1.0, 0.0), period=10.0), 'inner': PartMove('spin', (1.0, 0.0, 0.0), period=-5.0)},
    'ws_armillary': {'rings': PartMove('spin', (0.0, 1.0, 0.0), period=30.0)},
    'ws_orrery': {'arm0': PartMove('spin', (0.0, 1.0, 0.0), period=12.0), 'arm1': PartMove('spin', (0.0, 1.0, 0.0), period=20.0), 'arm2': PartMove('spin', (0.0, 1.0, 0.0), period=30.0)},
    'ws_tesla_coil': {'arc': PartMove('flicker', amount=0.3, channel='scale', rate=(4.0, 8.0))},
    'ws_still_copper': {'bubbles': PartMove('bob', (0.0, 1.0, 0.0), 0.025, 6.0, 'translation')},
    'ws_smoke_globe': {'swirl': PartMove('spin', (0.0, 1.0, 0.0), period=15.0)},
    'ws_crystal_cradle': {'crystals': PartMove('spin', (0.0, 1.0, 0.0), period=-30.0)},
    'ws_automaton': {
        'head': PartMove('swing', (0.0, 1.0, 0.0), 0.45, 20.0),
        'gear_big': PartMove('spin', period=12.0), 'gear_mid': PartMove('spin', period=-12.0), 'gear_small': PartMove('spin', period=10.0),
    },
}

#: How far a hanging piece swings each side, in degrees, and the periods, in seconds, its swings are drawn from.
HANG_SWING = {'lantern': 2.5, 'cage': 3.0, 'skeleton': 2.0, 'dried': 4.0, 'herb': 4.0}
HANG_PERIODS = (10.0, 12.0, 15.0, 20.0, 12.0, 15.0)

#: The workshop kinds that hang by one point and swing, and the piece that turns on its thread instead.
SWINGING_KINDS = ('cage', 'lantern', 'skeleton', 'dried')
TURNING = {'ws_wire_constellation': 30.0}

#: How each emissive material breathes: ``(period, depth)``. A material is shared by every piece drawn with it, so these pulse together.
MATERIAL_PULSES: dict[str, tuple[float, float]] = {
    'ws_glow_violet': (12.0, 0.25), 'ws_glow_amber': (15.0, 0.2), 'ws_glow_teal': (10.0, 0.25), 'ws_glow_green': (20.0, 0.25),
    'glint_violet': (12.0, 0.2), 'glint_amber': (15.0, 0.2), 'glint_teal': (10.0, 0.2), 'glint_green': (20.0, 0.2),
}

#: The water of the sewer slides along the channel: texture widths a second, which over the animation is a whole number.
WATER_VELOCITY = (2.0 / DURATION, 0.0)
WATER_MATERIAL = 'sewer_water'
WATER_TEXTURES = ('pbrMetallicRoughness/baseColorTexture', 'normalTexture', 'occlusionTexture')

#: Lamps that flicker like flame, with their depth and rate; the rest pulse.
FLICKERS: dict[str, tuple[float, tuple[float, float]]] = {
    'shop-fire': (0.35, (3.0, 6.0)), 'workshop-fire': (0.35, (3.0, 6.0)), 'door-left': (0.15, (2.0, 4.0)), 'door-right': (0.15, (2.0, 4.0)),
    'coil-violet': (0.45, (4.0, 8.0)), 'cellar-altar': (0.3, (3.0, 5.0)),
}
#: Lamps that pulse, with their depth and period; any other lamp of the shop, the storeroom and the workshop's ceiling pulses by ``LANTERN_PULSE``, a cellar lantern flickers lightly.
PULSES: dict[str, tuple[float, float]] = {
    'circle-glow': (0.35, 7.5), 'still-green': (0.25, 10.0), 'jar-amber': (0.2, 12.0), 'rune-orange': (0.3, 6.0), 'sewer-glow': (0.3, 12.0), 'sewer-manhole': (0.2, 20.0),
}
LANTERN_PULSE = (0.2, (10.0, 12.0, 15.0, 20.0, 30.0))


def _seed(name: str, seed: int) -> int:
    return zlib.crc32(('%d:%s' % (seed, name)).encode())


class _Phases:
    """Phases in cycles for the members of each group: the golden ratio's multiples, which keep every member far from every other."""

    def __init__(self) -> None:
        self.counts: defaultdict[str, int] = defaultdict(int)

    def __call__(self, group: str) -> float:
        k = self.counts[group]
        self.counts[group] += 1
        return (0.37 + k * GOLDEN) % 1.0


def _hanging(placed: list[tuple[str, str]], phases: _Phases) -> tuple[list[Hang], list[Move]]:
    """The pivots and swings of the hanging pieces, from ``(node, model)`` pairs in layout order."""
    hangs: list[Hang] = []
    moves: list[Move] = []
    for node, model in placed:
        if model in TURNING:
            hangs.append(Hang(node, BOUNDS[model][4]))
            turns = phases.counts[model]
            moves.append(Move(pivot_name(node), 'rotation', 'spin', (0.0, 1.0, 0.0), 0.0, TURNING[model] * (-1 if turns % 2 else 1), phases(model)))
            continue
        kind = _hang_kind(model)
        if kind is None:
            continue
        top = BOUNDS[model][4] if model in BOUNDS else SHOP_PIECES[model].size[1]
        hangs.append(Hang(node, top))
        k = len(hangs)
        heading = (k * GOLDEN % 1.0) * math.pi
        moves.append(Move(pivot_name(node), 'rotation', 'swing', (math.cos(heading), 0.0, math.sin(heading)), _radians(HANG_SWING[kind]), HANG_PERIODS[k % len(HANG_PERIODS)], phases('hang')))
    return hangs, moves


def _hang_kind(model: str) -> str | None:
    if model in WORKSHOP:
        record = WORKSHOP[model]
        return record.kind if record.rests == 'hanging' and record.kind in SWINGING_KINDS else None
    if model.startswith('lantern_'):
        return 'lantern'
    if model == 'herb_bundle':
        return 'herb'
    return None


def _lights(plan: ShopPlan, seed: int, phases: _Phases) -> list[Move]:
    lamps = [lamp.name for lamp in plan.lanterns() if lamp.level == 0] + [lamp.name for lamp in workshop_lamps(plan)] + [lamp.name for lamp in plan.cellar.lanterns()]
    moves: list[Move] = []
    for name in dict.fromkeys(lamps):
        node = light_name(name)
        if name in FLICKERS:
            depth, rate = FLICKERS[name]
            moves.append(Move(node, 'intensity', 'flicker', amount=depth, rate=rate, seed=_seed(name, seed)))
        elif name in PULSES:
            depth, period = PULSES[name]
            moves.append(Move(node, 'intensity', 'pulse', amount=depth, period=period, phase=phases('lamp')))
        elif name.startswith('cellar-'):
            moves.append(Move(node, 'intensity', 'flicker', amount=0.15, rate=(2.0, 4.0), seed=_seed(name, seed)))
        else:
            depth, periods = LANTERN_PULSE
            period = periods[sum(1 for m in moves if m.kind == 'pulse' and m.amount == depth) % len(periods)]
            moves.append(Move(node, 'intensity', 'pulse', amount=depth, period=period, phase=phases('lamp')))
    return moves


def _part_moves(nodes: list[tuple[str, str]], phases: _Phases, seed: int) -> list[Move]:
    """The moves of the parts of every node that places a model with parts, from ``(node, model)`` pairs."""
    moves: list[Move] = []
    for node, model in nodes:
        synced: dict[str, float] = {}
        for part, spec in PARTS.get(model, {}).items():
            name = '%s-%s' % (node, part)
            group = spec.sync or part
            if group not in synced:
                synced[group] = phases('%s/%s' % (model, group))
            phase = synced[group]
            channel = spec.channel or ('rotation' if spec.kind in ('swing', 'spin') else 'translation')
            moves.append(Move(name, channel, spec.kind, spec.axis, spec.amount, spec.period, phase, spec.rate, _seed(name, seed)))
    return moves


def motion_plan(plan: ShopPlan, seed: int = 7) -> MotionPlan:
    """Everything that moves in the shop built from ``plan`` and ``seed``: lights, hanging pieces, parts, the glow of the emissive materials and the water."""
    phases = _Phases()
    placements: list[Placement] = [*layout(plan, seed), *_workshop(plan), *_cellar(plan, seed)]
    pairs = [(p.node, p.name) for p in placements]
    pairs += [('sign', 'shop-sign'), ('workshop-fire-logs', 'shop_fire'), ('door-lantern-violet', 'lantern_violet'), ('door-lantern-green', 'lantern_green')]
    hangs, hang_moves = _hanging(pairs, phases)
    moves = [*_lights(plan, seed, phases), *hang_moves, *_part_moves(pairs, phases, seed)]
    for material, (period, depth) in MATERIAL_PULSES.items():
        moves.append(Move('material:' + material, 'emissive', 'pulse', amount=depth, period=period, phase=phases('material')))
    for texture in WATER_TEXTURES:
        moves.append(Move('material:%s/%s' % (WATER_MATERIAL, texture), 'texture', 'scroll', velocity=WATER_VELOCITY))
    return MotionPlan(tuple(hangs), tuple(moves))


def _workshop(plan: ShopPlan) -> list[Placement]:
    return [Placement(p.name, p.x, p.y, p.z, p.yaw, 'workshop', p.node, p.solid) for p in workshop_layout(plan)]


def _cellar(plan: ShopPlan, seed: int) -> list[Placement]:
    return [Placement(p.name, p.x, p.y, p.z, p.yaw, 'cellar', p.node, p.solid) for p in cellar_layout(plan, seed)]

