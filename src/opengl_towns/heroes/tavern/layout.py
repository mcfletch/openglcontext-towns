"""Where each furnishing of the Wyvern's Nest stands, as data: a name, a position, a turn, and the room it belongs to.

The layout is a list of :class:`Placement` records derived from the :class:`~opengl_towns.heroes.tavern.plan.TavernPlan`, with no
mesh and no document, so the rules (no table in the doorway, a settle at the back of every alcove, a curtain across its mouth) are
tested as arithmetic. ``build`` turns each record into a node of the document.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from opengl_towns.heroes.tavern.annex import Annex
from opengl_towns.heroes.tavern.hearth import COUNTER
from opengl_towns.heroes.tavern.inside import wall_gaps
from opengl_towns.heroes.tavern.plan import TavernPlan, separation, wrap
from opengl_towns.heroes.tavern.upstairs import room_angles
from opengl_towns.heroes.trophy_mount import AXE_AT, BASE, BOARD_FRONT, KIT_AT, LAMP_AT, STACK_RADIUS

__all__ = ['Placement', 'Lamp', 'layout', 'lamps', 'tapestry_angles']


@dataclass(frozen=True)
class Placement:
    """One furnishing: the model's name, where its origin stands, the turn about +y, and the room."""

    name: str
    x: float
    y: float
    z: float
    yaw: float = 0.0
    room: str = 'common'


@dataclass(frozen=True)
class Lamp:
    """One punctual light: where, its colour, its intensity in candela, its range and the room it lights."""

    name: str
    x: float
    y: float
    z: float
    color: tuple[float, float, float]
    intensity: float
    range: float
    room: str = 'common'


#: The height the chain of a hanging fixture reaches above its model's origin (see ``chandelier_wheel``, ``lantern_hanging``, ``pot_rack``).
CHAIN_TOP = 3.4
FIRE = (1.0, 0.58, 0.28)
CANDLE = (1.0, 0.72, 0.4)


def _at(radius: float, angle: float) -> tuple[float, float]:
    return radius * math.sin(angle), radius * math.cos(angle)


def facing_centre(angle: float) -> float:
    """The yaw that turns a model's front (+z) toward the axis from the wall at ``angle``."""
    return angle + math.pi


def tapestry_angles(plan: TavernPlan) -> list[float]:
    """The angles round the wall that are clear of every opening, the stair and the door, at 9 degree steps."""
    blocked = [(g.a0 + g.a1) / 2.0 for g in wall_gaps(plan)]
    half = [(g.a1 - g.a0) / 2.0 + math.radians(7.0) for g in wall_gaps(plan)]
    stair = (plan.stair[0] + plan.stair[1]) / 2.0
    out = []
    for k in range(40):
        angle = wrap(math.radians(4.5) + k * math.radians(9.0))
        if any(separation(angle, c) < h for c, h in zip(blocked, half)) or separation(angle, stair) < math.radians(28.0):
            continue
        out.append(angle)
    return out


def layout(plan: TavernPlan) -> list[Placement]:
    """Every furnishing, room by room."""
    out: list[Placement] = []
    out += _common_room(plan)
    out += _trophies(plan)
    out += _alcoves(plan)
    out += _gallery(plan)
    out += _upstairs(plan)
    out += _annex()
    out += _iron(plan)
    out += _outside(plan)
    return out


def _common_room(plan: TavernPlan) -> list[Placement]:
    out: list[Placement] = []
    for t in plan.tables():
        out.append(Placement('trestle_table', t.x, 0.0, t.z, t.yaw))
        for side, offset in ((1, 0.72), (-1, -0.72)):
            bx, bz = t.x + offset * math.sin(t.yaw), t.z + offset * math.cos(t.yaw)
            out.append(Placement('bench', bx, 0.0, bz, t.yaw + (math.pi if side > 0 else 0.0)))
    # what is on the tables: trenchers at each end and, on every second table, the tankards, and dice on every third
    for k, t in enumerate(plan.tables()):
        along = (math.cos(t.yaw), -math.sin(t.yaw))
        for sign in (-1, 1):
            out.append(Placement('trenchers', t.x + sign * 0.7 * along[0], 0.78, t.z + sign * 0.7 * along[1], t.yaw + (0.1 if sign > 0 else math.pi)))
        if k % 2 == 0:
            out.append(Placement('tankards', t.x, 0.78, t.z, t.yaw))
        if k % 3 == 0:
            out.append(Placement('dice_and_cups', t.x + 0.2 * along[0], 0.78, t.z + 0.2 * along[1], 0.6))
    # stools along the customers' face of the bar
    for k, x in enumerate((-3.3, -2.0, -0.7, 0.6, 1.9, 3.2)):
        out.append(Placement('bar_stool', x, 0.0, 5.2, 0.4 * k))
    # kegs along the customers' face of the bar, taps toward them, and a few on the staff's face
    for x in (-3.0, -1.5, 0.0, 1.5, 3.0):
        out.append(Placement('keg_on_cradle', x, COUNTER, 4.1, 0.0))
    for x in (-2.2, 0.8, 2.6):
        out.append(Placement('keg_on_cradle', x, COUNTER, -4.1, math.pi))
    for x, z, yaw in ((-2.2, 4.05, 0.0), (2.2, 4.05, 0.0), (-1.1, -4.05, math.pi), (3.6, -3.0, math.pi / 2), (-3.6, 3.0, -math.pi / 2)):
        out.append(Placement('tankards', x, COUNTER, z, yaw))
    out += [Placement('bread_board', 1.0, COUNTER, 4.05, 0.0), Placement('bread_basket', -0.6, COUNTER, 4.05, 0.0),
            Placement('bowls_stack', 3.2, COUNTER, -4.0, math.pi)]
    # the kitchen ring
    out += [Placement('stew_crane', -0.72, 0.12, 0.62, 0.0, 'kitchen'), Placement('spit_rack', 0.0, 0.12, -0.7, math.pi, 'kitchen'),
            Placement('prep_table', 2.5, 0.12, 0.0, math.pi / 2, 'kitchen'), Placement('pot_rack', -2.55, plan.beams - CHAIN_TOP + 0.12, 0.0, -math.pi / 2, 'kitchen'),
            Placement('bellows_and_tools', 1.35, 0.12, 1.65, 0.3, 'kitchen'), Placement('bucket', -2.9, 0.12, 1.6, 0.0, 'kitchen'),
            Placement('kindling_basket', 2.8, 0.12, -1.8, 0.4, 'kitchen'), Placement('tripod_pot', -1.5, 0.12, -1.9, 0.0, 'kitchen'),
            Placement('barrel_big', -4.0, 0.0, -2.9, 0.0, 'kitchen'), Placement('barrel_big', -3.1, 0.0, -3.35, 0.0, 'kitchen'),
            Placement('chandelier_wheel', 3.6, plan.beams - CHAIN_TOP, 0.0), Placement('chandelier_wheel', -3.6, plan.beams - CHAIN_TOP, 0.0),
            Placement('chandelier_wheel', 0.0, plan.beams - CHAIN_TOP, 5.6), Placement('chandelier_wheel', 0.0, plan.beams - CHAIN_TOP, -5.6)]
    out += [Placement('log_stack', -2.85, 0.12, -1.25, 0.2, 'kitchen'), Placement('log_stack', 2.9, 0.12, 1.3, -0.3, 'kitchen')]
    for angle in (math.radians(14.0), math.radians(-17.0)):
        x, z = _at(plan.r_in - 0.05, angle)
        out.append(Placement('wall_pegs', x, 0.0, z, facing_centre(angle)))
    # the jobs board at the west end of the bar
    out.append(Placement('jobs_board', -5.75, 0.0, 2.2, -math.pi / 2))
    for x, z in ((-5.1, 3.2), (-5.3, -3.0)):
        out.append(Placement('stool', x, 0.0, z, 0.5))
    # lanterns on every other column, casks against the wall
    for k, angle in enumerate(plan.column_angles):
        if k % 2 == 0:
            x, z = _at(plan.column_ring - 0.35, angle)
            out.append(Placement('lantern_hanging', x, plan.gallery - 0.26 - CHAIN_TOP, z, 0.0))
    for angle, name in ((math.radians(128.0), 'cask_rack'), (math.radians(-172.0), 'barrel_big'), (math.radians(-166.0), 'barrel_big')):
        x, z = _at(plan.r_in - 0.55, angle)
        out.append(Placement(name, x, 0.0, z, facing_centre(angle)))
    # tapestries on the clear stretches of wall, below the gallery
    names = ('tapestry_hunt', 'tapestry_dragon', 'tapestry_arms', 'tapestry_meadow')
    for k, angle in enumerate(tapestry_angles(plan)):
        x, z = _at(plan.r_in - 0.03, angle)
        out.append(Placement(names[k % 4], x, 0.0, z, facing_centre(angle)))
    return out


def _trophies(plan: TavernPlan) -> list[Placement]:
    """The keeper's harness and axe on the hearth stack's ridge toward the door, Mirelle's leathers and kit on the ridge toward the kitchen, each facing its side of the room."""
    front = STACK_RADIUS + BOARD_FRONT
    return [Placement('keeper_harness', 0.0, BASE, STACK_RADIUS, 0.0, 'trophy'),
            Placement('battle_axe', AXE_AT[0], BASE + AXE_AT[1], front, 0.0, 'trophy'),
            Placement('rogue_leathers', 0.0, BASE, -STACK_RADIUS, math.pi, 'trophy'),
            Placement('rogue_kit', -KIT_AT[0], BASE + KIT_AT[1], -front, math.pi, 'trophy')]


def _alcoves(plan: TavernPlan) -> list[Placement]:
    out: list[Placement] = []
    for a in plan.alcoves():
        back = plan.r_in + a.depth - 0.35
        out.append(Placement('settle', *_at(back, a.angle)[:1], 0.0, _at(back, a.angle)[1], facing_centre(a.angle), 'alcove'))
        x, z = _at(plan.r_in + 0.5, a.angle)
        out.append(Placement('round_table', x, 0.0, z, a.angle, 'alcove'))
        colour = a.curtain.removeprefix('velvet_')
        kind = 'drawn' if a.drawn else 'open'
        suffix = '' if colour == 'red' else '_' + colour
        name = 'curtain_%s%s' % (kind, suffix)
        if colour == 'blue' and kind == 'drawn':
            name = 'curtain_open_blue'
        x, z = _at(plan.r_in - 0.02, a.angle)
        out.append(Placement(name, x, 0.0, z, facing_centre(a.angle), 'alcove'))
        x, z = _at(plan.r_in + 0.5, a.angle)
        out.append(Placement('candle_dish', x, 0.74, z, 0.0, 'alcove'))
    return out


def _gallery(plan: TavernPlan) -> list[Placement]:
    out: list[Placement] = []
    y = plan.gallery
    for angle, name in ((-80.0, 'chest'), (-20.0, 'chest'), (115.0, 'chest'), (80.0, 'settle'), (150.0, 'settle')):
        a = math.radians(angle)
        x, z = _at(plan.r_in - 0.5, a)
        out.append(Placement(name, x, y, z, facing_centre(a), 'gallery'))
    for angle in (-50.0, 175.0):
        a = math.radians(angle)
        x, z = _at(plan.r_in - 1.5, a)
        out.append(Placement('round_table', x, y, z, a, 'gallery'))
        for dy in (-0.7, 0.7):
            sx, sz = _at(plan.r_in - 1.5, a + dy / 7.0)
            out.append(Placement('stool', sx, y, sz, a, 'gallery'))
    names = ('tapestry_hunt', 'tapestry_dragon', 'tapestry_arms', 'tapestry_meadow')
    for k, angle in enumerate(tapestry_angles(plan)):
        if k % 2:
            x, z = _at(plan.r_in - 0.03, angle)
            out.append(Placement(names[(k + 1) % 4], x, y + 2.2, z, facing_centre(angle), 'gallery'))
    return out


def _upstairs(plan: TavernPlan) -> list[Placement]:
    out: list[Placement] = []
    angles = room_angles(plan)
    y = plan.upper_floor
    ordered = sorted(angles)
    for k, a0 in enumerate(ordered):
        a1 = ordered[(k + 1) % len(ordered)]
        if a1 <= a0:
            a1 += 2 * math.pi
        mid = wrap((a0 + a1) / 2.0)
        fine = k in (0, 3)
        x, z = _at(plan.r_in - 1.35, mid)
        out.append(Placement('bed_fine' if fine else 'bed_plain', x, y, z, facing_centre(mid), 'upstairs'))
        x, z = _at(plan.r_in - 3.4, mid)
        out.append(Placement('chest', x, y, z, mid + math.pi, 'upstairs'))
        x, z = _at(plan.r_in - 3.0, mid + 0.22)
        out.append(Placement('rug_woven' if fine else 'rug_hide', x, y, z, mid, 'upstairs'))
        x, z = _at(plan.r_in - 0.5, mid - 0.2)
        out.append(Placement('washstand', x, y, z, facing_centre(mid - 0.2), 'upstairs'))
        x, z = _at(plan.r_in - 0.8, mid + 0.28)
        out.append(Placement('candle_stand', x, y, z, 0.0, 'upstairs'))
    return out


def _annex() -> list[Placement]:
    out: list[Placement] = []
    for k, (x0, x1, z0, z1) in enumerate(Annex.rooms()):
        sign = 1.0 if k == 0 else -1.0
        mx, mz = (x0 + x1) / 2.0, (z0 + z1) / 2.0
        out.append(Placement('round_table', mx, 0.0, mz, 0.0, 'annex'))
        out.append(Placement('settle', mx, 0.0, z1 - 0.35 if sign > 0 else z0 + 0.35, math.pi if sign > 0 else 0.0, 'annex'))
        out.append(Placement('armchair', mx - 1.1, 0.0, mz - 0.5 * sign, math.pi / 2, 'annex'))
        out.append(Placement('armchair', mx + 1.1, 0.0, mz - 0.5 * sign, -math.pi / 2, 'annex'))
        out.append(Placement('chest', x1 - 0.4, 0.0, mz, -math.pi / 2, 'annex'))
        out.append(Placement('rug_woven', mx, 0.02, mz, 0.0, 'annex'))
        out.append(Placement('candle_stand', x0 + 0.5, 0.0, z0 + 0.5 if sign > 0 else z1 - 0.5, 0.0, 'annex'))
    return out


def _iron(plan: TavernPlan) -> list[Placement]:
    """Torches on every other column and beside the doors, the fireback and firedogs in each firebox, hooks and candle arms."""
    out: list[Placement] = []
    for k, angle in enumerate(plan.column_angles):
        if k % 2:
            x, z = _at(plan.column_ring - 0.27, angle)
            out.append(Placement('wall_torch', x, 1.85, z, facing_centre(angle), 'torch'))
    for angle in (math.radians(-9.0), plan.passage - math.radians(8.0), plan.stable_door + math.radians(8.0), plan.mural_stair[0] + math.radians(7.0)):
        x, z = _at(plan.r_in - 0.03, angle)
        out.append(Placement('wall_torch', x, 1.9 if angle != plan.mural_stair[0] + math.radians(7.0) else plan.gallery + 1.5, z, facing_centre(angle), 'torch'))
    for sign, yaw in ((1, 0.0), (-1, math.pi)):
        out.append(Placement('fireback', 0.0, 0.12, sign * 0.27, yaw, 'kitchen'))
        out.append(Placement('firedogs', 0.0, 0.12, sign * 0.74, yaw, 'kitchen'))
    for angle in (math.radians(14.0), math.radians(-17.0)):
        x, z = _at(plan.r_in - 0.05, angle)
        out.append(Placement('iron_hooks', x, 1.75, z, facing_centre(angle)))
    for k, (x0, x1, z0, z1) in enumerate(Annex.rooms()):
        out.append(Placement('candle_arm', (x0 + x1) / 2.0, 1.75, z1 - 0.46 if k == 0 else z0 + 0.46, math.pi if k == 0 else 0.0, 'annex'))
    return out


def _outside(plan: TavernPlan) -> list[Placement]:
    """Fire baskets and torches before the porch and along the way to it, a boot scraper at the door, a cresset in the stable."""
    door_z = plan.outer_radius(2.0)
    out = [Placement('fire_basket', side * 4.3, 0.0, door_z + 1.6, 0.0, 'outside') for side in (-1, 1)]
    out += [Placement('standing_torch', side * 6.5, 0.0, door_z + 8.0, 0.0, 'outside') for side in (-1, 1)]
    out += [Placement('boot_scraper', 2.15, 0.0, door_z + 1.9, 0.0, 'outside'),
            Placement('cresset_hanging', -16.5, 0.0, -11.0, 0.0, 'outside'),
            Placement('wall_torch', -16.5, 2.4, -8.7, 0.0, 'outside')]
    return out


def lamps(plan: TavernPlan) -> list[Lamp]:
    """Every light of the building: the two fires, the chandeliers, the candles of the alcoves and the lamps of the rooms above."""
    out = [Lamp('hearth-south', 0.0, 1.1, 1.5, FIRE, 60.0, 12.0), Lamp('hearth-north', 0.0, 1.1, -1.5, FIRE, 60.0, 12.0)]
    for k, (x, z) in enumerate(((3.6, 0.0), (-3.6, 0.0), (0.0, 5.6), (0.0, -5.6))):
        out.append(Lamp('chandelier-%d' % k, x, plan.beams - CHAIN_TOP + 2.5, z, CANDLE, 28.0, 9.0))
    for k, a in enumerate(plan.alcoves()):
        x, z = _at(plan.r_in + 0.5, a.angle)
        out.append(Lamp('alcove-%d' % k, x, 1.3, z, CANDLE, 3.0, 3.2, 'alcove'))
    for k, start in enumerate(sorted(room_angles(plan))):
        end = sorted(room_angles(plan))[(k + 1) % 5]
        mid = wrap((start + (end if end > start else end + 2 * math.pi)) / 2.0)
        x, z = _at(plan.r_in - 3.5, mid)
        out.append(Lamp('room-%d' % k, x, plan.upper_floor + 2.0, z, CANDLE, 10.0, 8.0, 'upstairs'))
    for k, item in enumerate(i for i in _iron(plan) if i.name == 'wall_torch' and i.room == 'torch'):
        if k % 2 == 0:
            out.append(Lamp('torch-%d' % k, item.x + 0.3 * math.sin(item.yaw), item.y + 0.5, item.z + 0.3 * math.cos(item.yaw), FIRE, 14.0, 6.0))
    door_z = plan.outer_radius(2.0)
    out += [Lamp('basket-%d' % k, k * 4.3, 1.4, door_z + 1.6, FIRE, 40.0, 9.0, 'outside') for k in (-1, 1)]
    for sign, name in ((1, 'trophy-keeper'), (-1, 'trophy-rogue')):
        out.append(Lamp(name, 0.0, BASE + LAMP_AT[0], sign * (STACK_RADIUS + LAMP_AT[1]), CANDLE, 4.0, 3.2, 'trophy'))
    for k, (x0, x1, z0, z1) in enumerate(Annex.rooms()):
        out.append(Lamp('annex-%d' % k, (x0 + x1) / 2.0, 1.9, (z0 + z1) / 2.0, CANDLE, 8.0, 6.0, 'annex'))
    return out
