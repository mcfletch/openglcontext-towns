"""Where each furnishing of the church stands, and its lights, as data derived from the plan.

A placement is a piece's name, a position, a turn about +y and what a game reads of it. The main floor has no seats at all: the congregation stands or
kneels. Every bench is on the balcony; each carries ``seat`` and ``reserved`` in its extras.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from openglcontext_towns.heroes.cathedral.assembly import Placement
from openglcontext_towns.heroes.cathedral.pieces import CATHEDRAL_PIECES, register_pieces
from openglcontext_towns.heroes.cathedral.plan import SEATS_PER_BENCH, CathedralPlan

__all__ = ['church_layout', 'church_lamps', 'window_markers', 'Lamp', 'Marker', 'footprint', 'RUNNER_CLEAR', 'LIGHT_BUDGET', 'balcony_benches']

#: Half the width kept clear for the processional, runner and all.
RUNNER_CLEAR = 1.2
#: The most point lights the church lights at once.
LIGHT_BUDGET = 14
SOUTH, NORTH = 1.0, -1.0


@dataclass(frozen=True)
class Lamp:
    """A point light: its place, colour (linear RGB), intensity in candela and the range of its light in metres."""

    name: str
    x: float
    y: float
    z: float
    colour: tuple[float, float, float]
    intensity: float
    range: float


@dataclass(frozen=True)
class Marker:
    """A node that draws nothing and says what something is: a window's subject, read by a game."""

    name: str
    x: float
    y: float
    z: float
    extras: tuple[tuple[str, object], ...]


def _facing(side: float) -> float:
    """The yaw that turns a piece's front (+z) toward the nave from the side ``side`` of the church."""
    return -math.pi / 2.0 if side > 0 else math.pi / 2.0


def balcony_benches(plan: CathedralPlan) -> list[Placement]:
    """The benches of both balconies: one in each row of each bay, facing the nave."""
    out = []
    for side, label in ((SOUTH, 'south'), (NORTH, 'north')):
        for k in plan.balcony_bays:
            z = plan.bay_z(k)
            for row, (front, back) in enumerate(plan.balcony_rows()):
                x = side * (front + back) / 2.0
                out.append(Placement('cath_bench_gallery', x, plan.balcony, z, _facing(side), room='balcony-' + label, node='bench-%s-%d-%d' % (label, k, row + 1),
                                     extras=(('prop', 'bench'), ('seat', True), ('reserved', True), ('seats', SEATS_PER_BENCH), ('balcony', label))))
    return out


def church_layout(plan: CathedralPlan) -> list[Placement]:
    """Every piece of the church, interior and tower."""
    out: list[Placement] = []
    top = plan.altar_floor
    out.append(Placement('cath_altar', 0.0, top, plan.altar_z, 0.0, room='sanctuary', node='altar', extras=(('prop', 'altar'), ('interact', 'altar'), ('deity', 'Silver Huntress'))))
    look = plan.look
    out.append(Placement(look.statue_high, 0.0, top, plan.statue_z, 0.0, room='sanctuary', node='statue-goddess-high',
                         extras=(('prop', 'statue'), ('statue', 'goddess'), ('deity', 'Silver Huntress'), ('height', 3.6))))
    if look.beast:
        out.append(Placement(look.beast, -2.3, top, plan.statue_z + 0.35, 0.25, room='sanctuary', node='statue-stag', extras=(('prop', 'statue'), ('statue', 'stag'), ('deity', 'Silver Huntress'))))
    out.append(Placement('cath_lectern', -2.8, plan.steps()[2].top, plan.pier_z(plan.bays - 1) - 0.6, 0.0, room='choir', node='lectern', extras=(('prop', 'lectern'), ('interact', 'lectern'))))
    for k, x in enumerate((-4.6, -2.4, 2.4, 4.6)):
        out.append(Placement(look.rail, x, 0.0, plan.rail_z, 0.0, room='nave', node='rail-%d' % (k + 1), extras=(('prop', 'communion_rail'),)))
    out.append(Placement('cath_font', -3.6, 0.0, -4.4, 0.0, room='nave', node='font', extras=(('prop', 'font'), ('interact', 'font'))))
    # the processional's candelabra and the votive stands of the aisles
    for k, z in enumerate((-9.0, -15.0, -21.0, -27.0, -32.0)):
        for side in (SOUTH, NORTH):
            out.append(Placement("cath_candelabrum", side * 2.5, 0.0, z, 0.0, room='nave', node='candelabrum-%s-%d' % ('s' if side > 0 else 'n', k + 1), extras=(('prop', 'candelabrum'),)))
    for side in (SOUTH, NORTH):
        out.append(Placement('cath_candelabrum', side * 3.4, plan.altar_floor, plan.arcade_end + 0.4, 0.0, room='sanctuary', node='candelabrum-sanctuary-%s' % ('s' if side > 0 else 'n'),
                             extras=(('prop', 'candelabrum'),)))
        for k in (3, 5, 7):
            out.append(Placement('cath_votive_stand', side * (plan.aisle_x - 0.5), 0.0, plan.pier_z(k), _facing(side), room='aisle',
                                 node='votive-%s-%d' % ('s' if side > 0 else 'n', k), extras=(('prop', 'votive_stand'),)))
    # statues on the pedestals of the piers, the goddess and her attendants by turns
    for k in range(1, plan.bays):
        for side in (SOUTH, NORTH):
            name = look.statue_small if k % 2 else look.attendants[(k // 2 + (side == NORTH)) % len(look.attendants)]
            out.append(Placement(name, side * (plan.nave_half - 0.3), 1.08 if k % 2 else 0.58, plan.pier_z(k), _facing(side), room='nave', node='statue-pier-%s-%d' % ('s' if side > 0 else 'n', k),
                                 extras=(('prop', 'statue'), ('statue', 'goddess' if k % 2 else 'attendant'), ('deity', 'Silver Huntress'))))
    # the jamb figures of the great portal
    for k, (x, y, z, yaw) in enumerate(plan.portal_statues()):
        out.append(Placement(look.attendants[k % len(look.attendants)], x, y - 0.3, z, yaw, room='portal', node='statue-portal-%d' % (k + 1), extras=(('prop', 'statue'), ('statue', 'attendant'), ('deity', 'Silver Huntress'))))
    out += balcony_benches(plan)
    # what hangs: the chandeliers from the bosses of the vault, banners from the string course, the sanctuary lamp and the bell
    for k in (1, 3, 5, 7):
        out.append(Placement('cath_chandelier', 0.0, plan.crown - 0.15, plan.bay_z(k), 0.0, room='nave', node='chandelier-%d' % k, solid=False, extras=(('prop', 'chandelier'),)))
    for k in (2, 4, 6):
        for side in (SOUTH, NORTH):
            out.append(Placement('cath_banner', side * (plan.nave_half - 0.08), 15.5, plan.bay_z(k), _facing(side), room='nave', node='banner-%s-%d' % ('s' if side > 0 else 'n', k), solid=False,
                                 extras=(('prop', 'banner'),)))
    out.append(Placement('cath_sanctuary_lamp', 0.0, plan.crown - 0.15, plan.pier_z(plan.bays - 1) + 0.6, 0.0, room='sanctuary', node='sanctuary-lamp', solid=False, extras=(('prop', 'sanctuary_lamp'),)))
    tower = plan.towers[1]
    out.append(Placement('cath_bell', (tower.x0 + tower.x1) / 2.0, 31.4, (tower.z0 + tower.upper_z1) / 2.0, 0.0, room='tower', node='bell', solid=False, extras=(('prop', 'bell'),)))
    return out


def footprint(placement: Placement) -> tuple[float, float, float, float]:
    """The ground ``(x0, x1, z0, z1)`` a placed piece covers, from its size and its turn."""
    register_pieces()
    width, _height, depth = CATHEDRAL_PIECES[placement.name].size
    c, s = abs(math.cos(placement.yaw)), abs(math.sin(placement.yaw))
    half_x = (width * c + depth * s) / 2.0
    half_z = (width * s + depth * c) / 2.0
    return (placement.x - half_x, placement.x + half_x, placement.z - half_z, placement.z + half_z)


def church_lamps(plan: CathedralPlan) -> list[Lamp]:
    """The lights: a candle glow under each chandelier, the altar's, the sanctuary lamp's, the coloured light the apse glass lets in and the rose's."""
    look = plan.look
    warm = look.candle
    out = [Lamp('chandelier-%d' % k, 0.0, 12.0, plan.bay_z(k), warm, 140.0, 13.0) for k in (1, 3, 5, 7)]
    out.append(Lamp('altar', 0.0, plan.altar_floor + 1.8, plan.altar_z + 0.5, warm, 30.0, 7.0))
    out.append(Lamp('sanctuary-lamp', 0.0, plan.crown - 17.9, plan.pier_z(plan.bays - 1) + 0.6, (1.0, 0.18, 0.12), 8.0, 5.0))
    colours = {1: (0.25, 0.35, 1.0), 3: (1.0, 0.18, 0.22), 5: (1.0, 0.75, 0.25), 7: (0.2, 0.95, 0.5)}
    cx, cz = plan.apse_centre
    for index, colour in colours.items():
        window = plan.apse_window(index)
        r = plan.apse_radius - look.glass_standoff
        out.append(Lamp('glass-%d' % index, cx + r * math.cos(window.centre), 8.5, cz - r * math.sin(window.centre), colour, 110.0, 11.0))
    out.append(Lamp('glass-goddess', cx, 8.5, cz - (plan.apse_radius - look.glass_standoff), (0.75, 0.85, 1.0), 120.0, 12.0))
    out.append(Lamp('rose', 0.0, plan.rose.spring - 1.0, -plan.west_wall - 1.2, (0.9, 0.7, 1.0), 90.0, 12.0))

    def washed(colour: tuple[float, float, float]) -> tuple[float, float, float]:
        r, g, b = (c + (1.0 - c) * look.lamp_wash for c in colour)
        return (r, g, b)

    def power(name: str) -> float:
        return look.lamp_power * (look.glass_power if name.startswith('glass-') else 1.0)

    return [Lamp(lamp.name, lamp.x, lamp.y, lamp.z, washed(lamp.colour), lamp.intensity * power(lamp.name), lamp.range) for lamp in out]


def window_markers(plan: CathedralPlan) -> list[Marker]:
    """The windows as nodes a game can read: each apse window and the rose, with the subject its glass shows."""
    subjects = {'glass_goddess': 'the Silver Huntress', 'glass_legend_moon': 'legend: the moon', 'glass_legend_bough': 'legend: the first bough', 'glass_legend_deer': 'legend: the white deer',
                'glass_legend_bow': 'legend: the bow and the star'}
    cx, cz = plan.apse_centre
    out = []
    for index in range(plan.apse_windows):
        window = plan.apse_window(index)
        base = window.glass.removesuffix(plan.look.glass_suffix)
        r = plan.apse_radius
        out.append(Marker('window-apse-%d' % index, cx + r * math.cos(window.centre), (window.sill + window.head) / 2.0, cz - r * math.sin(window.centre),
                          (('window', 'apse-%d' % index), ('subject', subjects[base]), ('picture', window.glass), ('deity', base == 'glass_goddess'))))
    out.append(Marker('window-rose', 0.0, plan.rose.spring, -plan.west_wall, (('window', 'rose'), ('subject', 'her emblem: the crescent and the star'), ('picture', plan.rose.glass))))
    return out
