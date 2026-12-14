"""The ways through the court's wall: the street gate under its arch, the rear gate at the end of the garden path, and a postern.

Each model is drawn in the wall's own frame: its length along x with the centre of the opening at the origin, the outside toward
+z, the ground at y = 0. The street gate is a gatehouse of ashlar piers and a segmental arch of voussoirs 4.4 m between its
springers, with the groove of a portcullis 0.25 m wide and 0.3 m deep in each jamb and a matching slot through the vault into the gate
chamber above, where the grate was raised; the row of sockets in the threshold where its spikes dropped is filled in with newer mortar
and rubble. A socket for a gate bar is cut in each jamb, and the stubs of older gates' pintles stand in them beside the present
iron-bound oak leaves, which are open against the court side. Murder holes are in the vault. The floor of the arch is raised on dressed
slabs 0.15 m with a worn step up from the street and down to the court, dished by feet and cut with the ruts of carts. Over the arch the
chamber's boards lie level with the wall-walk, and the street face carries a corbelled parapet over a machicolation floor whose gaps are the
murder holes, crenellated and broken. The rear gate is two piers under an oak lintel with the wall-walk carried over it. The postern is a
stone-framed doorway 1.1 m wide with a plank door ajar.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.court import GATE_CLEAR, GATE_REACH, HEIGHT, MERLON, WALK
from openglcontext_towns.heroes.court_wall import COPING, block_solid, paint_parapet, paint_walk
from openglcontext_towns.heroes.furnishings_base import chain, face, nail, obox
from openglcontext_towns.heroes.grounds import SEED, Stamps, cylinder_solid, noise, tone
from openglcontext_towns.parts import EYE
from openglcontext_towns.props import bracket_lantern
from openglcontext_towns.rng import Stream

__all__ = ['build_street_gate', 'build_rear_gate', 'build_postern', 'SPRING', 'RISE', 'RING', 'DEPTH', 'SLOT', 'SLOT_DEPTH', 'FLOOR', 'PLUG_X', 'PLUG_SIZE', 'PLATFORM', 'GATE_TOP',
           'arch_radius']

SPRING = 2.7
#: The arch is a segment of a circle: its rise from the springing to the crown of the underside, and the thickness of the ring of voussoirs.
RISE = 0.95
RING = 0.4
ARCH_INNER = GATE_CLEAR / 2.0
#: The gate's depth through the wall, the portcullis slot's extent in z and its depth into each jamb, and the height of the raised floor.
DEPTH = 1.5
SLOT = (0.1, 0.35)
SLOT_DEPTH = 0.3
FLOOR = 0.15
#: Where the sockets of the portcullis' spikes were, along x, and the size of each plug.
PLUG_X = tuple(-1.98 + 0.44 * k for k in range(10))
PLUG_SIZE = 0.26
#: The level of the chamber's boards over the arch, and the top of the gate's crenellated parapet.
PLATFORM = WALK + 0.05
GATE_TOP = 6.8
#: The machicolation: the height of its floor and how far it projects beyond the gate's face.
MACHICOLATION = (5.55, 0.55)


def arch_radius() -> float:
    """The radius of the circle the arch's underside is a segment of."""
    return (ARCH_INNER ** 2 + RISE ** 2) / (2.0 * RISE)


def _rust() -> str:
    return 'clay_pot'


def _leaf(frame: Frame, hinge_x: float, hinge_z: float, width: float, height: float, *, stream: Stream, side: float) -> None:
    """An oak leaf of vertical planks standing open at right angles to the wall, hinged at ``hinge_x``, ``hinge_z`` and reaching toward -z.

    ``side`` is +1 for the leaf on the +x jamb and -1 for the one on -x: the leaf's inner face looks into the opening, its outer toward the pier.
    Three iron straps with eyes run across its inner face, with studs; a batten and a diagonal brace stiffen the other.
    """
    detail = frame.detail
    thick = 0.1
    x0 = hinge_x - thick / 2.0
    axes = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    inner = -side
    if detail >= 2:
        frame.box('door_oak', np.array([x0, 0.0, hinge_z - width]), EYE, (thick, height, width), long_axis=1)
        return
    planks = 8 if detail == 0 else 4
    w = width / planks
    for k in range(planks):
        s = stream.child('plank', k)
        top = height - s.uniform(0.0, 0.05)
        z1 = hinge_z - k * w
        frame.box('door_oak', np.array([x0, 0.04, z1 - w + 0.004]), EYE, (thick, top - 0.04, w - 0.008), long_axis=1, color=tone(s, 0.72, 1.0))
    face_x = x0 + (thick + 0.002 if inner > 0 else -0.002)
    sign = 1.0 if inner > 0 else -1.0
    for y in (0.35, height * 0.5, height - 0.4):
        frame.box('iron', np.array([face_x if sign > 0 else face_x - 0.03, y, hinge_z - width + 0.05]), EYE, (0.03, 0.12, width - 0.05))
        frame.box('iron', np.array([face_x if sign > 0 else face_x - 0.05, y - 0.04, hinge_z - 0.17]), EYE, (0.05, 0.2, 0.17))
        if detail == 0:
            for k in range(6):
                nail(frame, (face_x + sign * 0.012, y + 0.035, hinge_z - 0.3 - k * (width - 0.4) / 5.0), size=0.045)
    for y in (0.35 + 0.05, height * 0.5 + 0.05):
        obox(frame, 'oak_dark', (x0 + thick / 2.0 - sign * (thick / 2.0 + 0.03), y, hinge_z - width / 2.0), axes, (width / 2.0 - 0.05, 0.07, 0.03), grain=0)
    if detail == 0:
        a = np.array([x0 + thick / 2.0 - sign * (thick / 2.0 + 0.07), 0.45, hinge_z - 0.1])
        b = np.array([a[0], height - 0.5, hinge_z - width + 0.1])
        along = (b - a) / np.linalg.norm(b - a)
        brace = np.stack([along, np.array([1.0, 0.0, 0.0]), np.cross(along, np.array([1.0, 0.0, 0.0]))])
        obox(frame, 'oak_dark', (a + b) / 2.0, brace, (float(np.linalg.norm(b - a)) / 2.0, 0.03, 0.05), grain=0)
        ring_z = hinge_z - width + 0.25
        with Stamps(frame) as stamps:
            stamps.rod('iron', (face_x + sign * 0.02, height * 0.5 - 0.05, ring_z), (face_x + sign * 0.03, height * 0.5 - 0.05, ring_z), 0.1, 0.1, sides=12, caps='none')
            stamps.rod('iron', (face_x + sign * 0.02, 1.05, ring_z), (face_x + sign * 0.02, 1.35, ring_z), 0.02, sides=5)


def _jamb(frame: Frame, sign: float, y1: float, stream: Stream) -> None:
    """One pier of the arch from the ground to ``y1``: ashlar with the portcullis groove down its inner face and a socket for the gate bar.

    Seen from the opening the pier is three layers: the first 0.3 m cut by the groove (``SLOT``) and the bar socket, the next 0.5 m cut by the socket only, and
    the rest solid. The foot is moulded round it, interrupted by the groove.
    """
    detail = frame.detail
    reach = GATE_REACH['street_gate']
    lo, hi = ARCH_INNER, reach
    bar_hole = (0.5, 0.7, 1.35, 1.55)

    def layer(x_a: float, x_b: float, cuts: Sequence[tuple[float, float, float, float]]) -> None:
        for za, zb, ya, yb in _cells2(-DEPTH / 2.0, DEPTH / 2.0, 0.3, y1, cuts):
            a, b = sorted((sign * x_a, sign * x_b))
            frame.box('stone_blocks', np.array([a, ya, za]), EYE, (b - a, yb - ya, zb - za), faces='xXyYzZ', long_axis=1, color=(0.92, 0.9, 0.86))

    groove = (SLOT[0], SLOT[1], 0.0, 99.0)
    if detail >= 1:
        layer(lo, lo + SLOT_DEPTH, [groove])
        layer(lo + SLOT_DEPTH, hi, [])
    else:
        layer(lo, lo + SLOT_DEPTH, [groove, bar_hole])
        layer(lo + SLOT_DEPTH, lo + 0.8, [bar_hole])
        layer(lo + 0.8, hi, [])
        # the bar's socket is dark at the bottom
        x_back = sign * (lo + 0.8)
        frame.quad('opening_dark', (x_back - sign * 0.002, 1.35, 0.5), (x_back - sign * 0.002, 1.35, 0.7), (x_back - sign * 0.002, 1.55, 0.7), (x_back - sign * 0.002, 1.55, 0.5))
    # the foot, moulded round the pier and cut by the groove
    for za, zb in ((-DEPTH / 2.0 - 0.08, SLOT[0]), (SLOT[1], DEPTH / 2.0 + 0.08)):
        a, b = sorted((sign * (lo - 0.08), sign * (hi + 0.08)))
        obox(frame, 'stone_warm', ((a + b) / 2, 0.18, (za + zb) / 2), np.eye(3), ((b - a) / 2, 0.18, (zb - za) / 2), bevel=0.05, grain=0)
    a, b = sorted((sign * (lo + SLOT_DEPTH), sign * (hi + 0.08)))
    obox(frame, 'stone_warm', ((a + b) / 2, 0.18, (SLOT[0] + SLOT[1]) / 2), np.eye(3), ((b - a) / 2, 0.18, (SLOT[1] - SLOT[0]) / 2), bevel=0.05, grain=0)
    if detail == 0:
        # the stubs of the pintles of earlier gates stand in the jamb's face, bent and rusted, beside the present leaves
        for y, bent in ((0.55, 0.0), (1.45, 0.05), (2.25, -0.04)):
            for dz in (0.0, 0.18):
                x0 = sign * lo
                frame.box(_rust(), np.array([x0 - (0.1 if sign > 0 else 0.0), y + bent * dz, 0.52 + dz]), EYE, (0.1, 0.07, 0.07), long_axis=0, color=(0.9, 0.8, 0.75))
        rng = noise(stream.child('quoin'))
        block = block_solid(0.97)
        with Stamps(frame) as stamps:
            y, row = 0.34, 0
            while y < y1 - 0.1:
                height = min(0.3 if row % 3 else 0.36, y1 - y)
                for sz in (-1.0, 1.0):
                    s = stream.child('q', row, int(sz))
                    long_x = (row + (0 if sz > 0 else 1)) % 2 == 0
                    lx, lz = (0.62, 0.34) if long_x else (0.34, 0.62)
                    cx = sign * (hi - lx / 2.0 + 0.01)
                    cz = sz * (DEPTH / 2.0 - lz / 2.0 + 0.01)
                    stamps.add('stone_warm', block, (cx, y + 0.002, cz), scale=(lx / 2.0 - 0.008, height - 0.008, lz / 2.0 - 0.008), rotation=np.eye(3), colour=tone(s, 0.62, 0.95),
                               wobble=rng, wobble_amount=0.012, box_uv=True)
                y += height
                row += 1


def _cells2(a0: float, a1: float, b0: float, b1: float, cuts: Sequence[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
    """The rectangles of the plane (a, b) between the limits that lie outside every cut ``(a0, a1, b0, b1)``."""
    xs = sorted({a0, a1, *(c[0] for c in cuts if a0 < c[0] < a1), *(c[1] for c in cuts if a0 < c[1] < a1)})
    ys = sorted({b0, b1, *(c[2] for c in cuts if b0 < c[2] < b1), *(c[3] for c in cuts if b0 < c[3] < b1)})
    out = []
    for xa, xb in zip(xs, xs[1:]):
        for ya, yb in zip(ys, ys[1:]):
            cx, cy = (xa + xb) / 2, (ya + yb) / 2
            if not any(c[0] < cx < c[1] and c[2] < cy < c[3] for c in cuts):
                out.append((xa, xb, ya, yb))
    return out


def _vault(frame: Frame) -> None:
    """The segmental arch: wedges alternating in two shades, the keystone deeper than the rest, cut across by the portcullis slot, with murder holes in its underside."""
    count = 13 if frame.detail == 0 else 7
    radius = arch_radius()
    cy = SPRING + RISE - radius
    half_angle = math.asin(ARCH_INNER / radius)
    mid_radius = radius + RING / 2.0
    for k in range(count):
        a0, a1 = -half_angle + 2 * half_angle * k / count, -half_angle + 2 * half_angle * (k + 1) / count
        phi = (a0 + a1) / 2.0
        c, s = math.cos(phi), math.sin(phi)
        length = mid_radius * (a1 - a0) * 0.97
        keystone = k == count // 2
        axes = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        material = 'stone_warm' if k % 2 else 'stone_blocks'
        width = RING + (0.08 if keystone else 0.0)
        centre = np.array([mid_radius * s, cy + mid_radius * c])
        for za, zb in ((-DEPTH / 2.0 - 0.06, SLOT[0]), (SLOT[1], DEPTH / 2.0 + (0.1 if keystone else 0.06))):
            obox(frame, material, (centre[0], centre[1], (za + zb) / 2.0), axes, (length / 2.0, width / 2.0, (zb - za) / 2.0), bevel=0.02 if k % 2 else 0.0, grain=0)
    if frame.detail == 0:
        for phi in (-0.3, 0.0, 0.3):
            c, s = math.cos(phi), math.sin(phi)
            point = np.array([(radius - 0.004) * s, cy + (radius - 0.004) * c, 0.0])
            tangent = np.array([c, -s, 0.0])
            for z in (0.55,):
                p = point + np.array([0.0, 0.0, z])
                corners = [p - tangent * 0.1 - np.array([0, 0, 0.1]), p + tangent * 0.1 - np.array([0, 0, 0.1]), p + tangent * 0.1 + np.array([0, 0, 0.1]),
                           p - tangent * 0.1 + np.array([0, 0, 0.1])]
                face(frame, 'opening_dark', corners, -np.array([s, c, 0.0]))


def _fill(frame: Frame, reach: float) -> None:
    """The gate's fieldstone over the springing, in courses 0.3 m high cut back to the arch's extrados, level with the chamber's floor."""
    outer = arch_radius() + RING
    cy = SPRING + RISE - arch_radius()
    y = SPRING
    step = 0.3 if frame.detail == 0 else 0.45
    while y < PLATFORM - 0.01:
        h = min(step, PLATFORM - y)
        mid = y + h / 2.0 - cy
        cut = math.sqrt(max(outer ** 2 - mid ** 2, 0.0)) - 0.1 if abs(mid) < outer else 0.0
        if cut > 0.05:
            for sign in (-1.0, 1.0):
                lo, hi = (cut, reach) if sign > 0 else (-reach, -cut)
                frame.box('fieldstone', np.array([lo, y, -0.65]), EYE, (hi - lo, h, 1.3), faces='zZyY', long_axis=0, color=(0.82, 0.8, 0.76))
        else:
            frame.box('fieldstone', np.array([-reach, y, -0.65]), EYE, (2 * reach, h, 1.3), faces='zZyY', long_axis=0, color=(0.82, 0.8, 0.76))
        y += h


def _threshold(frame: Frame, stream: Stream) -> None:
    """The raised floor: dressed slabs 0.15 m high across the clear width and the gate's depth, a step up from the street and down to the court, dished and rutted,
    with the filled sockets of the portcullis' spikes in a row along the slot."""
    detail = frame.detail
    if detail >= 2:
        frame.box('stone_step', np.array([-ARCH_INNER, 0.0, -DEPTH / 2.0 - 0.45]), EYE, (2 * ARCH_INNER, FLOOR, DEPTH + 0.9), faces='yxXzZ')
        return
    columns = np.linspace(-ARCH_INNER, ARCH_INNER, 7 if detail == 0 else 2)
    rows = [(-DEPTH / 2.0, SLOT[0]), SLOT, (SLOT[1], DEPTH / 2.0)]
    for i, (xa, xb) in enumerate(zip(columns, columns[1:])):
        for j, (za, zb) in enumerate(rows):
            s = stream.child('slab', i, j)
            centre = (xa + xb) / 2.0
            top = FLOOR - 0.014 * (1.0 - (centre / ARCH_INNER) ** 2) - (0.018 if abs(abs(centre) - 0.95) < 0.4 else 0.0) - s.uniform(0.0, 0.004)
            if detail == 0:
                obox(frame, 'stone_step', ((xa + xb) / 2, top / 2.0, (za + zb) / 2), np.eye(3), ((xb - xa) / 2 - 0.004, top / 2.0, (zb - za) / 2 - 0.004), bevel=0.012, grain=0)
            else:
                frame.box('stone_step', np.array([xa, 0.0, za]), EYE, (xb - xa, top, zb - za), faces='yxXzZ', long_axis=0)
    # the steps: street side full width, court side stopping short of the leaves' hinges; each worn lower in its middle
    for _sign, z0, z1, half in ((1.0, DEPTH / 2.0, DEPTH / 2.0 + 0.5, ARCH_INNER + 0.05), (-1.0, -DEPTH / 2.0 - 0.5, -DEPTH / 2.0, ARCH_INNER - 0.2)):
        for part, (ua, ub) in enumerate(((-half, -half / 3.0), (-half / 3.0, half / 3.0), (half / 3.0, half))):
            wear = 0.02 if part == 1 else 0.0
            obox(frame, 'stone_step', ((ua + ub) / 2, (0.1 - wear) / 2, (z0 + z1) / 2), np.eye(3), ((ub - ua) / 2 - 0.004, (0.1 - wear) / 2, (z1 - z0) / 2), bevel=0.012 if detail == 0 else 0.0,
                 grain=0, faces='xXyYzZ')
    if detail == 0:
        # the sockets: each a square of newer mortar with rubble in it, in a dark rim, proud of the dressed slab
        rng = noise(stream.child('plugs'))
        small = block_solid(0.8)
        mid = (SLOT[0] + SLOT[1]) / 2.0
        with Stamps(frame) as stamps:
            for k, x in enumerate(PLUG_X):
                s = stream.child('plug', k)
                stamps.add('plain_dark', block_solid(1.0), (x, FLOOR - 0.03, mid), scale=(PLUG_SIZE / 2 + 0.02, 0.034, PLUG_SIZE / 2 + 0.02), rotation=np.eye(3), box_uv=True)
                stamps.add('plaster_grey', block_solid(0.96), (x, FLOOR - 0.03, mid), scale=(PLUG_SIZE / 2, 0.036, PLUG_SIZE / 2), rotation=np.eye(3), colour=tone(s, 0.75, 0.95), box_uv=True)
                for j in range(3):
                    t = s.child('rubble', j)
                    size = t.uniform(0.035, 0.06)
                    stamps.add('stone_grey', small, (x + t.uniform(-0.07, 0.07), FLOOR + 0.004, mid + t.uniform(-0.06, 0.06)), scale=(size, 0.02, size * t.uniform(0.8, 1.2)),
                               roll=t.uniform(0, 3), colour=tone(t, 0.9, 1.2), wobble=rng, wobble_amount=0.08, box_uv=True)


def _platform(frame: Frame, reach: float, stream: Stream) -> None:
    """The gate chamber's floor over the arch: boards level with the wall-walk, with the portcullis slot left open across them."""
    if frame.detail >= 2:
        return
    count = 7 if frame.detail == 0 else 2
    for za, zb in ((-DEPTH / 2.0, SLOT[0]), (SLOT[1], DEPTH / 2.0)):
        n = max(1, round(count * (zb - za) / DEPTH * 2))
        w = (zb - za) / n
        for k in range(n):
            s = stream.child('board', int(za * 10), k)
            frame.box('oak_weathered', np.array([-reach, PLATFORM - 0.06, za + k * w + 0.004]), EYE, (2 * reach, 0.06, w - 0.008), long_axis=0, color=tone(s, 0.7, 1.0))


def _machicolation(frame: Frame, reach: float, stream: Stream) -> None:
    """The street face above the chamber: a breastwork rising to the machicolation, five corbels stepping out under its floor, the floor's slabs with the murder holes between them, and a parapet of merlons, some broken."""
    detail = frame.detail
    floor_y, out = MACHICOLATION
    z_face = DEPTH / 2.0
    frame.box('fieldstone', np.array([-reach, PLATFORM, z_face - 0.35]), EYE, (2 * reach, floor_y - PLATFORM, 0.35), faces='xXzZyY', long_axis=0, color=(0.82, 0.8, 0.76))
    # a low wall on the court side of the chamber
    frame.box('fieldstone', np.array([-reach, PLATFORM, -z_face]), EYE, (2 * reach, 0.9, 0.3), faces='xXzZyY', long_axis=0, color=(0.82, 0.8, 0.76))
    xs = [-3.0 + 1.2 * k for k in range(6)]
    for x in xs:
        for course, (z_out, y0) in enumerate(((out * 0.35, floor_y - 0.75), (out * 0.7, floor_y - 0.5), (out, floor_y - 0.25))):
            frame.box('stone_warm', np.array([x - 0.17, y0, z_face]), EYE, (0.34, 0.25 if course < 2 else 0.25, z_out), faces='xXyYzZ', long_axis=2)
        if detail >= 2:
            continue
        # the slab over each corbel; the gaps between slabs are the murder holes
        frame.box('stone_grey', np.array([x - 0.42, floor_y, z_face]), EYE, (0.84, 0.15, out), faces='xXyYzZ', long_axis=0)
    if detail >= 2:
        frame.box('stone_grey', np.array([-reach, floor_y, z_face]), EYE, (2 * reach, 0.15, out), faces='yY')
    # the parapet on the corbelled floor: a wall to the sills and merlons of 0.95 m, one a stump, one gone
    px0, px1 = -reach, reach
    base_z = z_face + out - 0.32
    top_floor = floor_y + 0.15
    states = 'ffsmf'
    frame.box('fieldstone', np.array([px0, top_floor, base_z]), EYE, (px1 - px0, 0.45, 0.32), faces='xXzZyY', long_axis=0, color=(0.8, 0.78, 0.74))
    pitch = (px1 - px0) / len(states)
    mer = MERLON + 0.1
    rng = noise(stream.child('gate-parapet'))
    for k, state in enumerate(states):
        cx = px0 + pitch * (k + 0.5)
        h = GATE_TOP - (top_floor + 0.45) if state == 'f' else 0.3 if state == 's' else 0.0
        if h > 0:
            frame.box('fieldstone', np.array([cx - mer / 2, top_floor + 0.45, base_z]), EYE, (mer, h, 0.32), faces='xXyYzZ', long_axis=0, color=(0.8, 0.78, 0.74))
    if detail == 0:
        small = block_solid(0.7)
        with Stamps(frame) as stamps:
            for k, state in enumerate(states):
                if state == 'f':
                    continue
                cx = px0 + pitch * (k + 0.5)
                for j in range(8):
                    s = stream.child('gate-rubble', k, j)
                    size = s.uniform(0.07, 0.16)
                    stamps.add('stone_grey', small, (cx + s.uniform(-0.4, 0.4), top_floor + 0.45, base_z + s.uniform(0.04, 0.28)), scale=(size, s.uniform(0.05, 0.1), size), roll=s.uniform(0, 6),
                               colour=tone(s, 0.5, 0.9), wobble=rng, wobble_amount=0.1, box_uv=True)
            # scorch above the murder holes
            for x in xs[1:-1]:
                stamps.rod('plain_dark', (x + 0.6, floor_y - 0.4, z_face + 0.01), (x + 0.6, floor_y + 0.1 + 0.3, z_face + 0.01), 0.1, 0.04, sides=3, caps='none', smooth=False)


def _chain_staple(frame: Frame) -> None:
    """A rusted iron ring on a staple in the west pier's street face, with a few links of chain trailing to the ground."""
    x, z = -3.25, DEPTH / 2.0
    with Stamps(frame) as st:
        st.rod(_rust(), (x, 0.9, z), (x, 0.9, z + 0.1), 0.02, sides=4, smooth=False)
        for k in range(10):
            a, b = 2 * math.pi * k / 10, 2 * math.pi * (k + 1) / 10
            st.rod(_rust(), (x + 0.08 * math.cos(a), 0.8 + 0.08 * math.sin(a), z + 0.11), (x + 0.08 * math.cos(b), 0.8 + 0.08 * math.sin(b), z + 0.11), 0.011, sides=4, caps='none', smooth=False)
    chain(frame, (x, 0.72, z + 0.11), (x + 0.1, 0.05, z + 0.5), link=0.045, material=_rust())


def build_street_gate(frame: Frame) -> None:
    """The street gate: see the module's description."""
    detail = frame.detail
    stream = Stream(SEED, 'street_gate')
    reach = GATE_REACH['street_gate']
    if detail >= 2:
        for sign in (-1.0, 1.0):
            frame.box('stone_blocks', np.array([ARCH_INNER if sign > 0 else -reach, 0.0, -DEPTH / 2.0]), EYE, (reach - ARCH_INNER, PLATFORM, DEPTH), faces='xXyYzZ')
        frame.box('stone_blocks', np.array([-reach, SPRING + RISE, -DEPTH / 2.0]), EYE, (2 * reach, PLATFORM - SPRING - RISE, DEPTH))
        frame.box('stone_blocks', np.array([-reach, PLATFORM, DEPTH / 2.0 - 0.35]), EYE, (2 * reach, GATE_TOP - PLATFORM, 0.35 + MACHICOLATION[1]), faces='xXyYzZ')
        _threshold(frame, stream)
        return
    for sign in (-1.0, 1.0):
        _jamb(frame, sign, SPRING, stream.child('jamb', int(sign)))
    _vault(frame)
    _fill(frame, reach)
    _platform(frame, reach, stream.child('platform'))
    _machicolation(frame, reach, stream.child('machicolation'))
    _threshold(frame, stream.child('threshold'))
    if detail == 0:
        for sign in (-1.0, 1.0):
            bracket_lantern(frame, (sign * (reach - 0.8), 3.2, DEPTH / 2.0 + 0.01), (0.0, 0.0, 1.0), 0.45)
        with Stamps(frame) as stamps:
            for sign in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    stamps.add('stone_grey', cylinder_solid(8, 0.8, 'top', True), (sign * (ARCH_INNER + 0.45), 0.0, sz * (DEPTH / 2.0 + 0.3)), scale=(0.22, 0.7, 0.22),
                               colour=tone(stream.child('bollard', int(sign), int(sz)), 0.6, 0.85))
        _chain_staple(frame)
    for sign in (-1.0, 1.0):
        _leaf(frame, sign * (ARCH_INNER - 0.06), -DEPTH / 2.0 + 0.3, ARCH_INNER - 0.1, 2.55, stream=stream.child('leaf', int(sign)), side=sign)
    if detail < 2:
        for sign in (-1.0, 1.0):
            for y in (0.4, 1.35, 2.2):
                frame.box('iron', np.array([sign * ARCH_INNER - 0.06 if sign > 0 else -ARCH_INNER - 0.06, y, -DEPTH / 2.0 + 0.2]), EYE, (0.12, 0.1, 0.16))


def build_rear_gate(frame: Frame) -> None:
    """The rear gate: two piers 1.2 m wide, an oak lintel on stone corbels, the wall's fieldstone, walk and crenellated parapet carried over it, and plank leaves standing open to the court side."""
    detail = frame.detail
    stream = Stream(SEED, 'rear_gate')
    reach = GATE_REACH['rear_gate']
    inner = 1.4
    lintel = 2.95
    if detail >= 2:
        for sign in (-1.0, 1.0):
            frame.box('stone_blocks', np.array([inner if sign > 0 else -reach, 0.0, -0.7]), EYE, (reach - inner, COPING, 1.4), faces='xXyYzZ')
        frame.box('oak_dark', np.array([-reach, 2.55, -0.4]), EYE, (2 * reach, 1.45 + 0.0, 0.8))
        return
    for sign in (-1.0, 1.0):
        x0, x1 = (inner, reach) if sign > 0 else (-reach, -inner)
        frame.box('stone_blocks', np.array([x0, 0.3, -0.7]), EYE, (x1 - x0, COPING - 0.3, 1.4), faces='xXzZ', long_axis=1, color=(0.92, 0.9, 0.86))
        obox(frame, 'stone_warm', ((x0 + x1) / 2, 0.18, 0.0), np.eye(3), ((x1 - x0) / 2 + 0.08, 0.18, 0.78), bevel=0.05, grain=0)
    frame.box('oak_dark', np.array([-reach + 0.1, 2.55, -0.4]), EYE, (2 * reach - 0.2, 0.4, 0.8), long_axis=0)
    frame.box('fieldstone', np.array([-inner, lintel, -0.6]), EYE, (2 * inner, COPING - lintel, 1.2), faces='zZ', long_axis=0, color=(0.8, 0.78, 0.74))
    rng = noise(stream.child('shape'))
    paint_walk(frame, stream.child('walk'), rng, x0=-reach, x1=reach, rubble=0, detail=detail)
    paint_parapet(frame, stream.child('parapet'), rng, 'ffsf', detail=detail, x0=-reach, x1=reach)
    if detail == 0:
        for sign in (-1.0, 1.0):
            obox(frame, 'stone_warm', (sign * (inner + 0.12), 2.42, 0.0), np.eye(3), (0.2, 0.08, 0.5), bevel=0.02, grain=0)
        for x in (-1.0, 0.0, 1.0):
            frame.box('iron', np.array([x - 0.05, 2.55, 0.405]), EYE, (0.1, 0.4, 0.02))
    for sign in (-1.0, 1.0):
        _leaf(frame, sign * (inner - 0.05), -0.45, inner - 0.1, 2.35, stream=stream.child('leaf', int(sign)), side=sign)


def build_postern(frame: Frame) -> None:
    """A stone-framed doorway 1.1 m wide and 2.2 m high in a length of the wall 3.2 m long that carries the wall-walk and parapet over it, with a plank door ajar and a worn step."""
    detail = frame.detail
    stream = Stream(SEED, 'postern')
    reach = GATE_REACH['wall_postern']
    half = 0.55
    height = 2.2
    t = 0.6
    if detail >= 2:
        for sign in (-1.0, 1.0):
            frame.box('fieldstone', np.array([half if sign > 0 else -reach, 0.0, -0.7]), EYE, (reach - half, HEIGHT, 1.4), faces='xXyYzZ')
        frame.box('fieldstone', np.array([-half, height, -0.7]), EYE, (2 * half, HEIGHT - height, 1.4), faces='yYzZ')
        return
    for sign in (-1.0, 1.0):
        lo, hi = (half, reach) if sign > 0 else (-reach, -half)
        frame.box('fieldstone', np.array([lo, 0.0, -t]), EYE, (hi - lo, COPING, 2 * t), faces='zZ', long_axis=0, color=(0.8, 0.78, 0.74))
        frame.box('stone_blocks', np.array([half if sign > 0 else -half - 0.3, 0.0, -0.7]), EYE, (0.3, height, 1.4), faces='xXzZ', long_axis=1)
    frame.box('fieldstone', np.array([-half - 0.3, height, -t]), EYE, (2 * half + 0.6, COPING - height, 2 * t), faces='zZ', long_axis=0, color=(0.8, 0.78, 0.74))
    obox(frame, 'stone_warm', (0.0, height + 0.14, 0.0), np.eye(3), (half + 0.4, 0.14, 0.7), bevel=0.02, grain=0)
    rng = noise(stream.child('shape'))
    paint_walk(frame, stream.child('walk'), rng, x0=-reach, x1=reach, rubble=0, detail=detail)
    paint_parapet(frame, stream.child('parapet'), rng, 'ff', detail=detail, x0=-reach, x1=reach)
    obox(frame, 'stone_step', (0.0, 0.05, 0.0), np.eye(3), (half + 0.1, 0.05, 0.75), bevel=0.02, grain=0)
    angle = math.radians(85.0)
    hinge = np.array([-half + 0.02, 0.0, -0.1])
    along = np.array([math.cos(angle), 0.0, -math.sin(angle)])
    axes = np.stack([along, np.array([0.0, 1.0, 0.0]), np.cross(along, np.array([0.0, 1.0, 0.0]))])
    planks = 5 if detail == 0 else 2
    w = (2 * half - 0.04) / planks
    for k in range(planks):
        s = stream.child('plank', k)
        origin = hinge + along * (k * w) - axes[2] * 0.0225
        frame.box('door_oak', origin, axes, (w - 0.006, height - 0.04 - s.uniform(0.0, 0.03), 0.045), long_axis=1, color=tone(s, 0.72, 1.0))
    if detail == 0:
        for y in (0.4, 1.55):
            frame.box('iron', hinge + np.array([0.0, y, 0.0]) + axes[2] * 0.02, axes, (0.8, 0.1, 0.02))
        for k in range(5):
            nail(frame, tuple(hinge + along * (0.15 + k * 0.15) + np.array([0.0, 1.55 + 0.05, 0.0]) + axes[2] * 0.03), size=0.04)
        frame.box('iron', hinge + along * (2 * half - 0.2) + np.array([0.0, 1.0, 0.0]) + axes[2] * 0.02, axes, (0.12, 0.06, 0.02))
        with Stamps(frame) as stamps:
            for k in range(14):
                s = stream.child('ivy', k)
                x = s.uniform(0.4, 1.5)
                y = s.uniform(0.3, 2.4) * (1.0 - 0.3 * (x - 0.4))
                size = s.uniform(0.3, 0.5)
                stamps.card(s.choice(('ivy', 'ivy_light')), (x, max(y, size * 0.5), t + 0.08), size, size * 0.9, np.eye(3), colour=tone(s, 0.65, 1.0))
