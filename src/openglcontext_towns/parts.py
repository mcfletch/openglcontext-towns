"""Kit parts: wall panels with openings, timber members, windows, doors, roofs, chimneys.

Everything is built in a building's local frame (x along the street, y up, z toward the
street). A *wall frame* is an origin ``O`` at the bottom left as seen from outside,
a right vector ``U``, an up vector ``UP`` and the outward normal ``n = U x UP``; a
point on it is ``(s, t, d)``: ``s`` along, ``t`` up and ``d`` out.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import Vec, unit_vector
from openglcontext_towns.rng import Stream
from openglcontext_towns.vecmath import cross

__all__ = ['surround', 'WallFrame', 'Opening', 'wall_panel', 'beam', 'prism', 'window', 'door', 'gable_roof',
           'chimney', 'timber_frame', 'jetty_underside', 'gable_infill', 'dormer', 'EYE']

EYE = np.eye(3)


@dataclass(frozen=True)
class Opening:
    """A rectangular opening in a wall, in wall coordinates."""

    s0: float
    t0: float
    s1: float
    t1: float
    kind: str = 'window'
    #: A doorway with no door in it, which joins two rooms of the house built with its inside.
    leafless: bool = False

    def overlaps(self, s0: float, t0: float, s1: float, t1: float, margin: float = 0.0) -> bool:
        return not (s1 <= self.s0 - margin or s0 >= self.s1 + margin
                    or t1 <= self.t0 - margin or t0 >= self.t1 + margin)


class WallFrame:
    """Wall coordinates over a local frame."""

    def __init__(self, origin: Vec, right: Vec, up: Vec = (0, 1, 0)) -> None:
        self.origin = np.asarray(origin, dtype='f8')
        self.right = unit_vector(right)
        self.up = unit_vector(up)
        self.normal = cross(self.right, self.up)

    def at(self, s: float, t: float, d: float = 0.0) -> np.ndarray:
        return self.origin + self.right * s + self.up * t + self.normal * d


DOOR_REVEAL = 0.32


def wall_panel(frame: Frame, material: str, wall: WallFrame, width: float, height: float,
               openings: Sequence[Opening] = (), reveal: float = 0.12, reveal_material: str | None = None,
               inset: float = 0.0, door_reveal: float = DOOR_REVEAL) -> None:
    """A wall plane with its openings cut out and their reveals; ``inset`` pushes it inward.

    A door's reveal is ``door_reveal`` deep, so the door stands back in the thickness of the wall.
    """
    ss = sorted({0.0, width, *(o.s0 for o in openings), *(o.s1 for o in openings)})
    tt = sorted({0.0, height, *(o.t0 for o in openings), *(o.t1 for o in openings)})
    for s0, s1 in zip(ss, ss[1:]):
        for t0, t1 in zip(tt, tt[1:]):
            if s1 - s0 < 1e-4 or t1 - t0 < 1e-4:
                continue
            cs, ct = (s0 + s1) / 2, (t0 + t1) / 2
            if any(o.s0 < cs < o.s1 and o.t0 < ct < o.t1 for o in openings):
                continue
            frame.quad(material, wall.at(s0, t0, -inset), wall.at(s1, t0, -inset),
                       wall.at(s1, t1, -inset), wall.at(s0, t1, -inset))
    rm = reveal_material or material
    for o in openings:
        if o.kind == 'arch':
            continue  # an arched opening draws its own curved reveal
        d0 = -inset
        d1 = -inset - (door_reveal if o.kind == 'door' else reveal)
        frame.quad(rm, wall.at(o.s0, o.t0, d0), wall.at(o.s0, o.t0, d1),
                   wall.at(o.s0, o.t1, d1), wall.at(o.s0, o.t1, d0))
        frame.quad(rm, wall.at(o.s1, o.t0, d1), wall.at(o.s1, o.t0, d0),
                   wall.at(o.s1, o.t1, d0), wall.at(o.s1, o.t1, d1))
        frame.quad(rm, wall.at(o.s0, o.t0, d0), wall.at(o.s1, o.t0, d0),
                   wall.at(o.s1, o.t0, d1), wall.at(o.s0, o.t0, d1))
        frame.quad(rm, wall.at(o.s0, o.t1, d1), wall.at(o.s1, o.t1, d1),
                   wall.at(o.s1, o.t1, d0), wall.at(o.s0, o.t1, d0))


def beam(frame: Frame, material: str, a: np.ndarray, b: np.ndarray, width: float, depth: float,
         normal: np.ndarray, *, extend: float = 0.0, both_sides: bool = False) -> None:
    """A square-ended beam from ``a`` to ``b`` (local points), ``depth`` along ``normal`` and ``width`` across.

    The face against the wall is left out unless ``both_sides`` says the beam is seen from behind as well.
    """
    along = unit_vector(b - a)
    length = float(np.linalg.norm(b - a)) + 2 * extend
    if length < 1e-4:
        return
    n = unit_vector(normal - along * float(np.dot(normal, along)))
    across = cross(along, n)
    axes = np.stack([along, n, across])
    origin = a - along * extend - n * depth * 0.5 - across * width * 0.5
    # the face against the wall is never seen; at lower detail neither are the ends
    faces = ('xXyYzZ' if frame.detail == 0 else 'yYzZ') if both_sides else ('xXYzZ' if frame.detail == 0 else 'YzZ')
    frame.box(material, origin, axes, (length, depth, width), long_axis=0, faces=faces)


def prism(frame: Frame, material: str, center: Sequence[float], radius: float, height: float,
          sides: int = 8, *, radius_top: float | None = None, cap: bool = True) -> None:
    """An upright prism (an approximation of a cylinder or cone) standing on ``center``."""
    cx, cy, cz = center
    top = radius if radius_top is None else radius_top
    for k in range(sides):
        a0 = 2 * math.pi * k / sides
        a1 = 2 * math.pi * (k + 1) / sides
        b0 = (cx + radius * math.cos(a0), cy, cz + radius * math.sin(a0))
        b1 = (cx + radius * math.cos(a1), cy, cz + radius * math.sin(a1))
        t0 = (cx + top * math.cos(a0), cy + height, cz + top * math.sin(a0))
        t1 = (cx + top * math.cos(a1), cy + height, cz + top * math.sin(a1))
        frame.quad(material, b1, b0, t0, t1, cell=10.0)
    if cap and top > 1e-4:
        ring = [(cx + top * math.cos(2 * math.pi * k / sides), cy + height,
                 cz + top * math.sin(2 * math.pi * k / sides)) for k in range(sides)]
        frame.polygon(material, ring[::-1], u_axis=np.array([1.0, 0, 0]), v_up=np.array([0, 0, -1.0]))


# --- timber framing ------------------------------------------------------------------------------

def timber_frame(frame: Frame, wall: WallFrame, width: float, height: float, openings: Sequence[Opening],
                 stream: Stream, *, timber: str, plaster: str, style: str = 'panel',
                 post: float = 0.17, member: float = 0.11, relief: float = 0.07,
                 plaster_inset: float = 0.03, mid_rail: float | None = None, foot: float = 0.0, damage: bool = True,
                 door_reveal: float = DOOR_REVEAL) -> None:
    """A box-framed wall: posts, plates, studs, rails and braces over plaster panels.

    ``foot`` is the height of a stone plinth the framing stands on: no member starts below it. Without ``damage`` the plaster
    is whole, with no patches come away. A doorway's plaster reveal is ``door_reveal`` deep.
    ``style`` is ``'panel'`` (studs about a metre apart, braced), ``'close'`` (studs about
    0.35 m apart) or ``'grid'`` (square panels, diagonal braces).
    """
    wall_panel(frame, plaster, wall, width, height, openings, inset=plaster_inset,
               reveal=0.14, reveal_material=plaster, door_reveal=door_reveal)
    n = wall.normal
    if damage and frame.detail == 0:
        _damage(frame, wall, width, height, openings, stream.child('damage'), foot)
    depth_member = relief + plaster_inset + 0.06
    centre_d = (relief - plaster_inset - 0.06) / 2 + 0.0
    sill_h, plate_h = 0.2, 0.2

    def horizontal(t0: float, t1: float, s0: float, s1: float, w: float = member) -> None:
        # a rail between s0 and s1 at height t, broken where it crosses an opening
        t = (t0 + t1) / 2
        pieces = [(s0, s1)]
        for o in openings:
            if o.t0 - 0.05 < t < o.t1 + 0.05:
                nxt = []
                for a, b in pieces:
                    if b <= o.s0 or a >= o.s1:
                        nxt.append((a, b))
                    else:
                        if a < o.s0:
                            nxt.append((a, o.s0))
                        if b > o.s1:
                            nxt.append((o.s1, b))
                pieces = nxt
        for a, b in pieces:
            if b - a > 0.05:
                beam(frame, timber, wall.at(a, t, centre_d), wall.at(b, t, centre_d), t1 - t0, depth_member, n)

    def vertical(s: float, t0: float, t1: float, w: float = member) -> None:
        # a post or stud at s, cut around any opening that it crosses
        pieces = [(t0, t1)]
        for o in openings:
            if o.s0 - w * 0.5 < s < o.s1 + w * 0.5:
                nxt = []
                for a, b in pieces:
                    if b <= o.t0 or a >= o.t1:
                        nxt.append((a, b))
                    else:
                        if a < o.t0:
                            nxt.append((a, o.t0))
                        if b > o.t1:
                            nxt.append((o.t1, b))
                pieces = nxt
        for a, b in pieces:
            if b - a > 0.25:
                beam(frame, timber, wall.at(s, a, centre_d), wall.at(s, b, centre_d), w, depth_member, n)

    # sill and plate beams, corner posts
    horizontal(foot, foot + sill_h, 0.0, width)
    horizontal(height - plate_h, height, 0.0, width)
    vertical(post / 2, foot, height, post)
    vertical(width - post / 2, foot, height, post)
    rail = mid_rail if mid_rail is not None else foot + (height - foot) * stream.uniform(0.42, 0.56)
    if style == 'grid':
        rail = foot + (height - foot) * 0.5
    horizontal(rail - member / 2, rail + member / 2, 0.0, width)
    # studs
    spacing = {'close': 0.36, 'grid': 1.15, 'panel': stream.uniform(0.85, 1.25)}[style]
    count = max(1, round((width - post) / spacing))
    xs = [post + (width - 2 * post) * (k) / count for k in range(1, count)]
    for s in xs:
        vertical(s + stream.uniform(-0.03, 0.03), foot + sill_h, height - plate_h)
    # frame around openings
    for o in openings:
        if o.kind == 'door':
            vertical(o.s0 - member * 0.5, foot, o.t1 + 0.2, member * 1.2)
            vertical(o.s1 + member * 0.5, foot, o.t1 + 0.2, member * 1.2)
            beam(frame, timber, wall.at(o.s0 - member, o.t1 + 0.1, centre_d),
                 wall.at(o.s1 + member, o.t1 + 0.1, centre_d), 0.2, depth_member, n)
        else:
            horizontal(o.t1 + 0.02, o.t1 + 0.02 + member, o.s0 - 0.12, o.s1 + 0.12)
            horizontal(o.t0 - member - 0.02, o.t0 - 0.02, o.s0 - 0.12, o.s1 + 0.12)
            vertical(o.s0 - member * 0.5 - 0.02, o.t0 - 0.1, o.t1 + 0.1, member)
            vertical(o.s1 + member * 0.5 + 0.02, o.t0 - 0.1, o.t1 + 0.1, member)
    # braces: diagonals in panels clear of openings
    verts = sorted({post, *xs, width - post})
    bands = [(foot + sill_h, rail - member / 2), (rail + member / 2, height - plate_h)]
    for bi, (b0, b1) in enumerate(bands):
        for i, (sa, sb) in enumerate(zip(verts, verts[1:])):
            if style == 'close' and stream.uniform() > 0.12:
                continue
            if any(o.overlaps(sa, b0, sb, b1, 0.18) for o in openings):
                continue
            p = 0.55 if style == 'grid' else 0.38
            if i in (0, len(verts) - 2) and bi == 0:
                p = 0.95  # corner braces
            if stream.uniform() > p:
                continue
            up = stream.chance(0.5) if style != 'grid' else (i + bi) % 2 == 0
            ma, mb = (sa + 0.04, sb - 0.04)
            if up:
                a, b = wall.at(ma, b0 + 0.04, centre_d), wall.at(mb, b1 - 0.04, centre_d)
            else:
                a, b = wall.at(ma, b1 - 0.04, centre_d), wall.at(mb, b0 + 0.04, centre_d)
            beam(frame, timber, a, b, 0.1, depth_member * 0.9, n)
            if style == 'grid' and stream.chance(0.5):
                a2 = wall.at(ma, b1 - 0.04, centre_d) if up else wall.at(ma, b0 + 0.04, centre_d)
                b2 = wall.at(mb, b0 + 0.04, centre_d) if up else wall.at(mb, b1 - 0.04, centre_d)
                beam(frame, timber, a2, b2, 0.1, depth_member * 0.9, n)


def _damage(frame: Frame, wall: WallFrame, width: float, height: float, openings: Sequence[Opening],
            stream: Stream, foot: float) -> None:
    """Patches where the plaster has come away to show the daub or brick, mostly low on the wall."""
    count = int(width * height / 9.0 * (0.6 + stream.uniform()))
    for k in range(count):
        s = stream.child('p', k)
        low = s.chance(0.6)
        pw, ph = s.uniform(0.25, 0.75), s.uniform(0.2, 0.6)
        s0 = s.uniform(0.2, max(0.25, width - pw - 0.2))
        t0 = foot + s.uniform(0.0, 0.5) if low else s.uniform(0.3, max(0.35, height - ph - 0.3))
        if any(o.overlaps(s0, t0, s0 + pw, t0 + ph, 0.15) for o in openings):
            continue
        material = 'brick_patch' if s.chance(0.35) else 'plaster_damaged'
        d = -0.03 + 0.006
        frame.quad(material, wall.at(s0, t0, d), wall.at(s0 + pw, t0, d), wall.at(s0 + pw, t0 + ph, d),
                   wall.at(s0, t0 + ph, d), cell=0.4)


def jetty_underside(frame: Frame, material: str, timber: str, x0: float, x1: float, z_back: float,
                    z_front: float, y: float, stream: Stream, *, bracket_xs: Sequence[float] = ()) -> None:
    """The soffit under an overhanging storey: the floor boards, joist ends and a bresummer."""
    frame.quad(material, (x0, y - 0.02, z_front), (x1, y - 0.02, z_front), (x1, y - 0.02, z_back),
               (x0, y - 0.02, z_back), cell=1.5)
    spacing = 0.42
    count = max(2, int((x1 - x0) / spacing))
    for k in range(count + 1):
        x = x0 + (x1 - x0) * k / count
        beam(frame, timber, np.array([x, y - 0.12, z_back]), np.array([x, y - 0.12, z_front]), 0.1, 0.2,
             np.array([0.0, -1.0, 0.0]))
    # bresummer along the front edge, plus the sill of the wall above
    beam(frame, timber, np.array([x0, y - 0.18, z_front - 0.1]), np.array([x1, y - 0.18, z_front - 0.1]),
         0.3, 0.22, np.array([0.0, 0.0, 1.0]))
    for bx in bracket_xs:
        # a bracket: diagonal from the wall below up to the bresummer
        beam(frame, timber, np.array([bx, y - 0.7, z_back + 0.02]), np.array([bx, y - 0.15, z_front - 0.12]),
             0.12, 0.14, np.array([1.0, 0.0, 0.0]))


# --- windows and doors -----------------------------------------------------------------------------

def _casement_leaf(frame: Frame, hinge: np.ndarray, direction: np.ndarray, width: float, height: float,
                   flip: bool, frame_mat: str, glass: str) -> None:
    """A casement sash standing open: a glazed frame hinged at ``hinge`` and swung to ``direction``."""
    up = np.array([0.0, 1.0, 0.0])
    leaf = WallFrame(hinge + direction * width, -direction, up) if flip else WallFrame(hinge, direction, up)
    f = 0.045
    frame.quad(glass, leaf.at(f, f, 0.0), leaf.at(width - f, f, 0.0), leaf.at(width - f, height - f, 0.0),
               leaf.at(f, height - f, 0.0), cell=5.0)
    beam(frame, frame_mat, leaf.at(0, f / 2, 0.0), leaf.at(width, f / 2, 0.0), f, 0.05, leaf.normal)
    beam(frame, frame_mat, leaf.at(0, height - f / 2, 0.0), leaf.at(width, height - f / 2, 0.0), f, 0.05, leaf.normal)
    beam(frame, frame_mat, leaf.at(f / 2, 0, 0.0), leaf.at(f / 2, height, 0.0), f, 0.05, leaf.normal)
    beam(frame, frame_mat, leaf.at(width - f / 2, 0, 0.0), leaf.at(width - f / 2, height, 0.0), f, 0.05, leaf.normal)
    beam(frame, frame_mat, leaf.at(width / 2, 0, 0.01), leaf.at(width / 2, height, 0.01), 0.03, 0.04, leaf.normal)
    beam(frame, frame_mat, leaf.at(0, height * 0.62, 0.01), leaf.at(width, height * 0.62, 0.01), 0.03, 0.04, leaf.normal)


def window(frame: Frame, wall: WallFrame, o: Opening, stream: Stream, *, frame_mat: str, glass: str,
           shutter_mat: str | None = None, shutters: str = 'open', sill_mat: str | None = None,
           reveal: float = 0.14, flower_box: str | None = None, shutter_offset: float = 0.015,
           sash: str = 'closed', greenery: str | None = None, see_through: bool = False) -> None:
    """A casement set into an opening: sash, mullion, glass, sill, optional shutters and planter.

    ``sash`` is ``'closed'``, ``'left'``, ``'right'`` or ``'both'``: the leaves that stand open, swung
    out on their hinges over a dark room with a curtain. ``greenery`` fills a window box with
    ``'flowers'``, ``'herbs'`` or ``'trailing'`` ivy and geraniums (``flower_box`` is the box's material;
    the old flag sets flowers). ``shutter_offset`` is how far the back of an open shutter stands off the
    wall plane: on a framed wall it clears the timbers, which stand proud of the plaster. ``see_through`` is for a wall
    with a room behind it: the glass is ``glass_clear``, nothing dark stands behind it, the sash is finished on both faces and the
    streak under the sill stops at the foot of the wall.
    """
    n = wall.normal
    d = -reveal + 0.05
    w, h = o.s1 - o.s0, o.t1 - o.t0
    f = 0.055
    if see_through:
        glass = 'glass_clear'
    if frame.detail >= 1:
        frame.quad(glass, wall.at(o.s0, o.t0, d), wall.at(o.s1, o.t0, d), wall.at(o.s1, o.t1, d),
                   wall.at(o.s0, o.t1, d), cell=9.0)
        for t in (o.t0 + f / 2, o.t1 - f / 2):
            beam(frame, frame_mat, wall.at(o.s0, t, d + 0.02), wall.at(o.s1, t, d + 0.02), f, 0.07, n)
        for s in (o.s0 + f / 2, o.s1 - f / 2):
            beam(frame, frame_mat, wall.at(s, o.t0, d + 0.02), wall.at(s, o.t1, d + 0.02), f, 0.07, n)
        if shutter_mat and shutters == 'open':
            axes_s = np.stack([wall.right, wall.up, wall.normal])
            sw = w / 2 * 0.98
            frame.box(shutter_mat, wall.at(o.s0 - 0.03 - sw, o.t0, shutter_offset), axes_s, (sw, h, 0.035), long_axis=1)
            frame.box(shutter_mat, wall.at(o.s1 + 0.03, o.t0, shutter_offset), axes_s, (sw, h, 0.035), long_axis=1)
        return
    if greenery is None and flower_box:
        greenery = 'flowers'
    half_w = w / 2
    # a dark room behind: opened leaves show it, closed ones the glass in front of it
    if not see_through:
        frame.quad('interior', wall.at(o.s0, o.t0, d - 0.04), wall.at(o.s1, o.t0, d - 0.04), wall.at(o.s1, o.t1, d - 0.04),
                   wall.at(o.s0, o.t1, d - 0.04), cell=5.0)
    if sash == 'closed':
        frame.quad(glass, wall.at(o.s0, o.t0, d), wall.at(o.s1, o.t0, d), wall.at(o.s1, o.t1, d),
                   wall.at(o.s0, o.t1, d), cell=5.0)
    else:
        if sash in ('left', 'right'):
            sx0, sx1 = (o.s1 - half_w, o.s1) if sash == 'left' else (o.s0, o.s0 + half_w)
            frame.quad(glass, wall.at(sx0, o.t0, d), wall.at(sx1, o.t0, d), wall.at(sx1, o.t1, d),
                       wall.at(sx0, o.t1, d), cell=5.0)
        swing = 0.95 + 0.5 * stream.uniform()
        if sash in ('left', 'both'):
            direction = wall.right * math.cos(swing) + wall.normal * math.sin(swing)
            _casement_leaf(frame, wall.at(o.s0 + 0.02, o.t0, d + 0.04), unit_vector(direction), half_w - 0.02, h,
                           False, frame_mat, glass)
        if sash in ('right', 'both'):
            swing2 = 0.95 + 0.5 * stream.uniform()
            direction = -wall.right * math.cos(swing2) + wall.normal * math.sin(swing2)
            _casement_leaf(frame, wall.at(o.s1 - 0.02, o.t0, d + 0.04), unit_vector(direction), half_w - 0.02, h,
                           True, frame_mat, glass)
        # a curtain drawn back to one side
        side = o.s0 if stream.chance(0.5) else o.s1 - 0.28
        if not see_through:
            frame.quad('curtain', wall.at(side, o.t0 + h * 0.18, d - 0.01), wall.at(side + 0.28, o.t0 + h * 0.18, d - 0.01),
                       wall.at(side + 0.28, o.t1, d - 0.01), wall.at(side, o.t1, d - 0.01), cell=0.3)
    sash_mat = frame_mat
    beam(frame, sash_mat, wall.at(o.s0, o.t0 + f / 2, d + 0.02), wall.at(o.s1, o.t0 + f / 2, d + 0.02), f, 0.07, n, both_sides=see_through)
    beam(frame, sash_mat, wall.at(o.s0, o.t1 - f / 2, d + 0.02), wall.at(o.s1, o.t1 - f / 2, d + 0.02), f, 0.07, n, both_sides=see_through)
    beam(frame, sash_mat, wall.at(o.s0 + f / 2, o.t0, d + 0.02), wall.at(o.s0 + f / 2, o.t1, d + 0.02), f, 0.07, n, both_sides=see_through)
    beam(frame, sash_mat, wall.at(o.s1 - f / 2, o.t0, d + 0.02), wall.at(o.s1 - f / 2, o.t1, d + 0.02), f, 0.07, n, both_sides=see_through)
    if sash == 'closed':
        mullions = 0 if w < 0.85 else 1 if w < 1.5 else 2
        for k in range(1, mullions + 1):
            sm = o.s0 + w * k / (mullions + 1)
            beam(frame, sash_mat, wall.at(sm, o.t0, d + 0.025), wall.at(sm, o.t1, d + 0.025), 0.04, 0.06, n, both_sides=see_through)
        if h > 0.9:
            t = o.t0 + h * 0.64
            beam(frame, sash_mat, wall.at(o.s0, t, d + 0.025), wall.at(o.s1, t, d + 0.025), 0.04, 0.06, n, both_sides=see_through)
    # a dark streak washed down the wall from the sill
    foot = o.t0 - 0.08 - (0.9 + 0.6 * stream.uniform())
    if see_through:
        # a walker passes under a jettied wall, where a streak reaching below it would hang in the way
        foot = max(foot, 0.0)
    if foot < o.t0 - 0.1:
        frame.quad('stain', wall.at(o.s0 - 0.02, foot, 0.012), wall.at(o.s1 + 0.02, foot, 0.012),
                   wall.at(o.s1 + 0.02, o.t0 - 0.08, 0.012), wall.at(o.s0 - 0.02, o.t0 - 0.08, 0.012), cell=0.4,
                   fade=(0.0, 0.34))
    # sill
    beam(frame, sill_mat or frame_mat, wall.at(o.s0 - 0.07, o.t0 - 0.03, 0.045),
         wall.at(o.s1 + 0.07, o.t0 - 0.03, 0.045), 0.06, 0.2, n)
    axes = np.stack([wall.right, wall.up, wall.normal])
    if shutter_mat and shutters != 'none':
        if shutters == 'open':
            sw = w / 2 * 0.98
            frame.box(shutter_mat, wall.at(o.s0 - 0.03 - sw, o.t0, shutter_offset), axes, (sw, h, 0.035), long_axis=1)
            frame.box(shutter_mat, wall.at(o.s1 + 0.03, o.t0, shutter_offset), axes, (sw, h, 0.035), long_axis=1)
        else:
            frame.box(shutter_mat, wall.at(o.s0 - 0.02, o.t0, shutter_offset - 0.015), axes, (w + 0.04, h, 0.035),
                      long_axis=1)
    if greenery:
        from openglcontext_towns.props import blob
        box_mat = flower_box or frame_mat
        frame.box(box_mat, wall.at(o.s0 - 0.04, o.t0 - 0.22, 0.01), axes, (w + 0.08, 0.17, 0.22), long_axis=0)
        count = max(3, int(w / 0.14))
        colours = stream.choice((('flower_red', 'flower_white'), ('flower_yellow', 'flower_red'),
                                 ('flower_pink', 'flower_white'), ('flower_white', 'flower_yellow')))
        for k in range(count):
            sx = o.s0 + w * (k + 0.5) / count
            p = wall.at(sx, o.t0 - 0.02 + stream.uniform(0, 0.05), 0.1 + stream.uniform(-0.02, 0.05))
            blob(frame, 'leaf' if k % 3 else 'leaf_light', tuple(p), 0.105 + stream.uniform(0, 0.06), squash=0.8)
            if greenery == 'flowers' and stream.chance(0.85):
                blob(frame, stream.choice(colours), tuple(wall.at(sx + stream.uniform(-0.04, 0.04),
                     o.t0 + 0.09 + stream.uniform(0, 0.05), 0.12 + stream.uniform(0, 0.06))), 0.05)
            if greenery == 'trailing' or (greenery == 'flowers' and k % 3 == 0):
                for j in range(3):
                    blob(frame, 'ivy', tuple(wall.at(sx + stream.uniform(-0.03, 0.03), o.t0 - 0.28 - 0.17 * j,
                                                     0.15 - 0.02 * j)), 0.07 - 0.01 * j, squash=1.4)
            if greenery == 'herbs' and stream.chance(0.5):
                blob(frame, 'leaf_light', tuple(wall.at(sx, o.t0 + 0.14, 0.14)), 0.07, squash=1.6)


def door(frame: Frame, wall: WallFrame, o: Opening, *, door_mat: str, iron: str, frame_mat: str,
         stone: str, reveal: float = DOOR_REVEAL, step: bool = True, canopy: tuple[str, str] | None = None,
         stream: Stream | None = None, ajar: float = 0.0, see_through: bool = False) -> None:
    """A door standing back in the wall: lined reveal, planked leaf, battens, straps, studs, handle,
    a threshold and a stepped doorstep, and optionally a pent-roof hood on brackets.

    ``canopy`` is the ``(tile, edge)`` material pair of the hood. ``ajar`` is how far the leaf is open, 0 shut to 1 swung in square to the wall on its
    hinges (the left-hand jamb), and past 1 beyond square, with the doorway dark behind it. ``see_through`` is for a door
    a walker goes through: nothing stands behind the leaf, the leaf has no gaps in it, the lining is slimmer and the upper step is level
    with the threshold's foot.
    """
    n = wall.normal
    axes = np.stack([wall.right, wall.up, wall.normal])
    w, h = o.s1 - o.s0, o.t1 - o.t0
    back = -reveal + 0.06          # the leaf's back face
    leaf = 0.05
    # timber lining of the reveal: two jambs and a head, so the recess reads as a framed doorway
    lining = 0.07 if see_through else 0.13
    frame.box(frame_mat, wall.at(o.s0, 0.0, -reveal), axes, (lining, h, reveal + 0.035), long_axis=1)
    frame.box(frame_mat, wall.at(o.s1 - lining, 0.0, -reveal), axes, (lining, h, reveal + 0.035), long_axis=1)
    frame.box(frame_mat, wall.at(o.s0, h - lining, -reveal), axes, (w, lining, reveal + 0.035), long_axis=0)
    inner0, inner1 = o.s0 + lining, o.s1 - lining
    iw, ih = inner1 - inner0, h - lining
    swing = ajar * math.pi / 2.0
    right, up = wall.right, wall.up
    turned = np.stack([right * math.cos(swing) - n * math.sin(swing), up, right * math.sin(swing) + n * math.cos(swing)])
    hinge = wall.at(inner0, 0.0, back)

    def leaf_box(material: str, s: float, t: float, d: float, size: tuple[float, float, float], long_axis: int | None = None) -> None:
        """A piece of the leaf at ``s`` across from the hinge, ``t`` up and ``d`` out from the leaf's back face, turned with the leaf."""
        if ajar <= 0.0:
            frame.box(material, wall.at(inner0 + s, t, back + d), axes, size, long_axis=long_axis)
        else:
            frame.box(material, hinge + up * t + turned[0] * s + turned[2] * d, turned, size, long_axis=long_axis)

    if ajar > 0.0 and not see_through and 'opening_dark' in frame.mesh.materials:
        frame.quad('opening_dark', wall.at(inner0, 0.0, back - 0.05), wall.at(inner1, 0.0, back - 0.05), wall.at(inner1, ih, back - 0.05),
                   wall.at(inner0, ih, back - 0.05), cell=30.0)
    # leaf: vertical planks with a hair of shadow between them
    planks = max(4, round(iw / 0.15))
    pw = iw / planks
    for k in range(planks):
        leaf_box(door_mat, k * pw + 0.004, 0.06, 0.0, (pw - 0.008, ih - 0.06, leaf), 1)
    if see_through:
        # a core inside the planks, so the joints between them show wood rather than what is behind the door
        leaf_box(door_mat, 0.0, 0.06, 0.006, (iw, ih - 0.06, leaf - 0.012), 1)
    # ledges across the front, and the nails that hold them
    for t in (0.28, ih * 0.5, ih - 0.28):
        leaf_box(door_mat, 0.01, t - 0.07, leaf, (iw - 0.02, 0.14, 0.03), 0)
        for k in range(1, 4):
            leaf_box(iron, iw * k / 4 - 0.015, t - 0.015, leaf + 0.03, (0.03, 0.03, 0.02))
    # strap hinges: long iron bands from the hinge side, with pintles on the jamb
    for t in (0.3, ih - 0.3):
        leaf_box(iron, 0.0, t - 0.04, leaf + 0.03, (iw * 0.72, 0.08, 0.014), 0)
        frame.box(iron, wall.at(inner0 - 0.012, t - 0.05, back + 0.02), axes, (0.05, 0.1, 0.07))
        leaf_box(iron, iw * 0.72 - 0.06, t - 0.06, leaf + 0.03, (0.06, 0.12, 0.014))
    # latch plate and a ring handle
    hx, ht = inner1 - 0.2, ih * 0.46
    leaf_box(iron, hx - 0.05 - inner0, ht - 0.12, leaf + 0.03, (0.1, 0.24, 0.015))
    ring = [(0.0, 0.07), (0.05, 0.05), (0.07, 0.0), (0.05, -0.05), (0.0, -0.07), (-0.05, -0.05), (-0.07, 0.0),
            (-0.05, 0.05)]
    for (rx, rt) in ring:
        leaf_box(iron, hx + rx - 0.012 - inner0, ht + rt - 0.012, leaf + 0.045, (0.024, 0.024, 0.02))
    # a studded door-head: a row of iron bosses under the lintel
    # threshold: a worn stone slab across the doorway
    frame.box(stone, wall.at(o.s0 - 0.03, -0.12, -reveal), axes, (w + 0.06, 0.2, reveal + 0.1))
    if step:
        frame.box(stone, wall.at(o.s0 - 0.25, -0.3, 0.0), axes, (w + 0.5, 0.36 if see_through else 0.42, 0.5))
        frame.box(stone, wall.at(o.s0 - 0.4, -0.35, 0.45), axes, (w + 0.8, 0.38, 0.4))
    # heavy lintel above, and brackets to carry a hood
    beam(frame, frame_mat, wall.at(o.s0 - 0.14, h + 0.1, 0.0), wall.at(o.s1 + 0.14, h + 0.1, 0.0), 0.22, 0.28, n)
    if canopy is not None:
        _hood(frame, wall, o, h, canopy, frame_mat)


#: The thickness of a door's hood, metres: the tiles on their boards.
HOOD_THICKNESS = 0.07


def _hood(frame: Frame, wall: WallFrame, o: Opening, h: float, canopy: tuple[str, str], frame_mat: str) -> None:
    """A pent-roof hood over a door: tiles on top, boards under them, closed at the edges and the front, on rafters and brackets
    that lie under the boards."""
    tile, edge = canopy
    reach = 0.9
    back_top, front_top = h + 0.9, h + 0.32
    left, right = o.s0 - 0.3, o.s1 + 0.3
    thick = HOOD_THICKNESS

    def top(d: float) -> float:
        return back_top + (front_top - back_top) * d / reach

    def point(s: float, d: float, lower: float = 0.0) -> np.ndarray:
        return wall.at(s, top(d) - lower, d)

    frame.quad(tile, point(left, reach), point(right, reach), point(right, 0.0), point(left, 0.0), cell=0.4)
    frame.quad(edge, point(left, 0.0, thick), point(right, 0.0, thick), point(right, reach, thick), point(left, reach, thick), cell=0.4)
    frame.quad(edge, point(left, reach, thick), point(right, reach, thick), point(right, reach), point(left, reach), cell=0.4)
    frame.quad(edge, point(left, 0.0, thick), point(left, reach, thick), point(left, reach), point(left, 0.0), cell=0.4)
    frame.quad(edge, point(right, reach, thick), point(right, 0.0, thick), point(right, 0.0), point(right, reach), cell=0.4)
    for s in (o.s0 - 0.12, o.s1 + 0.12):
        beam(frame, frame_mat, point(s, 0.02, thick + 0.08), point(s, reach - 0.04, thick + 0.08), 0.1, 0.1, wall.right)
        beam(frame, frame_mat, wall.at(s, top(0.02) - thick - 0.7, 0.02), point(s, reach - 0.14, thick + 0.13), 0.1, 0.12, wall.right)


# --- roofs -----------------------------------------------------------------------------------------

#: How far a ridge cap's crown stands above the ridge, and its half width at most, metres. The cap lies along the roof's own
#: pitch, so the same distance clear of the tiles all the way down; it is narrower on a roof of small span.
RIDGE_LIFT = 0.04
RIDGE_HALF = 0.26


def gable_roof(frame: Frame, *, tile: str, edge: str, x0: float, x1: float, z_back: float, z_front: float,
               y_eave: float, ridge_axis: str, pitch: float, eave_over: float = 0.45, gable_over: float = 0.3,
               thick: float = 0.11, ridge_cap: str | None = None, cell: float = 0.5,
               hip: bool = False) -> dict[str, float]:
    """A gabled roof over a rectangle; returns its ridge height and the span, for the gables to use."""
    tanp = math.tan(math.radians(pitch))
    if ridge_axis == 'x':
        length, span = x1 - x0, z_front - z_back
    else:
        length, span = z_front - z_back, x1 - x0
    half = span / 2
    H = half * tanp
    ye = -eave_over * tanp
    zo = half + eave_over
    xs0, xs1 = -gable_over, length + gable_over

    def place(c: tuple[float, float, float]) -> tuple[float, float, float]:
        xc, yc, zc = c
        if ridge_axis == 'x':
            return (x0 + xc, y_eave + yc, (z_back + z_front) / 2 + zc)
        return ((x0 + x1) / 2 + zc, y_eave + yc, z_front - xc)

    def quad(mat: str, a: tuple, b: tuple, c: tuple, d: tuple, **kw: object) -> None:
        frame.quad(mat, place(a), place(b), place(c), place(d), **kw)

    if hip:
        return _hip_roof(frame, place, tile, edge, length, span, tanp, eave_over, thick, ridge_cap, cell)
    # far slope (z' < 0) and near slope (z' > 0), wound to face up and outward
    quad(tile, (xs1, ye, -zo), (xs0, ye, -zo), (xs0, H, 0), (xs1, H, 0), cell=cell)
    quad(tile, (xs0, ye, zo), (xs1, ye, zo), (xs1, H, 0), (xs0, H, 0), cell=cell)
    drop = thick
    quad(edge, (xs0, ye - drop, -zo), (xs1, ye - drop, -zo), (xs1, H - drop, 0), (xs0, H - drop, 0), cell=cell)
    quad(edge, (xs1, ye - drop, zo), (xs0, ye - drop, zo), (xs0, H - drop, 0), (xs1, H - drop, 0), cell=cell)
    # eave fascia boards
    quad(edge, (xs1, ye - drop, -zo), (xs0, ye - drop, -zo), (xs0, ye, -zo), (xs1, ye, -zo), cell=cell)
    quad(edge, (xs0, ye - drop, zo), (xs1, ye - drop, zo), (xs1, ye, zo), (xs0, ye, zo), cell=cell)
    # rake boards along the gable ends
    xe = xs0
    quad(edge, (xe, ye - drop, -zo), (xe, H - drop, 0), (xe, H, 0), (xe, ye, -zo), cell=cell)
    quad(edge, (xe, H - drop, 0), (xe, ye - drop, zo), (xe, ye, zo), (xe, H, 0), cell=cell)
    xe = xs1
    quad(edge, (xe, H - drop, 0), (xe, ye - drop, -zo), (xe, ye, -zo), (xe, H, 0), cell=cell)
    quad(edge, (xe, ye - drop, zo), (xe, H - drop, 0), (xe, H, 0), (xe, ye, zo), cell=cell)
    if ridge_cap:
        lift, wid = RIDGE_LIFT, min(RIDGE_HALF, half * 0.35)
        yl = H + lift - wid * tanp
        a, b = -gable_over - 0.02, length + gable_over + 0.02
        quad(ridge_cap, (b, yl, -wid), (a, yl, -wid), (a, H + lift, 0), (b, H + lift, 0), cell=cell)
        quad(ridge_cap, (a, yl, wid), (b, yl, wid), (b, H + lift, 0), (a, H + lift, 0), cell=cell)
    return {'ridge': H, 'span': span, 'length': length, 'tan': tanp}


def _hip_roof(frame: Frame, place: Callable[..., Any], tile: str, edge: str, length: float, span: float, tanp: float,
              over: float, thick: float, ridge_cap: str | None, cell: float) -> dict[str, float]:
    """A four-sided roof: ridge set back half a span from each end, all slopes at one pitch."""
    half = span / 2
    H = half * tanp
    ye = -over * tanp
    zo = half + over
    a = min(half, length / 2)
    xs0, xs1 = -over, length + over

    def quad(mat: str, p0: tuple, p1: tuple, p2: tuple, p3: tuple, **kw: object) -> None:
        frame.quad(mat, place(p0), place(p1), place(p2), place(p3), **kw)

    def tri(mat: str, *pts: tuple) -> None:
        points = [place(p) for p in pts]
        along = np.array(points[1]) - np.array(points[0])
        frame.polygon(mat, points, u_axis=along)

    quad(tile, (xs1, ye, -zo), (xs0, ye, -zo), (a, H, 0), (length - a, H, 0), cell=cell)
    quad(tile, (xs0, ye, zo), (xs1, ye, zo), (length - a, H, 0), (a, H, 0), cell=cell)
    tri(tile, (xs0, ye, -zo), (xs0, ye, zo), (a, H, 0))
    tri(tile, (xs1, ye, zo), (xs1, ye, -zo), (length - a, H, 0))
    d = thick
    quad(edge, (xs1, ye - d, -zo), (xs0, ye - d, -zo), (xs0, ye, -zo), (xs1, ye, -zo), cell=cell)
    quad(edge, (xs0, ye - d, zo), (xs1, ye - d, zo), (xs1, ye, zo), (xs0, ye, zo), cell=cell)
    quad(edge, (xs0, ye - d, -zo), (xs0, ye - d, zo), (xs0, ye, zo), (xs0, ye, -zo), cell=cell)
    quad(edge, (xs1, ye - d, zo), (xs1, ye - d, -zo), (xs1, ye, -zo), (xs1, ye, zo), cell=cell)
    # soffit
    quad(edge, (xs0, ye - d, -zo), (xs1, ye - d, -zo), (xs1, ye - d, zo), (xs0, ye - d, zo), cell=1.5)
    if ridge_cap and length - 2 * a > 0.2:
        lift, wid = RIDGE_LIFT, min(RIDGE_HALF, half * 0.35)
        yl = H + lift - wid * tanp
        quad(ridge_cap, (length - a, yl, -wid), (a, yl, -wid), (a, H + lift, 0), (length - a, H + lift, 0), cell=cell)
        quad(ridge_cap, (a, yl, wid), (length - a, yl, wid), (length - a, H + lift, 0), (a, H + lift, 0), cell=cell)
    return {'ridge': H, 'span': span, 'length': length, 'tan': tanp}


def gable_infill(frame: Frame, *, plaster: str, timber: str, x0: float, x1: float, z_back: float, z_front: float,
                 y_eave: float, ridge_axis: str, pitch: float, front: bool, stream: Stream,
                 framed: bool = True, window_o: Opening | None = None) -> None:
    """The triangular wall under a gable, optionally framed in timber."""
    tanp = math.tan(math.radians(pitch))
    span = (x1 - x0) if ridge_axis == 'z' else (z_front - z_back)
    half = span / 2
    H = half * tanp
    if ridge_axis == 'z':
        zc = z_front if front else z_back
        xc = (x0 + x1) / 2

        def pt(s: float, y: float) -> tuple[float, float, float]:
            return (xc + s, y_eave + y, zc)
    else:
        xe = x1 if front else x0
        zc = (z_back + z_front) / 2

        def pt(s: float, y: float) -> tuple[float, float, float]:
            return (xe, y_eave + y, zc - s)
    # the polygon is wound so that it faces outward
    a, b = (-1, 1) if front else (1, -1)
    pts = [pt(a * half, 0.0), pt(b * half, 0.0), pt(0.0, H)]
    frame.polygon(plaster, pts, u_axis=np.array(pt(b * half, 0.0)) - np.array(pt(a * half, 0.0)),
                  v_up=np.array([0, 1.0, 0]))
    if not framed:
        return
    outward = np.array([0, 0, 1.0 if front else -1.0]) if ridge_axis == 'z' else np.array([1.0 if front else -1.0, 0, 0])
    off = outward * 0.04
    # tie beam, king post, studs and raking braces
    beam(frame, timber, np.array(pt(-half, 0.1)) + off, np.array(pt(half, 0.1)) + off, 0.2, 0.14, outward)
    beam(frame, timber, np.array(pt(0, 0.1)) + off, np.array(pt(0, H - 0.12)) + off, 0.14, 0.14, outward)
    for k in (-0.5, 0.5):
        s = k * half
        top = (half - abs(s)) * tanp
        if window_o is None or abs(s) > 0.3:
            beam(frame, timber, np.array(pt(s, 0.1)) + off, np.array(pt(s, top - 0.12)) + off, 0.11, 0.12, outward)
    mid = H * 0.5
    beam(frame, timber, np.array(pt(-(half - 0.5 * half) + 0.0, mid)) + off, np.array(pt(half * 0.5, mid)) + off,
         0.12, 0.13, outward)
    for sgn in (-1, 1):
        beam(frame, timber, np.array(pt(sgn * half * 0.98, 0.15)) + off,
             np.array(pt(sgn * half * 0.45, mid)) + off, 0.1, 0.12, outward)


def chimney(frame: Frame, *, material: str, cap: str, x: float, z: float, y0: float, y1: float,
            size: tuple[float, float] = (0.8, 0.8), pots: int = 2, pot_mat: str | None = None) -> None:
    """A square stack from ``y0`` to ``y1`` with a corbelled cap and pots."""
    sx, sz = size
    frame.box(material, np.array([x - sx / 2, y0, z - sz / 2]), EYE, (sx, y1 - y0, sz), cell=2.0)
    frame.box(cap, np.array([x - sx / 2 - 0.07, y1 - 0.14, z - sz / 2 - 0.07]), EYE, (sx + 0.14, 0.16, sz + 0.14),
              cell=2.0)
    frame.box(cap, np.array([x - sx / 2 - 0.03, y1 - 0.30, z - sz / 2 - 0.03]), EYE, (sx + 0.06, 0.16, sz + 0.06),
              cell=2.0)
    if pot_mat:
        for k in range(pots):
            px = x + (k - (pots - 1) / 2) * sx * 0.45
            prism(frame, pot_mat, (px, y1 + 0.02, z), 0.13, 0.42, sides=8, radius_top=0.11)


def dormer(frame: Frame, *, x: float, width: float, base_y: float, wall_h: float, z_front_wall: float,
           y_eave: float, z_eave_front: float, main_pitch: float, plaster: str, timber: str, tile: str, edge: str,
           frame_mat: str, glass: str, stream: Stream, shutter_mat: str | None = None) -> None:
    """A gabled dormer on the front slope of a ridge-along-x roof."""
    tanp = math.tan(math.radians(main_pitch))
    top_y = base_y + wall_h
    z_hit = z_eave_front - (top_y - y_eave) / tanp
    wall = WallFrame((x - width / 2, base_y, z_front_wall), (1, 0, 0))
    o = Opening(width * 0.2, wall_h * 0.12, width * 0.8, wall_h * 0.88)
    wall_panel(frame, plaster, wall, width, wall_h, [o], reveal=0.1)
    window(frame, wall, o, stream, frame_mat=frame_mat, glass=glass, shutter_mat=shutter_mat, shutters='open',
           reveal=0.1)
    for sgn, xs in ((-1, x - width / 2), (1, x + width / 2)):
        pts = [(xs, base_y, z_front_wall), (xs, top_y, z_front_wall), (xs, top_y, z_hit)]
        frame.polygon(plaster, pts if sgn > 0 else pts[::-1])
    gable_roof(frame, tile=tile, edge=edge, x0=x - width / 2, x1=x + width / 2, z_back=z_hit - 0.35,
               z_front=z_front_wall, y_eave=top_y, ridge_axis='z', pitch=42, eave_over=0.22, gable_over=0.22,
               thick=0.08, cell=0.6)
    top = (width / 2) * math.tan(math.radians(42))
    frame.polygon(plaster, [(x - width / 2, top_y, z_front_wall), (x + width / 2, top_y, z_front_wall),
                            (x, top_y + top, z_front_wall)])


def oriel(frame: Frame, wall: WallFrame, s0: float, s1: float, t0: float, t1: float, stream: Stream, *,
          timber: str, plaster: str, glass: str, tile: str, edge: str, projection: float = 0.65,
          shutter_mat: str | None = None) -> None:
    """A box bay window corbelled out from a wall, with three glazed faces and a lean-to roof."""
    n, right, up = wall.normal, wall.right, wall.up
    w, h = s1 - s0, t1 - t0
    axes = np.stack([right, up, n])
    d = projection
    # floor and corbels
    frame.box(timber, wall.at(s0 - 0.04, t0 - 0.12, 0.0), axes, (w + 0.08, 0.14, d + 0.06), long_axis=0)
    for s in (s0 + 0.1, s1 - 0.1):
        beam(frame, timber, wall.at(s, t0 - 0.75, 0.02), wall.at(s, t0 - 0.12, d - 0.05), 0.14, 0.14, right)
    # front
    front = WallFrame(wall.at(s0, t0, d), right, up)
    op = Opening(0.18, 0.2, w - 0.18, h - 0.2)
    timber_frame(frame, front, w, h, [op], stream.child('o'), timber=timber, plaster=plaster, style='close', post=0.14)
    window(frame, front, op, stream.child('ow'), frame_mat=timber, glass=glass, shutter_mat=None, shutters='none')
    # sides: each runs out from the wall (left) or back toward it (right)
    for direction, side in ((-1, WallFrame(wall.at(s0, t0, 0.0), n, up)),
                            (1, WallFrame(wall.at(s1, t0, d), -n, up))):
        so = Opening(0.18, 0.22, d - 0.18, h - 0.22)
        timber_frame(frame, side, d, h, [so], stream.child('s', direction), timber=timber, plaster=plaster,
                     style='close', post=0.12)
        window(frame, side, so, stream.child('sw', direction), frame_mat=timber, glass=glass, shutters='none')
    # roof: a shallow lean-to from the wall down over the front
    top = t1
    y0 = top + 0.35
    frame.quad(tile, wall.at(s0 - 0.12, top, d + 0.15), wall.at(s1 + 0.12, top, d + 0.15),
               wall.at(s1 + 0.12, y0 + 0.5, 0.0), wall.at(s0 - 0.12, y0 + 0.5, 0.0), cell=0.4)
    frame.quad(edge, wall.at(s0 - 0.12, top - 0.08, d + 0.15), wall.at(s1 + 0.12, top - 0.08, d + 0.15),
               wall.at(s1 + 0.12, top, d + 0.15), wall.at(s0 - 0.12, top, d + 0.15), cell=0.5)


def arched_doorway(frame: Frame, wall: WallFrame, o: Opening, *, stone: str, rise: float = 0.5,
                   segments: int = 6) -> None:
    """A pointed-arch stone surround over a door opening: voussoirs around the head."""
    centre = (o.s0 + o.s1) / 2
    half = (o.s1 - o.s0) / 2 + 0.12
    n = wall.normal
    pts_out = []
    pts_in = []
    for k in range(segments + 1):
        a = math.pi * k / segments
        s = centre + half * math.cos(a)
        # a pointed profile: two arcs meeting at the apex
        t = o.t1 + rise * math.sin(a) ** 0.9
        pts_out.append((s, t))
        pts_in.append((centre + (half - 0.22) * math.cos(a), o.t1 + (rise - 0.1) * math.sin(a) ** 0.9))
    for k in range(segments):
        q0 = wall.at(pts_in[k][0], pts_in[k][1], 0.0)
        q1 = wall.at(pts_in[k + 1][0], pts_in[k + 1][1], 0.0)
        q2 = wall.at(pts_out[k + 1][0], pts_out[k + 1][1], 0.0)
        q3 = wall.at(pts_out[k][0], pts_out[k][1], 0.0)
        thick = n * 0.1
        frame.quad(stone, q0 + thick, q1 + thick, q2 + thick, q3 + thick, cell=1.0)
    for s in (o.s0 - 0.22, o.s1):
        frame.box(stone, wall.at(s, 0.0, -0.02), np.stack([wall.right, wall.up, wall.normal]),
                  (0.22, o.t1, 0.12))


def surround(frame: Frame, wall: WallFrame, o: Opening, material: str, *, width: float = 0.15, depth: float = 0.06) -> None:
    """A dressed frame round an opening in a flat wall: jambs, a lintel wider than the opening, and a sill."""
    axes = np.stack([wall.right, wall.up, wall.normal])
    w = width
    frame.box(material, wall.at(o.s0 - w, o.t0 - 0.06, 0.0), axes, (w, o.t1 - o.t0 + 0.06 + w, depth))
    frame.box(material, wall.at(o.s1, o.t0 - 0.06, 0.0), axes, (w, o.t1 - o.t0 + 0.06 + w, depth))
    frame.box(material, wall.at(o.s0 - w - 0.05, o.t1, 0.0), axes, (o.s1 - o.s0 + 2 * w + 0.1, w * 1.1, depth + 0.03))
    frame.box(material, wall.at(o.s0 - w - 0.04, o.t0 - 0.12, 0.0), axes, (o.s1 - o.s0 + 2 * w + 0.08, 0.07, depth + 0.07))


#: How far a balcony stands out from its wall, metres.
BALCONY_DEPTH = 1.25


def balcony(frame: Frame, wall: WallFrame, s0: float, s1: float, t: float, depth: float = BALCONY_DEPTH, *, arches: bool = True,
            clear: tuple[float, float] | None = None) -> None:
    """An open timber balcony along a wall at height ``t``: a deck on brackets, a balustrade, and an arcade of posts.

    No brace is put under it between the distances ``clear`` along the wall, where a walker passes beneath.
    """
    axes = np.stack([wall.right, wall.up, wall.normal])
    w = s1 - s0
    frame.box('oak_dark', wall.at(s0, t - 0.2, 0.0), axes, (w, 0.2, depth), long_axis=0)
    for k in range(int(w / 0.45) + 1):
        frame.box('oak_mid', wall.at(s0 + 0.45 * k - 0.03, t - 0.3, 0.0), axes, (0.08, 0.1, depth - 0.1), long_axis=2, faces='yzZxX')
    posts = max(2, round(w / 1.8) + 1)
    for k in range(posts):
        s = s0 + (w - 0.2) * k / (posts - 1) + 0.1
        beam(frame, 'oak_dark', wall.at(s, t, depth - 0.1), wall.at(s, t + 2.1, depth - 0.1), 0.14, 0.14, wall.right)
        if clear is None or not clear[0] < s < clear[1]:
            beam(frame, 'oak_dark', wall.at(s, t - 0.9, 0.05), wall.at(s, t - 0.2, depth - 0.1), 0.1, 0.1, wall.right)
    beam(frame, 'oak_dark', wall.at(s0, t + 1.0, depth - 0.1), wall.at(s1, t + 1.0, depth - 0.1), 0.1, 0.14, wall.up)
    for k in range(int(w / 0.2) + 1):
        s = s0 + 0.2 * k
        beam(frame, 'oak_mid', wall.at(s, t, depth - 0.1), wall.at(s, t + 1.0, depth - 0.1), 0.05, 0.05, wall.normal)
    beam(frame, 'oak_dark', wall.at(s0, t + 2.1, depth - 0.1), wall.at(s1, t + 2.1, depth - 0.1), 0.14, 0.18, wall.up)
    if arches:
        # a carved spandrel at the head of each bay
        for k in range(posts - 1):
            a = s0 + (w - 0.2) * k / (posts - 1) + 0.1
            b = s0 + (w - 0.2) * (k + 1) / (posts - 1) + 0.1
            for side, x in ((0, a), (1, b)):
                sgn = 1 if side == 0 else -1
                beam(frame, 'oak_dark', wall.at(x, t + 1.55, depth - 0.1), wall.at(x + sgn * 0.45, t + 2.1, depth - 0.1), 0.08, 0.1, wall.right)
