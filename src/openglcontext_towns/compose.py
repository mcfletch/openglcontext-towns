"""A building made of several volumes: the main block and a wing at the frontage that stands out from it.

Each volume is built by the house routines with a roof of its own, and where two roofs meet they interpenetrate, which makes the
valley. The footprints (:func:`openglcontext_towns.biography.footprints`) list every volume, so overlap tests, road clearance and the walker's
colliders see the same plan the walls make.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from openglcontext_towns.annexes import lean_to_annex
from openglcontext_towns.arcade import arcade_bays
from openglcontext_towns.frame import Frame
from openglcontext_towns.house import HouseSpec, build_house, build_massing
from openglcontext_towns.rng import Stream
from openglcontext_towns.ruins import SOOT, ruin_spec

__all__ = ['build_building', 'build_volumes', 'cross_wing_spec', 'main_block_spec', 'wing_layout']

#: How far a wing's back and side walls stand inside the main block's, so two walls never lie in one plane.
INSET = 0.06
#: The width of the front door of a house, and the wall left between it and the wing.
DOOR_WIDTH = 1.0
DOOR_BESIDE_WING = 0.3


def main_block_spec(spec: HouseSpec) -> HouseSpec:
    """The main block of a house with a cross wing: set back by the wing's projection and without the wing."""
    return replace(spec, depth=spec.depth - spec.cross_wing_proj, cross_wing=0.0, cross_wing_proj=0.0)


def cross_wing_spec(spec: HouseSpec) -> HouseSpec:
    """The wing: as wide as its fraction of the house, as deep as the house, its ridge toward the street, with no door or trade."""
    width = max(3.2, spec.width * spec.cross_wing)
    return replace(spec, width=width - INSET, depth=spec.depth - INSET, pictures='', ridge_axis='z', roof_kind='gable', hip=False, chimney='none',
                   dormers=0, shop=False, sign=False, awning=None, lanterns=0, barrels=0, oriel=None, arch=None, balcony=None,
                   ext_stair=False, wing=0.0, wing_depth=0.0, front_gable=0.0, turret=0, entrance=False, back_door=False,
                   cross_wing=0.0, cross_wing_proj=0.0, pots=0.0, flowers=False, trade='', arcade=False, porch=False, civic=False,
                   clock=False, annex_depth=0.0, bay=None, recess=0.0, wing_door=None)


def build_building(frame: Frame, spec: HouseSpec, stream: Stream, *, massing: bool = False) -> dict[str, float]:
    """Build the house and its volumes into ``frame``; returns the roof's ridge height and the top of its walls."""
    build = build_massing if massing else build_house
    if spec.state in SOOT:
        if frame.weathering is not None:
            frame.mesh.flush_boxes()
            frame.weathering.soot = max(frame.weathering.soot, SOOT[spec.state])
        if spec.state == 'ruin':
            spec = ruin_spec(spec)
    result = _volumes(frame, spec, stream, build)
    if spec.annex_depth > 0.8:
        lean_to_annex(frame, spec, stream.child('annex'), massing=massing)
    return result


def _door_beside_wing(width: float, door_x: float, lo: float, hi: float) -> float:
    """``door_x`` moved, where the door it places stands behind a wing across ``lo`` to ``hi``, to the nearest place in front of the main block's wall."""
    least, most = 0.35, width - DOOR_WIDTH - 0.35
    at = max(least, min(most, door_x * width))
    if at + DOOR_WIDTH <= lo - DOOR_BESIDE_WING or at >= hi + DOOR_BESIDE_WING:
        return door_x
    places = [(least, lo - DOOR_BESIDE_WING - DOOR_WIDTH), (hi + DOOR_BESIDE_WING, most)]
    nearest = [min(max(at, a), b) for a, b in places if a <= b]
    return min(nearest, key=lambda place: abs(place - at)) / width if nearest else door_x


def _arcade_door_beside_wing(width: float, door_x: float, lo: float, hi: float) -> float:
    """``door_x`` moved, where the arcade bay it picks for the door stands behind a wing across ``lo`` to ``hi``, to the nearest bay in front of the main block's wall."""
    bays = arcade_bays(width)
    clear = [c for c in bays if c + DOOR_WIDTH / 2 <= lo - DOOR_BESIDE_WING or c - DOOR_WIDTH / 2 >= hi + DOOR_BESIDE_WING]
    here = min(bays, key=lambda c: abs(c / width - door_x))
    if here in clear or not clear:
        return door_x
    return min(clear, key=lambda c: abs(c - here)) / width


def wing_layout(spec: HouseSpec) -> tuple[HouseSpec, HouseSpec, float] | None:
    """The main block, the wing and the wing's left edge ``x`` of a house with a cross wing; None for a house without one.

    The main block is as built behind the wing: with no windows on the side the wing stands against or across its back wall
    where the wing covers it. A pane there lay in the plane of the wing's wall, or showed through the wing's own window.
    A spec with a ``wing_door`` (any value) is for a house built with its inside: a doorway in the main block's front wall, on every
    storey, opens into the wing at the middle of its width, except in a house with a carriage arch or an arcade.
    """
    if spec.cross_wing <= 0.0 or spec.cross_wing_proj < 0.8:
        return None
    wing = cross_wing_spec(spec)
    x0 = INSET if spec.cross_wing_side < 0 else spec.width - wing.width - INSET
    place = _arcade_door_beside_wing if spec.arcade and len(spec.storeys) > 1 else _door_beside_wing
    main = replace(main_block_spec(spec), covered_side=spec.cross_wing_side, back_blind=(x0, x0 + wing.width),
                   door_x=place(spec.width, spec.door_x, x0, x0 + wing.width), wing_door=None)
    if spec.wing_door is not None and spec.arch is None and not spec.arcade:
        main = replace(main, wing_door=x0 + (wing.width - DOOR_WIDTH) / 2)
    return main, wing, x0


def build_volumes(frame: Frame, spec: HouseSpec, stream: Stream, *, massing: bool = False) -> dict[str, float]:
    """Build the house and its cross wing, if it has one, into ``frame``; returns the roof's ridge height and the top of its walls."""
    build = build_massing if massing else build_house
    return _volumes(frame, spec, stream, build)


def _volumes(frame: Frame, spec: HouseSpec, stream: Stream, build: Callable[..., dict[str, float]]) -> dict[str, float]:
    layout = wing_layout(spec)
    if layout is None:
        return build(frame, spec, stream)
    main, wing, x0 = layout
    result = build(_beside(frame, (0.0, 0.0, -spec.cross_wing_proj), frame.hollow), main, stream.child('main'))
    # a wing the main block has no doorway into has no inside: its openings keep their dark backing
    other = build(_beside(frame, (x0, 0.0, 0.0), main.wing_door is not None), wing, stream.child('wing'))
    return {'ridge': max(result['ridge'], other['ridge']), 'eave': result['eave']}


def _beside(frame: Frame, point: tuple[float, float, float], hollow: bool) -> Frame:
    """A frame at ``point`` of ``frame`` drawing into the same mesh at the same level of detail."""
    placed = Frame(frame.mesh, frame.point(point), frame.yaw, None, detail=frame.detail)
    placed.hollow = hollow
    return placed
