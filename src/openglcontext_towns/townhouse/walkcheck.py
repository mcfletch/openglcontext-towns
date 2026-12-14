"""Walking a written house with the engine's own character controller, as ``oglc-view``'s walk mode does.

:func:`walk_house` loads the file, makes its shapes the physics world's scenery as walk mode does, stands the viewer's
avatar in the street and walks it through the front door, into every room, up the stair storey by storey and back out.
The way across each floor comes from the floor plan's grid; whether the avatar gets there is the physics' answer, so a
doorway too narrow, a beam too low, a step too high or anything left in the way is found.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from OpenGLContext.loaders.gltf.loader import load_gltf
from OpenGLContext.move.physicswalk import PhysicsWalkMixin
from OpenGLContext.physics.service import Physics
from OpenGLContext.physics.settings import PhysicsDefinition

from openglcontext_towns.townhouse.floorplan import FloorPlan, Room, door_landing
from openglcontext_towns.townhouse.footprints import footprint
from openglcontext_towns.townhouse.furnish import Furnished, furnished_grid, wing_furnished
from openglcontext_towns.townhouse.furnisher import Placement
from openglcontext_towns.townhouse.newel import Newel
from openglcontext_towns.townhouse.walkgrid import WalkGrid

__all__ = ['Leg', 'Walk', 'walk_house', 'room_goal', 'stand_at']

#: Walking pace, metres a second, and the time of one step.
PACE = 1.4
STEP = 1.0 / 60.0
#: How near a corner of the way the avatar comes before it makes for the next, and how near in height it must end.
NEAR = 0.14
LEVEL = 0.25
#: How near a step of a newel stair, 0.2 m from the next, the avatar comes before it makes for the next.
STEP_NEAR = 0.06
#: The lines up a newel stair that are tried in turn, as metres added to the radius of the line of the treads' middles. The open
#: risers and the rails catch a capsule on some lines of a stair and not on others a few centimetres away; the stair is climbed when
#: one line is.
SPIRAL_LINES = (0.0, -0.05, 0.15)


@dataclass(frozen=True)
class Leg:
    """One stretch of the walk: where it was going and whether the avatar got there."""

    name: str
    arrived: bool
    goal: tuple[float, float, float]
    reached: tuple[float, float, float]


@dataclass(frozen=True)
class Walk:
    """The whole walk."""

    legs: tuple[Leg, ...]

    @property
    def ok(self) -> bool:
        return all(leg.arrived for leg in self.legs)

    def report(self) -> str:
        return '\n'.join('%-4s %-28s goal %s reached %s' % ('ok' if leg.arrived else 'STOP', leg.name,
                         tuple(round(float(v), 2) for v in leg.goal), tuple(round(float(v), 2) for v in leg.reached))
                         for leg in self.legs)


def stand_at(grid: WalkGrid, plan: FloorPlan, piece: Placement) -> tuple[float, float] | None:
    """The reachable place nearest to ``piece``, within a pace and a half of its footprint: where a customer or a worker stands."""
    rect = footprint(piece.name, piece.x, piece.z, piece.yaw, piece.scale)
    spots = grid.reach(plan.entry(0)).points(rect.grown(1.5))
    return min(spots, key=lambda s: math.dist(s, (piece.x, piece.z))) if spots else None


def room_goal(grid: WalkGrid, plan: FloorPlan, room: Room) -> tuple[float, float] | None:
    """The place in a room a visit goes to: the reachable place nearest its middle."""
    spots = grid.reach(plan.entry(room.storey)).points(room.rect)
    return min(spots, key=lambda s: math.dist(s, room.rect.centre)) if spots else None


class _Walker(PhysicsWalkMixin):
    """Walk mode with no window: the scene and a physics world stepped by the caller."""

    def __init__(self, scene: Any) -> None:
        self.sg = scene
        self.physics = Physics(PhysicsDefinition(mode='inline'))
        bounds = self.buildPhysicsWorld()
        if bounds is None:
            raise ValueError('the scene has nothing to walk on')


class _Avatar:
    def __init__(self, walker: _Walker, feet: tuple[float, float, float]) -> None:
        self.character = walker.physics.add_character(capabilities=walker.characterCapabilities(1.0), position=feet,
                                                      gravity=walker.physicsGravity)
        self.character.framed = False
        self.legs: list[Leg] = []

    @property
    def position(self) -> tuple[float, float, float]:
        x, y, z = (float(v) for v in self.character.position)
        return x, y, z

    def toward(self, x: float, z: float, near: float = NEAR) -> bool:
        """Walk straight at ``(x, z)``, stopping within ``near`` of it; False if the avatar stops short."""
        x0, _, z0 = self.position
        for _ in range(int((math.hypot(x - x0, z - z0) / PACE * 2.0 + 2.0) / STEP)):
            here = self.position
            dx, dz = x - here[0], z - here[2]
            away = math.hypot(dx, dz)
            if away < near:
                break
            self.character.set_move((dx / away, 0.0, dz / away), 'walk', min(PACE, away * 6.0))
            self.character.update(STEP)
        self.character.set_move((0.0, 0.0, 0.0), 'walk', 0.0)
        for _ in range(20):
            self.character.update(STEP)
        here = self.position
        return math.hypot(x - here[0], z - here[2]) < NEAR * 2.5

    def corner(self, name: str, at: tuple[float, float], height: float, spiral: bool, last: bool) -> bool:
        """Make for a corner of a stair's way, arriving at it. A capsule 0.6 m across rests on the nosings of the treads of a spiral
        stair, 0.2 m deep, a step or two off the tread under its middle, so on a spiral only the corner at the end of the stair is
        held to its height and the others are passed on the way; an avatar that leaves the stair or stops on it does not arrive."""
        if not spiral:
            return self.go(name, [at], height)
        if not last:
            self.toward(*at, STEP_NEAR)
            return True
        return self.go(name, [at], height, STEP_NEAR)

    def go(self, name: str, way: Sequence[tuple[float, float]], height: float, near: float = NEAR, level: float = LEVEL) -> bool:
        """Follow the corners of ``way``, each to within ``near``, and arrive ``height`` up, give or take ``level``."""
        ok = all(self.toward(x, z, near) for x, z in way)
        here = self.position
        goal = (way[-1][0], height, way[-1][1])
        ok = ok and abs(here[1] - height) < level and math.hypot(here[0] - goal[0], here[2] - goal[2]) < NEAR * 2.5
        self.legs.append(Leg(name, ok, goal, here))
        return ok


def walk_house(glb: str | Path, plan: FloorPlan, furnished: Furnished) -> Walk:
    """Walk the house written to ``glb`` from the street into every room and back; the walk stops at the first failure."""
    door = plan.shell.front_door
    assert door is not None
    x = door.centre + 0.03
    first: Walk | None = None
    for line in SPIRAL_LINES if isinstance(plan.stair, Newel) else (0.0,):
        walker = _Walker(load_gltf(str(glb)).group)
        try:
            avatar = _Avatar(walker, (x, 0.3, 2.2))
            _tour(avatar, plan, furnished, x, line)
            walk = Walk(tuple(avatar.legs))
        finally:
            walker.physics.close()
        if walk.ok:
            return walk
        first = first or walk
    assert first is not None
    return first


def _wing(avatar: _Avatar, plan: FloorPlan, furnished: Furnished, index: int, here: tuple[float, float]) -> tuple[float, float] | None:
    """Walk from ``here`` on storey ``index`` through the doorway into the cross wing's room and back; where the walker stands then, or None on a failure."""
    wing, inside = plan.shell.annex, plan.wing
    assert wing is not None and inside is not None
    storey = plan.shell.storeys[index]
    floor = storey.floor
    door = next(a for a in storey.on('F') if a.kind == 'wing_door')
    landing = door_landing(storey, door)
    way = furnished_grid(plan, furnished, index).reach(here).way_to(*landing)
    if way is None:
        avatar.legs.append(Leg(f'no way to the wing door on storey {index}', False, (0.0, floor, 0.0), avatar.position))
        return None
    if not avatar.go(f'to the wing door on storey {index}', way, floor):
        return None
    own = wing_furnished(plan, furnished)
    grid = furnished_grid(inside, own, index)
    for room in inside.rooms_on(index):
        goal = room_goal(grid, inside, room)
        across = grid.reach(inside.entry(index)).way_to(*goal) if goal is not None else None
        if across is None:
            avatar.legs.append(Leg(f'no way to wing-{room.id}', False, (0.0, floor, 0.0), avatar.position))
            return None
        there = [wing.point(index, x, z) for x, z in across]
        if not avatar.go(f'wing-{room.id}', [(door.centre, storey.front - 0.1), *there], floor):
            return None
        if not avatar.go(f'back from wing-{room.id}', [*reversed(there), (door.centre, storey.front - 0.1), landing], floor):
            return None
    return landing


def _on_line(stair: Newel, x: float, z: float, line: float) -> tuple[float, float]:
    """The point ``(x, z)`` of a newel stair's way moved ``line`` metres out from the stair's post."""
    cx, cz = stair.centre
    away = math.hypot(x - cx, z - cz)
    return (x, z) if away < 1e-6 else (cx + (x - cx) * (away + line) / away, cz + (z - cz) * (away + line) / away)


def _tour(avatar: _Avatar, plan: FloorPlan, furnished: Furnished, door_x: float, line: float = 0.0) -> None:
    inside = plan.entry(0)
    ground = plan.shell.storeys[0].floor
    front = plan.shell.storeys[0].front
    if not avatar.go('street to the doorstep', [(door_x, front + 0.8)], 0.0):
        return
    if not avatar.go('through the front door', [(door_x, front + 0.2), inside], ground):
        return
    here = inside
    count = len(plan.shell.storeys)
    stair = plan.stair
    spiral = isinstance(stair, Newel)
    for index in range(count):
        floor = plan.shell.storeys[index].floor
        grid = furnished_grid(plan, furnished, index)
        for room in plan.rooms_on(index):
            goal = room_goal(grid, plan, room)
            way = grid.reach(here).way_to(*goal) if goal is not None else None
            if way is None:
                avatar.legs.append(Leg(f'no way to {room.id}', False, (0.0, floor, 0.0), avatar.position))
                return
            if not avatar.go(room.id, way, floor):
                return
            here = way[-1]
        if plan.wing is not None:
            found = _wing(avatar, plan, furnished, index, here)
            if found is None:
                return
            here = found
        if index == 0:
            for tag, piece in furnished.tags:
                goal = stand_at(grid, plan, piece)
                way = grid.reach(here).way_to(*goal) if goal is not None else None
                if way is None:
                    avatar.legs.append(Leg(f'no way to the {tag}', False, (0.0, floor, 0.0), avatar.position))
                    return
                if not avatar.go(f'the {tag} ({piece.name})', way, floor):
                    return
                here = way[-1]
        if index + 1 < count:
            assert stair is not None
            rise = plan.shell.storeys[index + 1].floor - floor
            way = grid.reach(here).way_to(*stair.entry('up'))
            if way is None or not avatar.go(f'to the stair on storey {index}', way, floor):
                if way is None:
                    avatar.legs.append(Leg(f'no way to the stair on storey {index}', False, (0.0, floor, 0.0), avatar.position))
                return
            climb = stair.way_up(rise)
            for k, (px, pz, up) in enumerate(climb[1:], 1):
                if isinstance(stair, Newel) and k < len(climb) - 1:
                    px, pz = _on_line(stair, px, pz, line)
                if not avatar.corner(f'up from storey {index}, corner {k}', (px, pz), floor + up, spiral, k == len(climb) - 1):
                    return
            here = stair.entry('down')
    # and down again, out into the street
    for index in range(count - 1, 0, -1):
        assert stair is not None
        floor = plan.shell.storeys[index].floor
        below = plan.shell.storeys[index - 1].floor
        way = furnished_grid(plan, furnished, index).reach(here).way_to(*stair.entry('down'))
        if way is None or not avatar.go(f'back to the head of the stair on storey {index}', way, floor):
            return
        steps = stair.way_up(floor - below)
        for k, (px, pz, up) in enumerate(reversed(steps[:-1]), 1):
            if isinstance(stair, Newel) and k < len(steps) - 1:
                px, pz = _on_line(stair, px, pz, line)
            if not avatar.corner(f'down to storey {index - 1}, corner {k}', (px, pz), below + up, spiral, k == len(steps) - 1):
                return
        here = stair.entry('up')
    way = furnished_grid(plan, furnished, 0).reach(here).way_to(*inside)
    if way is None or not avatar.go('back to the door', way, ground):
        return
    if not avatar.go('out into the street', [(door_x, front + 0.2), (door_x, 2.2)], 0.0):
        return
    passage = next((r for r in plan.rooms_on(0) if r.kind == 'passage'), None)
    if passage is not None:
        # a carriage goes in at the arch in the street wall and out into the yard
        x = passage.rect.centre[0]
        yard = plan.shell.storeys[0].inner.z0 - 1.5
        avatar.go('through the carriage passage to the yard', [(x, 2.2), (x, front + 0.2), (x, yard)], 0.0)
