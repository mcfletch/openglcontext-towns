"""The interior of the Wyvern's Nest divided into areas that are shown and hidden apart.

An area is the walls, floors, ceiling and furnishings that come into sight together: the common room with its gallery, each room
of the upper floor, the stair in the wall that joins them, the hidden stair, the annex and the furniture of each of its private
rooms. :func:`shell_models` builds the walls of each and :func:`area_of` says which area a furnishing stands in. :mod:`openglcontext_towns.heroes.tavern.sight`
has the places each is drawn from.

The upper rooms are drawn as one piece, with the chimney stack of the hearth rising through them, and cut apart along the middle
planes of the partitions, so each room takes its own face of each partition and its own side of the stack.
"""
from __future__ import annotations

import math
from collections.abc import Callable

from opengl_extrusions import Mesh

from openglcontext_towns.frame import Frame, Weathering
from openglcontext_towns.heroes.meshsplit import Plane, clipped, wedges
from openglcontext_towns.heroes.model import Model, build_model
from openglcontext_towns.heroes.tavern import annex_inside, hearth, hearth_trim, inside, secret, upstairs
from openglcontext_towns.heroes.tavern.layout import Placement
from openglcontext_towns.heroes.tavern.plan import ROOM_ROLES, TavernPlan
from openglcontext_towns.heroes.tavern.rooms import room_span
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.rng import Stream

__all__ = ['AREAS', 'UPPER_ROOMS', 'SHELL_CUT', 'area_of', 'shell_models']

#: The rooms of the upper floor, in the order of the sorted partitions (see ``ROOM_ROLES``).
UPPER_ROOMS = ('family', 'guest-front', 'guest-east', 'guest-back', 'staff')

AREAS = ('hall', 'mural-stair', *UPPER_ROOMS, 'secret', 'annex', 'annex-north', 'annex-south')

#: The height, between the common room's boards and the floor above them, at which the chimney stack passes from the hall to the upper rooms.
SHELL_CUT = 7.17
_BELOW: Plane = ((0.0, -1.0, 0.0), -SHELL_CUT)
_ABOVE: Plane = ((0.0, 1.0, 0.0), SHELL_CUT)

#: The rooms of a furnishing's placement that are open to the common room.
_HALL = ('common', 'kitchen', 'alcove', 'gallery', 'torch')


def area_of(item: Placement, plan: TavernPlan) -> str:
    """The area the furnishing ``item`` stands in; ``ValueError`` for one out of doors."""
    if item.room in _HALL:
        return 'hall'
    if item.room == 'annex':
        return 'annex-north' if item.z > 0.0 else 'annex-south'
    if item.room == 'upstairs':
        angle = math.atan2(item.x, item.z)
        for k in range(len(ROOM_ROLES)):
            start, end = room_span(plan, k)
            if (angle - start) % (2.0 * math.pi) <= end - start:
                return UPPER_ROOMS[k]
    raise ValueError('%s in the room %r is in no area of the interior' % (item.name, item.room))


def shell_models(library: MaterialLibrary, plan: TavernPlan, *, seed: int, weathering: Callable[[], Weathering | None]) -> dict[str, Model]:
    """The walls, floors and ceilings of each area as a model at two levels of detail, by the area's name.

    The private rooms of the annex share the annex's shell, so they have none of their own.
    """
    def build(name: str, builder: Callable[[Frame], None]) -> Model:
        return build_model(library, 'interior-' + name, builder, levels=(0, 1), cell=(1.0, 3.0), weathering=weathering)

    def common_room(frame: Frame) -> None:
        inside.build_common_room(frame, plan, Stream(seed, 'in'))
        hearth.build_hearth(frame, plan, Stream(seed, 'hearth'))
        hearth.build_bar(frame, plan, Stream(seed, 'bar'))
        hearth_trim.trim_hearth(frame, plan)
        hearth_trim.trim_bar(frame, plan)

    def upper_floor(frame: Frame) -> None:
        upstairs.build_upstairs(frame, plan, Stream(seed, 'up'))
        secret.build_tells(frame, plan)

    common = build('common-room', common_room)
    floor = build('upper-floor', upper_floor)
    stack = [clipped(level, [_ABOVE]) for level in common.levels]
    angles = [room_span(plan, k)[0] for k in range(len(UPPER_ROOMS))]
    rooms = [wedges(Mesh([*upper.primitives, *above.primitives], upper.name), angles) for upper, above in zip(floor.levels, stack, strict=True)]
    shells = {'hall': Model('interior-hall', [clipped(level, [_BELOW]) for level in common.levels])}
    for k, name in enumerate(UPPER_ROOMS):
        shells[name] = Model('interior-' + name, [level[k] for level in rooms])
    shells['mural-stair'] = build('mural-stair', lambda frame: inside.build_mural_stair(frame, plan))
    shells['secret'] = build('secret', lambda frame: secret.build_stairs(frame, plan, Stream(seed, 'secret')))

    def annex_and_passage(frame: Frame) -> None:
        annex_inside.build_annex_interior(frame, Stream(seed, 'annex-in'))
        # a private room looks through its door onto the passage through the tower's wall, so the passage is drawn with the annex
        inside.build_annex_passage(frame, plan)

    shells['annex'] = build('annex', annex_and_passage)
    return shells
