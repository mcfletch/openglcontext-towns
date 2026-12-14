"""The furnisher's own moves, on the demonstration house."""
import numpy as np
import pytest

from openglcontext_towns.townhouse.floorplan import plan_floors
from openglcontext_towns.townhouse.furnisher import Furnisher
from openglcontext_towns.townhouse.shell import shell_of


@pytest.fixture(scope='module')
def plan(town, spec, hero_lib):
    return plan_floors(spec, shell_of(spec, town.seed, hero_lib))


def test_a_snapshot_takes_back_what_was_placed_after_it(plan, spec, town):
    f = Furnisher(plan, spec, town.seed)
    room = plan.rooms_on(0)[0]
    free = f.floors[0].grid.open.copy()
    state = f.snapshot()
    first = f.open(room, 'round_table', room.rect.centre)
    assert first is not None and len(f.placements) == 1
    f.light(room, 1.0, 2.0, -1.0, (1.0, 1.0, 1.0), 4.0, 5.0)
    f.reserve(room, room.rect)
    f.restore(state)
    assert f.placements == [] and f.lights == []
    assert f.floors[0].taken == [] and np.array_equal(f.floors[0].grid.open, free)
    again = f.open(room, 'round_table', room.rect.centre)
    assert again == first


def test_open_passes_over_the_places_to_avoid(plan, spec, town):
    f = Furnisher(plan, spec, town.seed)
    room = plan.rooms_on(0)[0]
    first = f.open(room, 'stool', room.rect.centre)
    assert first is not None
    f.restore(f.snapshot())
    other = Furnisher(plan, spec, town.seed).open(room, 'stool', room.rect.centre, avoid=[(first.x, first.z)])
    assert other is not None and (other.x, other.z) != (first.x, first.z)
