"""The lamps of the tavern that cast shadows: the two fires over the hearth, standing clear of the bar and the stone."""
from openglcontext_towns.heroes.tavern.hearth import COUNTER
from openglcontext_towns.heroes.tavern.layout import lamps
from openglcontext_towns.heroes.tavern.plan import TavernPlan


def test_only_the_hearth_fires_cast_shadows():
    casting = [lamp.name for lamp in lamps(TavernPlan()) if lamp.shadows]
    assert casting == ['hearth-south', 'hearth-north']


def test_the_fires_stand_above_the_bar_top_so_that_the_bar_shadows_what_is_behind_it():
    assert all(lamp.y > COUNTER for lamp in lamps(TavernPlan()) if lamp.shadows)
