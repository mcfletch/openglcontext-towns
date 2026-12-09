"""The size of each model of the close: width, height and depth in metres, with the front toward +z.

The plan lays the models out from these figures and each model is drawn to them, so a footprint in the plan is the footprint of its model.
"""
from __future__ import annotations

__all__ = ['YARD_SIZES', 'WALL_THICK', 'WALL_HEIGHT', 'GATE_REACH']

#: The close wall: its thickness, and its height to the top of the coping.
WALL_THICK, WALL_HEIGHT = 0.5, 2.8

#: Width, height and depth of each model.
YARD_SIZES: dict[str, tuple[float, float, float]] = {
    'yard_wall_bay_a': (3.0, 2.9, 0.62),
    'yard_wall_bay_b': (3.0, 2.9, 0.62),
    'yard_wall_bay_c': (3.0, 3.1, 0.7),
    'yard_wall_pier': (0.9, 3.3, 0.9),
    'yard_gate': (4.6, 4.0, 1.0),
    'yard_wall_postern': (2.6, 3.0, 0.7),
    'yard_hen_house': (1.6, 1.75, 2.1),
    'yard_hen': (0.2, 0.4, 0.42),
    'yard_hen_brown': (0.2, 0.4, 0.42),
    'yard_hen_speckled': (0.2, 0.4, 0.42),
    'yard_rooster': (0.24, 0.58, 0.52),
    'yard_chick': (0.08, 0.1, 0.1),
    'yard_feed_trough': (1.0, 0.26, 0.3),
    'yard_water_dish': (0.32, 0.1, 0.32),
    'yard_egg_basket': (0.32, 0.22, 0.32),
    'yard_fence_lath': (2.0, 1.1, 0.14),
    'yard_fence_gate': (1.0, 1.2, 0.14),
    'yard_bed_cabbage': (1.2, 0.5, 3.0),
    'yard_bed_leek': (1.2, 0.75, 3.0),
    'yard_bed_beans': (1.2, 1.9, 3.0),
    'yard_bed_herbs': (1.2, 0.6, 3.0),
    'yard_bed_roots': (1.2, 0.5, 3.0),
    'yard_bed_soil': (1.2, 0.35, 3.0),
    'yard_cane_teepee': (0.9, 1.9, 0.9),
    'yard_compost_heap': (2.4, 1.1, 1.6),
    'yard_woodpile': (2.6, 1.5, 1.0),
    'yard_chopping_block': (1.2, 0.95, 1.0),
    'yard_washing_line': (6.0, 2.1, 0.4),
    'yard_rain_barrel': (0.8, 3.0, 0.75),
    'yard_well': (1.9, 2.7, 1.5),
    'yard_bench_stone': (1.7, 0.5, 0.55),
    'yard_fountain': (1.9, 1.5, 1.9),
    'yard_watering_can': (0.5, 0.32, 0.2),
    'yard_wheelbarrow': (1.3, 0.6, 0.55),
    'yard_skep_stand': (0.9, 1.0, 0.6),
    'yard_tree_apple': (5.0, 5.0, 5.0),
}

#: How far a gate reaches to either side of its centre line: half its width.
GATE_REACH = {'yard_gate': 2.3, 'yard_wall_postern': 1.3}
