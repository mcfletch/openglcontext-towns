"""The size of each model of the close: width, height and depth in metres, with the front toward +z.

The plan lays the models out from these figures and each model is drawn to them, so a footprint in the plan is the footprint of its model.
"""
from __future__ import annotations

__all__ = ['YARD_SIZES', 'WALL_THICK', 'WALL_HEIGHT', 'GATE_REACH']

#: The close wall: its thickness, and its height to the top of the coping.
WALL_THICK, WALL_HEIGHT = 0.5, 2.8

#: Width, height and depth of each model.
YARD_SIZES: dict[str, tuple[float, float, float]] = {
    'yard_wall_bay_a': (3.0, 2.8, 0.62),
    'yard_wall_bay_b': (3.0, 2.8, 0.62),
    'yard_wall_bay_c': (3.0, 2.8, 0.62),
    'yard_wall_pier': (0.94, 3.3, 0.94),
    'yard_gate': (4.7, 4.42, 1.0),
    'yard_wall_postern': (2.6, 2.8, 0.62),
    'yard_hen_house': (1.72, 1.72, 2.38),
    'yard_hen': (0.2, 0.4, 0.42),
    'yard_hen_brown': (0.2, 0.4, 0.42),
    'yard_hen_speckled': (0.2, 0.4, 0.42),
    'yard_rooster': (0.24, 0.57, 0.74),
    'yard_chick': (0.08, 0.1, 0.127),
    'yard_feed_trough': (1.0, 0.27, 0.33),
    'yard_water_dish': (0.33, 0.1, 0.33),
    'yard_egg_basket': (0.34, 0.3, 0.32),
    'yard_fence_lath': (2.0, 1.1, 0.12),
    'yard_fence_gate': (1.04, 1.1, 0.12),
    'yard_bed_cabbage': (1.28, 0.55, 3.08),
    'yard_bed_leek': (1.28, 0.8, 3.08),
    'yard_bed_beans': (1.28, 1.99, 3.08),
    'yard_bed_herbs': (1.28, 0.72, 3.08),
    'yard_bed_roots': (1.28, 0.62, 3.08),
    'yard_bed_soil': (1.28, 1.23, 3.08),
    'yard_cane_teepee': (0.92, 1.82, 0.85),
    'yard_compost_heap': (2.3, 1.31, 1.62),
    'yard_woodpile': (2.6, 1.55, 1.17),
    'yard_chopping_block': (1.24, 1.09, 1.0),
    'yard_washing_line': (6.07, 2.11, 0.12),
    'yard_rain_barrel': (0.77, 3.0, 0.88),
    'yard_well': (2.3, 2.74, 1.65),
    'yard_bench_stone': (1.68, 0.46, 0.52),
    'yard_fountain': (1.94, 1.5, 1.94),
    'yard_watering_can': (0.21, 0.35, 0.55),
    'yard_wheelbarrow': (0.62, 0.56, 1.3),
    'yard_skep_stand': (0.96, 0.9, 0.54),
    'yard_tree_apple': (5.3, 5.3, 6.0),
}

#: How far a gate reaches to either side of its centre line: half its width.
GATE_REACH = {'yard_gate': 2.3, 'yard_wall_postern': 1.3}
