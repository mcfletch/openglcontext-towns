"""The hours of a town: the light, the sky and the air at each, and the form a tileset carries them in."""
from __future__ import annotations

from typing import Any

__all__ = ['MOODS', 'environment']

#: What the light, the sky and the air are at each hour of the town.
MOODS: dict[str, dict[str, Any]] = {
    'day': {'direction': (-0.45, -0.8, -0.4), 'light': (1.0, 0.95, 0.82), 'intensity': 1.25, 'ambient': 0.3, 'fog': None,
            'sky': [[0.24, 0.44, 0.78], [0.52, 0.70, 0.94], [0.82, 0.90, 0.98]], 'ground': [[0.40, 0.44, 0.36], [0.55, 0.55, 0.48]]},
    'dusk': {'direction': (-0.8, -0.3, -0.5), 'light': (1.0, 0.62, 0.34), 'intensity': 1.35, 'ambient': 0.3,
             'fog': ((0.52, 0.42, 0.46), 420.0),
             'sky': [[0.12, 0.16, 0.30], [0.55, 0.38, 0.40], [0.95, 0.62, 0.38]], 'ground': [[0.2, 0.18, 0.2], [0.35, 0.28, 0.28]]},
    'night': {'direction': (0.3, -0.55, 0.5), 'light': (0.42, 0.52, 0.85), 'intensity': 0.55, 'ambient': 0.1,
              'fog': ((0.07, 0.09, 0.15), 300.0),
              'sky': [[0.02, 0.03, 0.08], [0.06, 0.09, 0.18], [0.14, 0.18, 0.28]], 'ground': [[0.05, 0.06, 0.08], [0.08, 0.1, 0.14]]},
}


def environment(mood: str) -> dict[str, Any]:
    """The ``asset.extras.environment`` record of a tileset opening at ``mood``: sky, ground, one light and haze."""
    found = MOODS[mood]
    record: dict[str, Any] = {
        'sky': [list(c) for c in found['sky']], 'ground': [list(c) for c in found['ground']],
        'light': {'direction': list(found['direction']), 'color': list(found['light']), 'intensity': found['intensity']}}
    if found['fog'] is not None:
        record['fog'] = {'color': list(found['fog'][0]), 'range': found['fog'][1]}
    return record
