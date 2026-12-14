"""Write ``src/openglcontext_towns/townhouse/tradesizes.py``: the floor each trade prop, good and tavern piece covers, measured from its model.

    python tools/townhouse/sizes.py

A figure is ``(x0, x1, z0, z1, top)`` in the model's frame, each rounded outward to a centimetre so that the model lies inside it.
Run it again when a prop or a good changes shape; ``tests/townhouse/test_footprints.py`` fails for every figure a model has outgrown.
"""
from __future__ import annotations

import math
from pathlib import Path

from OpenGLContext import atomicfiles

from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.library import hero_library
from openglcontext_towns.heroes.trades import GOODS, TRADE_PIECES
from openglcontext_towns.textures import texture_directory

#: Pieces of the general library that the taverns use and the furnisher's own table does not hold.
TAVERN_PIECES = ('bar_stool', 'dice_and_cups', 'lantern_hanging', 'wall_pegs')

TARGET = Path(__file__).resolve().parents[2] / 'src' / 'openglcontext_towns' / 'townhouse' / 'tradesizes.py'

HEAD = '''"""The floor each trade prop, each good and each tavern piece covers, measured from the models by ``tools/townhouse/sizes.py``.

A figure is ``(x0, x1, z0, z1, top)`` as in :data:`openglcontext_towns.townhouse.footprints.SIZES`.
"""
from __future__ import annotations

TRADE_SIZES: dict[str, tuple[float, float, float, float, float]] = {
'''


def _down(v: float) -> float:
    return math.floor(v * 100 - 1e-6) / 100


def _up(v: float) -> float:
    return math.ceil(v * 100 + 1e-6) / 100


def main() -> None:
    library = hero_library(texture_directory())
    lines = []
    for name in sorted(TRADE_PIECES) + sorted('good_' + g for g in GOODS) + sorted(TAVERN_PIECES):
        low, high = furnishing_model(library, name).bounds()
        figure = (_down(float(low[0])), _up(float(high[0])), _down(float(low[2])), _up(float(high[2])), _up(float(high[1])))
        lines.append('    %r: (%.2f, %.2f, %.2f, %.2f, %.2f),' % ((name, *figure)))
    atomicfiles.write_text(str(TARGET), HEAD + '\n'.join(lines) + '\n}\n')
    print('wrote %d figures to %s' % (len(lines), TARGET))


if __name__ == '__main__':
    main()
