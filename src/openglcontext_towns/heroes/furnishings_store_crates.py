"""The storeroom's lidded crates: shipping crates of oak with a sigil painted or burnt on the front, a stencilled label on the lid and rope handles on the ends.

Four sigils make four pieces, ``store_crate_sigil_a`` to ``_d``: a painted red ring round a six-pointed star, a burnt eye in a triangle, a painted white crescent
with three runes, and a burnt ring cut by eight spokes. Each is 0.5 m wide, 0.3 m high and 0.34 m deep and its front is toward +z. The pieces are
registered like the rest of the shop's, so a layout places them as separate nodes that share one mesh each.
"""
from __future__ import annotations

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.artwork_cellar import SIGILS
from openglcontext_towns.heroes.furnishings_base import bar, box, massing, nail
from openglcontext_towns.heroes.furnishings_shop import piece

__all__ = ['CRATE_SIZE', 'CRATE_SIGILS', 'crate_name']

#: Width, height and depth of a sigil crate.
CRATE_SIZE = (0.5, 0.3, 0.34)
#: What each sigil is called.
CRATE_SIGILS = {'a': 'a painted red ring round a six-pointed star', 'b': 'a burnt eye in a triangle', 'c': 'a painted white crescent beside three runes', 'd': 'a burnt ring cut by eight spokes'}


def crate_name(sigil: str) -> str:
    """The name of the piece with sigil ``sigil`` (``'a'`` to ``'d'``)."""
    return 'store_crate_sigil_' + sigil


def _crate(f: Frame, sigil: str) -> None:
    w, h, d = CRATE_SIZE
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    box(f, 'oak_weathered', (-w / 2, 0.0, -d / 2), (w / 2, h - 0.025, d / 2 - 0.004), grain=0, faces='xXyYz')
    box(f, 'oak_dark', (-w / 2 - 0.004, h - 0.03, -d / 2 - 0.004), (w / 2 + 0.004, h, d / 2 + 0.004), bevel=0.004, grain=0)
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            box(f, 'oak_dark', (sx * (w / 2 - 0.02) - 0.02, 0.0, sz * (d / 2 - 0.02) - 0.02), (sx * (w / 2 - 0.02) + 0.02, h - 0.03, sz * (d / 2 - 0.02) + 0.02), grain=1)
    f.quad('crate_sigil_' + sigil, (-w / 2 + 0.03, 0.02, d / 2 + 0.001), (w / 2 - 0.03, 0.02, d / 2 + 0.001), (w / 2 - 0.03, h - 0.04, d / 2 + 0.001), (-w / 2 + 0.03, h - 0.04, d / 2 + 0.001),
           uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
    box(f, 'iron', (-w / 2 - 0.004, 0.1, d / 2 - 0.004), (-w / 2 + 0.04, 0.2, d / 2 + 0.004), grain=0)
    box(f, 'iron', (w / 2 - 0.04, 0.1, d / 2 - 0.004), (w / 2 + 0.004, 0.2, d / 2 + 0.004), grain=0)
    if f.detail == 0:
        f.quad('label_neat', (-0.1, h + 0.001, 0.07), (0.1, h + 0.001, 0.07), (0.1, h + 0.001, -0.09), (-0.1, h + 0.001, -0.09), uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
        for sx in (-1.0, 1.0):
            bar(f, 'rope_silk', (sx * (w / 2 + 0.012), 0.17, -0.07), (sx * (w / 2 + 0.012), 0.17, 0.07), 0.022, 0.022)
            nail(f, (sx * (w / 2 + 0.012), 0.19, -0.075), size=0.02)
            nail(f, (sx * (w / 2 + 0.012), 0.19, 0.075), size=0.02)


def _register(sigil: str, notes: str) -> None:
    def build(f: Frame) -> None:
        _crate(f, sigil)

    piece(crate_name(sigil), CRATE_SIZE, 'a lidded oak crate with %s on its front, a stencilled label on the lid and rope handles on its ends' % notes)(build)


for _sigil, _notes in CRATE_SIGILS.items():
    assert _sigil in SIGILS
    _register(_sigil, _notes)
