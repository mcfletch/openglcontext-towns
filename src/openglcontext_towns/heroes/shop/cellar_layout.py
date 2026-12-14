"""Where everything in the cellar stands, as data: the altar and its candles, the wine rack, the salt barrels, the crates with sigils, the sacks, the chain post and shackles, the
trunk, the loose stone over the stash, the bar of the sewer door and the lanterns on the piers.

The pieces stand where the plan's blocks (:meth:`~openglcontext_towns.heroes.shop.cellar_plan.CellarPlan.blocks`) are. Nothing here is for sale: every piece says what it is in its ``prop``, a
crate says what it holds in its ``container`` and the loose stone says what is behind it in its ``stash``. Positions are in the building's frame, so heights are negative.
"""
from __future__ import annotations

import math

from openglcontext_towns.heroes.furnishings_store_crates import CRATE_SIZE, crate_name
from openglcontext_towns.heroes.shop.layout import _Namer
from openglcontext_towns.heroes.shop.plan import ShopPlan
from openglcontext_towns.heroes.shop.store_layout import CRATE_THEMES, StorePlacement, _Put
from openglcontext_towns.rng import Stream

__all__ = ['cellar_layout', 'STASH']

#: What is behind the loose stone, as kinds of item and the notes a game may show.
STASH = {'hidden': True, 'contents': ['ring_gold', 'amulet_eye', 'scroll_single', 'dagger_curved'], 'note': 'a purse of coin, a ring, an amulet, a sealed scroll and a dagger wrapped in cloth'}

class _CellarNamer(_Namer):
    """Numbers the nodes ``cellar-<piece>-<n>``, so that they differ from the storeroom's pieces of the same name."""

    def __call__(self, name: str) -> str:
        return 'cellar-' + super().__call__(name)


def cellar_layout(plan: ShopPlan, seed: int = 7, namer: _Namer | None = None) -> list[StorePlacement]:
    """Every piece of the cellar."""
    out: list[StorePlacement] = []
    namer = namer or _CellarNamer()
    put = _Put(out, namer, 'cellar')
    stream = Stream(seed, 'cellar')
    cellar = plan.cellar
    blocks = {b.name: b for b in cellar.blocks()}
    floor = cellar.floor
    hall = cellar.rooms()['cellar']

    def centre(name: str) -> tuple[float, float]:
        b = blocks[name]
        return ((b.x0 + b.x1) / 2.0, (b.z0 + b.z1) / 2.0)

    ax, az = centre('altar')
    put('cellar_altar', ax, floor, az, 0.0)
    for k, dx in enumerate((-0.5, 0.12, 0.55)):
        put('cellar_candles', ax + dx, floor + 0.95, az + stream.child('candle', k).uniform(-0.08, 0.08), stream.child('cy', k).uniform(0.0, 6.0), solid=False)
    wx, wz = centre('wine-rack')
    put('cellar_wine_rack', wx, floor, wz, 0.0)
    sx, sz = centre('salt-barrels')
    put('cellar_barrel_salt', sx - 0.1, floor, sz - 0.32, 0.0)
    put('cellar_barrel_salt', sx - 0.1, floor, sz + 0.32, 0.4)
    for name, yaw, sigils in (('crates-left', math.pi / 2, 'ab'), ('crates-right', -math.pi / 2, 'cd'), ('crates-sigil', -math.pi / 2, 'ad')):
        b = blocks[name]
        along_z = (b.z0 + b.z1) / 2.0
        wall_x = b.x0 + CRATE_SIZE[2] / 2.0 + 0.02 if yaw > 0 else b.x1 - CRATE_SIZE[2] / 2.0 - 0.02
        columns = 2
        layers = max(1, int((b.y1 - b.y0) / CRATE_SIZE[1]))
        for col in range(columns):
            z = along_z + (col - 0.5) * (CRATE_SIZE[0] + 0.04)
            for layer in range(layers):
                sigil = sigils[(col + layer) % len(sigils)]
                holds = [stream.child('h', name, col, layer, k).choice(CRATE_THEMES[sigil]) for k in range(3)]
                put(crate_name(sigil), wall_x + (0.02 if (col + layer) % 2 else 0.0), floor + layer * CRATE_SIZE[1], z, yaw + stream.child('y', name, col, layer).uniform(-0.06, 0.06),
                    container={'name': crate_name(sigil), 'kind': 'crate', 'finish': 'oak, sigil %s' % sigil, 'locked': False, 'sigil': sigil, 'holds': holds})
    kx, kz = centre('sacks')
    put('cellar_sacks', kx, floor, kz, 0.0)
    px, pz = centre('post')
    put('cellar_chain_post', px, floor, pz, 0.0)
    put('cellar_wall_shackles', hall.x1 - 0.06, floor + 0.36, pz, -math.pi / 2, solid=False)
    tx, tz = centre('trunk')
    put('cellar_trunk', tx, floor, tz, 0.0, container={'name': 'cellar_trunk', 'kind': 'trunk', 'finish': 'black leather and iron', 'locked': True, 'lock': 'two locks',
                                                    'holds': ['cloak_folded', 'mask_pale', 'tome_skin']})
    put('cellar_loose_stone', hall.x1 + 0.05, floor + 0.85, tz - 0.55, math.pi / 2, stash=dict(STASH))
    door = cellar.sewer_door
    put('cellar_door_bar', door.x0 - 0.22, floor, hall.z1 - 0.07, 0.0, solid=False)
    for bracket in cellar.brackets():
        x, y, z = bracket.origin
        put('cellar_wall_lantern', x, y, z, bracket.yaw, solid=False)
    return out
