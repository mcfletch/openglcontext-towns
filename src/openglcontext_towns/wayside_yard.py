"""Wayside pieces of the farm yard: a lean-to, a woodshed, a privy, a hen house and a fenced garden bed."""
from __future__ import annotations

import math

from openglcontext_towns.frame import Frame
from openglcontext_towns.rng import Stream
from openglcontext_towns.wayside_kit import (
    block,
    disc,
    fine,
    lod,
    lump,
    near,
    rod,
    timber,
    tube,
)
from openglcontext_towns.wayside_registry import wayside


def _split_log_stack(frame: Frame, stream: Stream, x0: float, x1: float, y0: float, rows: int, z: float, size: float) -> None:
    """Split logs stacked ``rows`` high between ``x0`` and ``x1`` with their ends toward +z, standing on height ``y0``."""
    count = max(2, int((x1 - x0) / size))
    step = (x1 - x0) / count
    for row in range(rows):
        shift = 0.5 * step if row % 2 else 0.0
        for k in range(count - (1 if row % 2 else 0)):
            sk = stream.child('log', row, k)
            width = step * sk.uniform(0.82, 0.96)
            block(frame, 'oak_weathered' if (k + row) % 3 else 'oak_mid', (x0 + shift + (k + 0.5) * step, y0 + (row + 0.5) * size, z),
                  (width, size * 0.92, 0.5), yaw=sk.uniform(-0.04, 0.04), faces='xXYzZ' if fine(frame) else 'zZ')


@wayside('lean_to', radius=2.9, siting='yard', triangles=600,
         reason='The farmer built a roof of boards on posts against the weather where the cart and the tools are kept, and added a side wall when the wind came from the west.')
def lean_to(frame: Frame, stream: Stream) -> None:
    """A shed roof of boards 3.4 m wide on four posts, high at the back and low at the front, with a boarded back and one side, a hay bale, a rake and a barrow."""
    s = stream.child('lean')
    width, depth = 3.4, 2.1
    back_h, front_h = 2.5, 1.85
    for x in (-width / 2, width / 2):
        timber(frame, 'oak_dark', (x, -0.15, -depth / 2), (x, back_h, -depth / 2), 0.13, 0.13)
        timber(frame, 'oak_dark', (x, -0.15, depth / 2), (x, front_h, depth / 2), 0.12, 0.12)
    slope = math.atan2(back_h - front_h, depth)
    block(frame, 'roof_planks', (0.0, (back_h + front_h) / 2 + 0.1, 0.0), (width + 0.7, 0.07, math.hypot(depth, back_h - front_h) + 0.5), pitch=slope)
    timber(frame, 'oak_dark', (-width / 2 - 0.1, back_h - 0.1, -depth / 2), (width / 2 + 0.1, back_h - 0.1, -depth / 2), 0.14, 0.12)
    timber(frame, 'oak_dark', (-width / 2 - 0.1, front_h - 0.12, depth / 2), (width / 2 + 0.1, front_h - 0.12, depth / 2), 0.14, 0.12)
    # boards on the back and the west side
    for k in range(lod(frame, 11, 7, 4)):
        x = -width / 2 + (k + 0.5) * width / lod(frame, 11, 7, 4)
        block(frame, 'oak_weathered', (x, 0.0, -depth / 2 - 0.03), (width / lod(frame, 11, 7, 4) * 0.94, back_h - 0.35, 0.04), standing=True)
    for k in range(lod(frame, 7, 5, 3)):
        z = -depth / 2 + (k + 0.5) * depth / lod(frame, 7, 5, 3)
        block(frame, 'oak_weathered', (-width / 2 - 0.03, 0.0, z), (0.04, 1.0 + (back_h - front_h) * (1 - (k + 0.5) / lod(frame, 7, 5, 3)) + 0.6, depth / lod(frame, 7, 5, 3) * 0.94), standing=True)
    # hay bales, a barrow, a rake leaning on the back
    block(frame, 'hay', (0.8, 0.0, -0.45), (0.9, 0.45, 0.5), yaw=0.1, standing=True)
    block(frame, 'hay', (0.85, 0.45, -0.5), (0.8, 0.4, 0.45), yaw=-0.15, standing=True)
    if near(frame):
        block(frame, 'oak_weathered', (-0.7, 0.4, 0.1), (0.8, 0.04, 0.55), standing=True)
        for z in (-0.27, 0.27):
            block(frame, 'oak_weathered', (-0.7, 0.44, 0.1 + z), (0.8, 0.26, 0.03), standing=True)
        tube(frame, 'oak_mid', (-0.35, 0.42, -0.05), (0.2, 0.62, -0.2), 0.025, sides=5)
        tube(frame, 'oak_mid', (-0.35, 0.42, 0.25), (0.2, 0.62, 0.4), 0.025, sides=5)
        tube(frame, 'oak_dark', (-1.0, 0.2, 0.1), (-1.0, 0.2, 0.2), 0.2, sides=lod(frame, 10, 8, 5))
        tube(frame, 'oak_weathered', (-1.3, 0.0, -depth / 2 + 0.1), (-1.45, 1.9, -depth / 2 + 0.08), 0.022, sides=5)
        for dx in (-0.12, 0.0, 0.12):
            rod(frame, 'iron', (-1.45 + dx * 0.9, 1.88, -depth / 2 + 0.1), (-1.45 + dx * 0.9, 1.7, -depth / 2 + 0.1), 0.01, sides=3)
        block(frame, 'iron', (-1.45, 1.9, -depth / 2 + 0.1), (0.3, 0.025, 0.03))
        for k in range(5):
            sk = s.child('straw', k)
            block(frame, 'hay', (sk.uniform(-1.4, 1.4), 0.0, sk.uniform(-0.8, 0.9)), (0.18, 0.02, 0.05), yaw=sk.uniform(0, 3.1), standing=True)
    disc(frame, 'dirt_dark', (0.0, 0.01, 0.1), 2.4, sides=10, rx=2.7, stream=s.child('bare'), wobble=0.1)


@wayside('woodshed', radius=3.6, siting='yard', triangles=1300,
         reason='Split ash and oak for the winter stand dry under a plank roof open to the south, and the chopping block and axe are kept by the door of the house.')
def woodshed(frame: Frame, stream: Stream) -> None:
    """An open-fronted shed 3 m wide with a plank roof sloping to the front, filled with split logs in rows, a chopping block and an axe at the front."""
    s = stream.child('shed')
    width, depth = 3.0, 1.5
    back_h, front_h = 2.0, 1.55
    for x in (-width / 2, width / 2):
        timber(frame, 'oak_dark', (x, -0.12, -depth / 2), (x, back_h, -depth / 2), 0.12, 0.12)
        timber(frame, 'oak_dark', (x, -0.12, depth / 2), (x, front_h, depth / 2), 0.12, 0.12)
    slope = math.atan2(back_h - front_h, depth)
    block(frame, 'roof_planks', (0.0, (back_h + front_h) / 2 + 0.08, 0.0), (width + 0.5, 0.06, math.hypot(depth, back_h - front_h) + 0.4), pitch=slope)
    for k in range(lod(frame, 8, 6, 3)):
        x = -width / 2 + (k + 0.5) * width / lod(frame, 8, 6, 3)
        block(frame, 'oak_weathered', (x, 0.0, -depth / 2 - 0.03), (width / lod(frame, 8, 6, 3) * 0.94, back_h - 0.3, 0.04), standing=True)
    block(frame, 'oak_dark', (0.0, 0.0, depth / 2 - 0.05), (width - 0.1, 0.1, 0.1), standing=True)
    _split_log_stack(frame, s, -width / 2 + 0.12, width / 2 - 0.12, 0.1, lod(frame, 5, 4, 3), depth / 2 - 0.4, 0.28)
    _split_log_stack(frame, s.child('back'), -width / 2 + 0.12, width / 2 - 0.12, 0.1, lod(frame, 5, 4, 3), -depth / 2 + 0.3, 0.28)
    if near(frame):
        tube(frame, 'oak_mid', (1.7, 0.0, 1.4), (1.7, 0.45, 1.4), 0.28, sides=9)
        block(frame, 'oak_weathered', (1.7, 0.45, 1.4), (0.05, 0.38, 0.06), roll=0.3, pitch=0.2, standing=True, long_axis=1)
        block(frame, 'iron', (1.82, 0.78, 1.48), (0.18, 0.2, 0.025), yaw=0.2, roll=0.3)
        for k in range(8):
            sk = s.child('chip', k)
            a = sk.uniform(0, 6.28)
            d = sk.uniform(0.3, 0.8)
            block(frame, 'oak_weathered', (1.7 + math.cos(a) * d, 0.0, 1.4 + math.sin(a) * d), (0.12, 0.03, 0.05), yaw=a, standing=True)
    disc(frame, 'dirt_dark', (0.6, 0.01, 1.2), 1.9, sides=10, rx=2.4, stream=s.child('bare'), wobble=0.1)


@wayside('privy', radius=1.8, siting='yard', triangles=500,
         reason='The privy stands at the far end of the yard downwind of the well, a boarded hut over a pit with a bucket of lime at the door.')
def privy(frame: Frame, stream: Stream) -> None:
    """A boarded hut 1.1 m by 1.2 m and 2.1 m high with a plank door cut with a crescent, a roof sloping to the back, a bucket of lime and a stone doorstep."""
    s = stream.child('privy')
    w, d = 1.1, 1.2
    posts = [(-w / 2, -d / 2), (w / 2, -d / 2), (-w / 2, d / 2), (w / 2, d / 2)]
    for x, z in posts:
        timber(frame, 'oak_dark', (x, -0.12, z), (x, 2.0 if z > 0 else 1.75, z), 0.1, 0.1)
    count = lod(frame, 7, 5, 3)
    for side in (-1, 1):
        for k in range(count):
            z = -d / 2 + (k + 0.5) * d / count
            block(frame, 'oak_weathered', (side * (w / 2 + 0.03), 0.0, z), (0.04, 1.85 + 0.25 * (z + d / 2) / d, d / count * 0.94), standing=True)
    for k in range(count):
        x = -w / 2 + (k + 0.5) * w / count
        block(frame, 'oak_weathered', (x, 0.0, -d / 2 - 0.03), (w / count * 0.94, 1.75, 0.04), standing=True)
    block(frame, 'door_oak', (0.0, 0.0, d / 2 + 0.035), (0.8, 1.75, 0.05), standing=True)
    if near(frame):
        block(frame, 'opening_dark', (0.0, 1.45, d / 2 + 0.07), (0.16, 0.2, 0.01), roll=0.0, faces='Z')
        block(frame, 'opening_dark', (0.0, 1.3, d / 2 + 0.07), (0.08, 0.12, 0.01), faces='Z')
        block(frame, 'iron', (0.3, 0.9, d / 2 + 0.08), (0.04, 0.12, 0.02))
    slope = math.atan2(0.3, d)
    block(frame, 'roof_planks', (0.0, 1.98, 0.0), (w + 0.5, 0.05, math.hypot(d, 0.3) + 0.4), pitch=-slope)
    block(frame, 'stone_grey', (0.0, 0.0, d / 2 + 0.45), (0.9, 0.12, 0.55), standing=True)
    tube(frame, 'oak_dark', (0.95, 0.0, 0.95), (0.95, 0.32, 0.95), 0.14, 0.12, sides=lod(frame, 9, 7, 5))
    if near(frame):
        lump(frame, 'plaster_white', (0.95, 0.34, 0.95), 0.12, 0.35)
        for k in range(4):
            sk = s.child('weed', k)
            lump(frame, 'leaf_dark', (sk.uniform(-1.2, 1.2), 0.1, -0.9 - sk.uniform(0.0, 0.4)), 0.22)
    disc(frame, 'dirt_dark', (0.0, 0.01, 0.4), 1.4, sides=8, stream=s.child('bare'), wobble=0.1)


@wayside('hen_house', radius=3.3, siting='yard', triangles=1100,
         reason='The hens roost off the ground out of the fox\'s reach, a boarded coop on legs with a ramp and a run fenced with split stakes.')
def hen_house(frame: Frame, stream: Stream) -> None:
    """A coop 1.5 m by 1 m on four legs with a pitched plank roof, a pop hole and ramp, a nest box on one side, and a run fenced with stakes and rails."""
    s = stream.child('hens')
    w, d, lift = 1.5, 1.0, 0.7
    for x, z in ((-w / 2 + 0.08, -d / 2 + 0.08), (w / 2 - 0.08, -d / 2 + 0.08), (-w / 2 + 0.08, d / 2 - 0.08), (w / 2 - 0.08, d / 2 - 0.08)):
        timber(frame, 'oak_dark', (x, -0.1, z), (x, lift, z), 0.09, 0.09)
    block(frame, 'oak_weathered', (0.0, lift, 0.0), (w, 0.06, d), standing=True)
    count = lod(frame, 8, 6, 3)
    for k in range(count):
        x = -w / 2 + (k + 0.5) * w / count
        block(frame, 'oak_weathered', (x, lift + 0.06, d / 2), (w / count * 0.94, 0.9, 0.035), standing=True)
        block(frame, 'oak_weathered', (x, lift + 0.06, -d / 2), (w / count * 0.94, 0.9, 0.035), standing=True)
    for side in (-1, 1):
        block(frame, 'oak_weathered', (side * w / 2, lift + 0.06, 0.0), (0.035, 0.9, d), standing=True)
    block(frame, 'opening_dark', (-0.35, lift + 0.15, d / 2 + 0.02), (0.22, 0.3, 0.01), faces='Z')
    ridge = lift + 1.55
    for side in (-1, 1):
        block(frame, 'roof_planks', (0.0, lift + 1.2, side * 0.3), (w + 0.35, 0.04, 0.72), pitch=side * 0.65)
    block(frame, 'oak_dark', (0.0, ridge - 0.02, 0.0), (w + 0.35, 0.06, 0.08))
    # ramp with cleats
    block(frame, 'oak_weathered', (-0.35, 0.34, d / 2 + 0.45), (0.3, 0.03, 0.95), pitch=0.65)
    if near(frame):
        for k in range(4):
            block(frame, 'oak_mid', (-0.35, 0.2 + 0.14 * k, d / 2 + 0.17 + 0.2 * k), (0.28, 0.02, 0.03))
        # nest box on the east side
        block(frame, 'oak_weathered', (w / 2 + 0.3, lift + 0.1, 0.0), (0.5, 0.45, 0.6))
        block(frame, 'roof_planks', (w / 2 + 0.3, lift + 0.6, 0.0), (0.6, 0.04, 0.7), roll=-0.25)
        block(frame, 'opening_dark', (w / 2 + 0.56, lift + 0.2, 0.0), (0.01, 0.2, 0.3), faces='X')
    # the run: stakes and two rails
    corners = [(-1.9, 0.9), (1.9, 0.9), (1.9, 2.4), (-1.9, 2.4)]
    for (x0, z0), (x1, z1) in zip(corners, corners[1:] + corners[:1]):
        length = math.hypot(x1 - x0, z1 - z0)
        n = max(2, int(length / lod(frame, 0.7, 1.0, 1.8)))
        for k in range(n + 1):
            x, z = x0 + (x1 - x0) * k / n, z0 + (z1 - z0) * k / n
            timber(frame, 'oak_weathered', (x, -0.1, z), (x, 1.15, z), 0.05, 0.05)
        for y in (0.4, 0.9):
            timber(frame, 'oak_dark', (x0, y, z0), (x1, y, z1), 0.04, 0.03)
    if near(frame):
        for k, (x, z) in enumerate(((-0.8, 1.7), (0.3, 1.4), (1.0, 2.0))):
            sk = s.child('hen', k)
            a = sk.uniform(0, 6.28)
            lump(frame, 'cloth_madder' if k % 2 else 'hay', (x, 0.18, z), 0.15, 0.8)
            lump(frame, 'plain_dark', (x + math.cos(a) * 0.12, 0.34, z + math.sin(a) * 0.12), 0.06)
        block(frame, 'oak_mid', (1.3, 0.0, 1.2), (0.3, 0.1, 0.12), standing=True)
    disc(frame, 'yard_mud', (0.0, 0.01, 1.4), 1.7, sides=10, rx=2.1, stream=s.child('mud'), wobble=0.1)


@wayside('garden_bed', radius=3.7, siting='yard', triangles=1100,
         reason='Behind every house the cottager keeps a fenced bed for cabbages, onions and beans, with a wattle fence against the hens and a gate that is always latched.')
def garden_bed(frame: Frame, stream: Stream) -> None:
    """A plot 4.6 m by 3.4 m inside a low wattle fence with a gate, three raised rows of cabbages, onions and herbs, and a tripod of bean poles."""
    s = stream.child('garden')
    w, d = 4.6, 3.4
    corners = [(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)]
    for index, ((x0, z0), (x1, z1)) in enumerate(zip(corners, corners[1:] + corners[:1])):
        length = math.hypot(x1 - x0, z1 - z0)
        n = max(2, int(length / lod(frame, 0.6, 0.9, 1.6)))
        gap = (0.35, 0.65) if index == 2 else None
        for k in range(n + 1):
            f = k / n
            if gap is not None and gap[0] < f < gap[1]:
                continue
            x, z = x0 + (x1 - x0) * f, z0 + (z1 - z0) * f
            timber(frame, 'oak_weathered', (x, -0.1, z), (x, 0.95, z), 0.045, 0.045)
        if near(frame):
            for k in range(n):
                f0, f1 = k / n, (k + 1) / n
                if gap is not None and gap[0] < (f0 + f1) / 2 < gap[1]:
                    continue
                for y in (0.25, 0.45, 0.65):
                    shift = 0.03 if int(y * 10) % 2 else -0.03
                    rod(frame, 'oak_mid', (x0 + (x1 - x0) * f0, y, z0 + (z1 - z0) * f0 + shift), (x0 + (x1 - x0) * f1, y, z0 + (z1 - z0) * f1 - shift), 0.016, sides=3)
    for k in range(3):
        z = -d / 2 + 0.7 + k * 1.0
        block(frame, 'dirt_dark', (0.0, 0.0, z), (w - 0.9, 0.18, 0.55), standing=True)
        count = lod(frame, 6, 4, 2)
        for j in range(count):
            sk = s.child('plant', k, j)
            x = -w / 2 + 0.8 + (j + 0.5) * (w - 1.6) / count
            leaf = 'leaf_light'
            lump(frame, leaf, (x, 0.3, z), 0.2 + sk.uniform(0.0, 0.08), 0.7)
            if near(frame) and k == 1:
                rod(frame, 'leaf_light', (x, 0.18, z), (x + 0.02, 0.5, z + 0.03), 0.012, sides=3)
    if near(frame):
        top = (1.35, 1.9, -0.9)
        for k in range(3):
            a = 2.0 * math.pi * k / 3 + 0.4
            foot = (1.35 + math.cos(a) * 0.35, 0.0, -0.9 + math.sin(a) * 0.35)
            rod(frame, 'oak_weathered', foot, top, 0.018, sides=4)
            lump(frame, 'leaf_light', (foot[0] * 0.55 + top[0] * 0.45, 0.7, foot[2] * 0.55 + top[2] * 0.45), 0.13)
        lump(frame, 'flower_yellow', (-1.8, 0.2, 1.0), 0.1)
        lump(frame, 'flower_white', (-1.5, 0.2, 1.1), 0.1)
    disc(frame, 'dirt_dark', (0.0, 0.01, 0.0), 3.0, sides=10, rx=3.3, stream=s.child('bare'), wobble=0.1)
