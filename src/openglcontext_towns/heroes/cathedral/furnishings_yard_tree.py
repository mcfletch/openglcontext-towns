"""The apple tree of the close: a gnarled trunk, five limbs that fork and fork again, leaf sprays at their ends and red, green and russet apples.

The tree is 5 m tall with a crown about 5 m across, standing on its trunk at the origin. The trunk and branches are smooth tubes under a drawn
bark; the foliage is cut-out cards of leaf sprays standing at the tips of the branches and crossing in the crown's heart, and the apples are
small smooth solids hanging from the outer twigs. Detail 1 keeps the limbs and their forks with fewer sprays and apples; detail 2 is a trunk
and two blobs of crown.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.pieces import piece
from openglcontext_towns.heroes.cathedral.yard_sizes import YARD_SIZES
from openglcontext_towns.heroes.furnishings_workshop_shapes import ellipsoid, tube
from openglcontext_towns.heroes.yard_shapes import cross_cards
from openglcontext_towns.rng import Stream

Array = np.ndarray

#: The limbs of the main fork.
LIMBS = 5
#: The height at which the trunk forks and the crown's heart.
FORK, HEART = 1.4, 3.0


@dataclass(frozen=True)
class Branch:
    """One branch: the points of its centre line, the radius at each point and its order (0 limb, 1 branch, 2 twig)."""

    points: Array
    radii: list[float]
    order: int

    @property
    def tip(self) -> Array:
        """The end of the branch."""
        return self.points[-1]


def _bend(stream: Stream, start: Array, direction: Array, length: float, steps: int, *, rise: float, wander: float) -> Array:
    """A centre line from ``start`` along ``direction``, each step turning a little toward up by ``rise`` and aside by up to ``wander``."""
    pts = [start]
    d = direction / np.linalg.norm(direction)
    for k in range(steps):
        side = np.array([stream.child('w', k).uniform(-wander, wander), stream.child('v', k).uniform(-wander * 0.5, wander * 0.5), stream.child('u', k).uniform(-wander, wander)])
        d = d + np.array([0.0, rise, 0.0]) + side
        d = d / np.linalg.norm(d)
        pts.append(pts[-1] + d * length / steps)
    return np.array(pts)


def _taper(count: int, base: float, tip: float) -> list[float]:
    return [base + (tip - base) * (k / (count - 1)) ** 0.8 for k in range(count)]


def grow(seed: int = 3) -> tuple[Array, Array, list[Branch], list[Array]]:
    """The tree's skeleton: the trunk's centre line and radii, every branch, and the places a leaf spray stands (the tips and the forks).

    The limbs leave the trunk at ``FORK``, each in its own direction round the compass and rising at about 50 degrees; forks leave a limb at
    0.4, 0.65 and 0.85 of its length; twigs leave a fork at 0.5 and 0.9. The result is the same for the same ``seed``.
    """
    stream = Stream('apple-tree', seed)
    trunk = np.array([(0.1 * math.sin(3.1 * t), 0.2 + (FORK - 0.2) * t, 0.09 * math.cos(2.3 * t) - 0.09) for t in np.linspace(0.0, 1.0, 9)])
    trunk_r = [0.42, 0.3, 0.27, 0.26, 0.25, 0.24, 0.23, 0.22, 0.2]
    branches: list[Branch] = []
    tufts: list[Array] = []
    for k in range(LIMBS):
        s = stream.child('limb', k)
        theta = math.tau * k / LIMBS + 0.4 + s.uniform(-0.15, 0.15)
        phi = math.radians(s.uniform(34.0, 48.0))
        origin = trunk[-1] + np.array([0.0, -0.08 * (k % 3), 0.0])
        direction = np.array([math.cos(theta) * math.cos(phi), math.sin(phi), math.sin(theta) * math.cos(phi)])
        points = _bend(s, origin, direction, s.uniform(2.7, 3.2), 9, rise=0.05, wander=0.12)
        radii = _taper(len(points), 0.15, 0.04)
        limb = Branch(points, radii, 0)
        branches.append(limb)
        tufts.append(limb.tip)
        tufts.append(points[7])
        tufts.append(points[4])
        for j, at in enumerate((0.4, 0.65, 0.85)):
            b = s.child('fork', j)
            index = int(at * (len(points) - 1))
            parent_dir = points[min(index + 1, len(points) - 1)] - points[index]
            azimuth = math.atan2(parent_dir[2], parent_dir[0]) + (1.0 if (j + k) % 2 else -1.0) * b.uniform(0.7, 1.1)
            elevation = math.radians(b.uniform(28.0, 48.0))
            direction = np.array([math.cos(azimuth) * math.cos(elevation), math.sin(elevation), math.sin(azimuth) * math.cos(elevation)])
            fork_points = _bend(b, points[index], direction, b.uniform(1.1, 1.6) * (1.1 - 0.25 * j), 7, rise=0.05, wander=0.12)
            fork = Branch(fork_points, _taper(len(fork_points), radii[index] * 0.55, 0.012), 1)
            branches.append(fork)
            tufts.append(fork.tip)
            tufts.append(fork_points[4])
            tufts.append(fork_points[2])
            for m, mid in enumerate((0.5, 0.9)):
                c = b.child('twig', m)
                at_index = int(mid * (len(fork_points) - 1))
                a2 = azimuth + (1.0 if m else -1.0) * c.uniform(0.6, 1.0)
                twig_dir = np.array([math.cos(a2) * 0.8, c.uniform(0.2, 0.6), math.sin(a2) * 0.8])
                twig_points = _bend(c, fork_points[at_index], twig_dir, c.uniform(0.5, 0.85), 7, rise=0.05, wander=0.1)
                twig = Branch(twig_points, _taper(len(twig_points), 0.016, 0.005), 2)
                branches.append(twig)
                tufts.append(twig.tip)
    return trunk, np.array(trunk_r), branches, tufts


def _draw_tubes(f: Frame, trunk: Array, trunk_r: Array, branches: list[Branch]) -> None:
    """The trunk with its root flare and roots, and every branch of the orders the detail keeps."""
    sides = (12, 8, 5)[f.detail]
    keep = (2, 1, 0)[f.detail]
    wobble = Stream('apple-bark')
    radii = [float(r) * (1.0 + 0.1 * math.sin(k * 2.3 + 0.5)) for k, r in enumerate(trunk_r)]
    tube(f, 'bark_apple', [tuple(p) for p in trunk], radii, count=sides, ends=True)
    if f.detail == 0:
        for k in range(5):
            a = math.tau * k / 5 + wobble.child(k).uniform(-0.3, 0.3)
            root = [(r * math.cos(a), 0.22 * (1.0 - r) ** 2 + 0.03 - 0.01 * r, r * math.sin(a)) for r in np.linspace(0.2, 1.0, 8)]
            tube(f, 'bark_apple', root, [0.13, 0.11, 0.09, 0.07, 0.055, 0.04, 0.03, 0.02], count=5)
    for b in branches:
        if b.order > keep:
            continue
        tube(f, 'bark_apple', [tuple(p) for p in b.points], b.radii, count=(sides, max(5, sides - 3), 4)[b.order] if f.detail == 0 else (sides, 4, 3)[b.order], ends=True)


def _draw_foliage(f: Frame, tufts: list[Array], branches: list[Branch]) -> None:
    """Leaf sprays at the tips, bigger sprays across the crown's heart, and the fruit."""
    stream = Stream('apple-leaves')
    step = (1, 2, 1)[min(f.detail, 2)]
    for k, tip in enumerate(tufts):
        if k % step:
            continue
        s = stream.child('tip', k)
        size = s.uniform(1.0, 1.35)
        material = ('card_apple_leaf', 'card_apple_leaf_pale', 'card_apple_leaf_dark', 'card_apple_fruit')[k % 4]
        cross_cards(f, material, 'apple_fruit' if material == 'card_apple_fruit' else 'apple_leaf', (tip[0], tip[1] + size * 0.32, tip[2]), size * 0.95, size, count=3 if f.detail == 0 else 2, yaw=s.uniform(0.0, math.pi))
    # the heart of the crown: broad dark cards across the middle where the branches are, so that the tree does not show daylight through its centre
    for k in range(18 if f.detail == 0 else 9):
        s = stream.child('heart', k)
        a = s.uniform(0.0, math.tau)
        r = s.uniform(0.2, 1.5) ** 1.0
        centre = (math.cos(a) * r, HEART + s.uniform(-0.6, 0.9) - 0.3 * (r / 1.5), math.sin(a) * r)
        cross_cards(f, 'card_apple_leaf_dark', 'apple_leaf', centre, 1.5, 1.4, count=2, yaw=s.uniform(0.0, math.pi))
    # the skirt: dark cards low round the crown, where the limbs spread and the underside would show daylight
    for k in range(12 if f.detail == 0 else 6):
        s = stream.child('skirt', k)
        a, r = math.tau * k / (12 if f.detail == 0 else 6) + s.uniform(-0.2, 0.2), s.uniform(1.3, 2.1)
        cross_cards(f, 'card_apple_leaf_dark', 'apple_leaf', (math.cos(a) * r, s.uniform(2.3, 2.9), math.sin(a) * r), 1.2, 1.1, count=2, yaw=a)
    # the outer crown: pale sprays on the leaves' skyward side
    for k in range(14 if f.detail == 0 else 7):
        s = stream.child('skin', k)
        a, e = s.uniform(0.0, math.tau), s.uniform(0.2, 1.1)
        r = 2.0 * s.uniform(0.85, 1.0)
        centre = (math.cos(a) * math.cos(e) * r, HEART + 0.2 + math.sin(e) * 1.4, math.sin(a) * math.cos(e) * r)
        cross_cards(f, 'card_apple_leaf_pale', 'apple_leaf', centre, 1.1, 1.1, count=2, yaw=a)
    if f.detail >= 1:
        return
    fruit = ('apple_red', 'apple_green', 'apple_russet', 'apple_red')
    count = 0
    for k, tip in enumerate(tufts):
        s = stream.child('fruit', k)
        if s.uniform() < 0.55 and count < 44:
            radius = s.uniform(0.04, 0.052)
            at = (tip[0] + s.uniform(-0.12, 0.12), tip[1] + s.uniform(0.0, 0.2), tip[2] + s.uniform(-0.12, 0.12))
            ellipsoid(f, fruit[k % 4], (at[0], at[1] - radius, at[2]), (radius, radius * 0.92, radius), count=7, rows=5)
            count += 1


@piece('yard_tree_apple', YARD_SIZES['yard_tree_apple'], 'an old apple tree 5 m tall: a thick gnarled trunk in grey bark, five limbs forking into twigs, leaf sprays and red, green and russet apples',
       kind='tree', budget=15000, tags=('garth', 'tree'))
def apple_tree(f: Frame) -> None:
    """The apple tree at three levels: limbs, forks, twigs, sprays and fruit; limbs, forks and fewer sprays; a trunk and two crown blobs."""
    if f.detail >= 2:
        tube(f, 'bark_apple', [(0.0, 0.0, 0.0), (0.0, 0.8, 0.0), (0.03, 1.6, 0.0), (0.0, 2.4, 0.0)], [0.4, 0.28, 0.22, 0.14], count=6)
        ellipsoid(f, 'leaf_dark', (0.0, 3.3, 0.0), (2.4, 1.5, 2.4), count=8, rows=5)
        ellipsoid(f, 'leaf', (0.3, 4.1, -0.2), (1.5, 0.9, 1.5), count=6, rows=4)
        return
    trunk, trunk_r, branches, tufts = grow()
    _draw_tubes(f, trunk, trunk_r, branches)
    _draw_foliage(f, tufts, branches)
