"""The small creatures the shopkeeper keeps: a rat, a raven, a toad, a two-headed snake, a spider, an imp, an eyeball on legs, a bat, a jellyfish and a thing of tentacles.

Each is drawn at the origin in a pose of its own, standing on ``y = 0`` (a bat hangs below it), its front toward +x, and turned by ``yaw`` about +y. They are smooth
bodies (ellipsoids and swept tubes) under drawn skins, with glowing eyes; a creature is small and seen in shadow behind bars, so its silhouette and its eyes carry it.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_workshop_curios import spin_y
from opengl_towns.heroes.furnishings_workshop_shapes import ellipsoid, lathe, spiral, tube

__all__ = ['rat', 'raven', 'toad', 'snake_two_headed', 'spider', 'imp', 'eyeball', 'bat', 'jellyfish', 'tentacles']

Array = np.ndarray


class _Pose:
    """A creature's frame: a place, a yaw and a scale, mapping its own coordinates into the model's."""

    def __init__(self, f: Frame, x: float, y: float, z: float, yaw: float, scale: float) -> None:
        self.f = f
        self.origin = np.array([x, y, z], dtype='f8')
        self.axes = spin_y(yaw)
        self.s = scale
        self.hi = f.detail == 0

    def at(self, px: float, py: float, pz: float) -> Array:
        return self.origin + self.axes.T @ (np.array([px, py, pz]) * self.s)

    def body(self, material: str, centre: tuple[float, float, float], radii: tuple[float, float, float], *, count: int = 10, rows: int = 6, tilt: float = 0.0, uv: str = 'metric',
             bumps: Callable[[Array], Array] | None = None, cut: tuple[float, float] = (0.0, 1.0)) -> None:
        """An ellipsoid at ``centre`` (the creature's coordinates), its first radius along the creature's front, pitched ``tilt`` radians up."""
        c, sn = math.cos(tilt), math.sin(tilt)
        local = np.array([[c, sn, 0.0], [-sn, c, 0.0], [0.0, 0.0, 1.0]]) @ self.axes
        n, r = (count, rows) if self.hi else (max(5, count // 2 + 1), max(3, rows // 2 + 1))
        ellipsoid(self.f, material, self.at(*centre), tuple(v * self.s for v in radii), axes=local, count=n, rows=r, bumps=bumps, uv=uv, cut=cut)

    def tube(self, material: str, points: list[tuple[float, float, float]], radii: float | list[float], *, count: int = 6, ends: bool = True) -> None:
        r = radii if isinstance(radii, (int, float)) else list(radii)
        scaled = [v * self.s for v in r] if isinstance(r, list) else r * self.s
        tube(self.f, material, [self.at(*p) for p in points], scaled, count=count if self.hi else max(3, count - 2), ends=ends)

    def eye(self, material: str, centre: tuple[float, float, float], radius: float) -> None:
        r = radius * self.s
        ellipsoid(self.f, material, self.at(*centre), (r, r, r), count=6 if self.hi else 4, rows=4 if self.hi else 3)


def rat(f: Frame, x: float, y: float, z: float, yaw: float = 0.0, scale: float = 1.0) -> None:
    """A brown rat, 0.3 m with its tail, crouched with its head up and its whiskers forward."""
    p = _Pose(f, x, y, z, yaw, scale)
    p.body('ws_fur', (0.0, 0.048, 0.0), (0.105, 0.048, 0.042), count=12, rows=7, tilt=0.12)
    p.body('ws_fur', (0.118, 0.062, 0.0), (0.05, 0.033, 0.03), count=10, rows=6, tilt=-0.18)
    p.body('ws_tail', (0.163, 0.056, 0.0), (0.018, 0.013, 0.013), count=7, rows=4)
    for side in (-1, 1):
        p.body('ws_tail', (0.1, 0.092, side * 0.026), (0.013, 0.018, 0.004), count=6, rows=4, tilt=0.3)
        p.eye('ws_eye_red', (0.134, 0.074, side * 0.021), 0.0055)
        p.body('ws_fur', (0.075, 0.012, side * 0.035), (0.02, 0.012, 0.01), count=6, rows=4)
        p.body('ws_fur', (-0.06, 0.016, side * 0.04), (0.03, 0.016, 0.014), count=6, rows=4)
    p.tube('ws_tail', [(-0.1, 0.05, 0.0), (-0.15, 0.03, 0.05), (-0.17, 0.012, 0.0), (-0.12, 0.01, -0.06)], [0.007, 0.0055, 0.004, 0.0025], count=5)


def raven(f: Frame, x: float, y: float, z: float, yaw: float = 0.0, scale: float = 1.0) -> None:
    """A raven 0.3 m long on its feet at ``y``, the head turned a little to one side, glossy black with an amber eye."""
    p = _Pose(f, x, y, z, yaw, scale)
    p.body('ws_feather', (0.0, 0.125, 0.0), (0.1, 0.066, 0.058), count=12, rows=8, tilt=0.45)
    p.body('ws_feather', (0.09, 0.185, 0.005), (0.04, 0.038, 0.034), count=10, rows=6)
    p.body('ws_feather', (-0.085, 0.085, 0.0), (0.075, 0.018, 0.05), count=8, rows=4, tilt=-0.35)
    for side in (-1, 1):
        p.body('ws_feather', (-0.01, 0.13, side * 0.054), (0.1, 0.045, 0.014), count=10, rows=6, tilt=0.3)
        p.tube('ws_iron_black', [(0.02, 0.08, side * 0.02), (0.025, 0.04, side * 0.022), (0.03, 0.0, side * 0.024)], 0.0085, count=4)
        p.eye('ws_eye_amber', (0.108, 0.197, side * 0.026), 0.0065)
    lathe(f, 'ws_wax_black', p.at(0.122, 0.185, 0.005), [(0.02 * scale, 0.0), (0.016 * scale, 0.03 * scale), (0.006 * scale, 0.075 * scale), (0.0, 0.085 * scale)], count=8 if p.hi else 5,
          axis=tuple(p.axes.T @ np.array([1.0, -0.12, 0.0])))
    if p.hi:
        for side in (-1, 1):
            for k in range(3):
                p.tube('plain_dark', [(0.03, 0.005, side * 0.024), (0.045 + 0.01 * k, 0.004, side * (0.024 + 0.012 * (k - 1)))], 0.0025, count=3)


def toad(f: Frame, x: float, y: float, z: float, yaw: float = 0.0, scale: float = 1.0) -> None:
    """A warty toad squatting, 0.13 m long, with gold eyes set high on its head."""
    p = _Pose(f, x, y, z, yaw, scale)
    p.body('ws_toad', (0.0, 0.04, 0.0), (0.065, 0.042, 0.055), count=12, rows=8, tilt=0.1,
           bumps=lambda d: 1.0 + 0.07 * np.sin(d[:, 0] * 25.0 + d[:, 2] * 9.0) * np.sin(d[:, 2] * 21.0 - d[:, 1] * 6.0))
    p.body('ws_toad', (0.055, 0.052, 0.0), (0.03, 0.025, 0.04), count=9, rows=6)
    for side in (-1, 1):
        p.body('ws_toad', (0.065, 0.078, side * 0.024), (0.014, 0.014, 0.014), count=6, rows=4)
        p.eye('ws_eye_amber', (0.074, 0.08, side * 0.026), 0.008)
        p.body('ws_toad', (-0.03, 0.026, side * 0.056), (0.045, 0.025, 0.018), count=8, rows=5, tilt=0.5)
        p.body('ws_toad', (-0.06, 0.008, side * 0.07), (0.03, 0.01, 0.012), count=6, rows=4)
        p.body('ws_toad', (0.05, 0.015, side * 0.04), (0.02, 0.012, 0.01), count=6, rows=4)


def snake_two_headed(f: Frame, x: float, y: float, z: float, yaw: float = 0.0, scale: float = 1.0) -> None:
    """A snake 0.8 m long coiled in two turns with two heads reared from its neck, one looking left and one right, tongues out."""
    p = _Pose(f, x, y, z, yaw, scale)
    s = scale
    count = 28 if p.hi else 14
    path = spiral((0.0, 0.015, 0.0), 0.08, 2.2, 0.05, count, start=0.3, taper=0.8)
    radii = [0.006 + 0.012 * math.sin(math.pi * min(1.0, t * 1.15)) ** 0.7 for t in np.linspace(0.0, 1.0, count)]
    tube(f, 'ws_scales', [p.at(*v / s) for v in path], [r * s for r in radii], count=9 if p.hi else 5, ends=True)
    base = np.asarray(path[-1], dtype='f8')
    for k, side in enumerate((-1, 1)):
        neck = [tuple(base), tuple(base + (0.0, 0.03, 0.0)), (base[0] + 0.01, 0.1, side * 0.03), (base[0] + 0.02, 0.16 + 0.02 * k, side * 0.05), (base[0] + 0.05, 0.17 + 0.02 * k, side * 0.075)]
        p.tube('ws_scales', neck, [0.015, 0.0145, 0.012, 0.0105, 0.01], count=8)
        head = np.array(neck[-1]) + (0.012, -0.002, side * 0.006)
        p.body('ws_scales', tuple(head), (0.026, 0.011, 0.015), count=9, rows=5, tilt=-0.2)
        for eye_side in (-1, 1):
            p.eye('ws_eye_amber', (head[0] + 0.012, head[1] + 0.008, head[2] + eye_side * 0.009), 0.0035)
        if p.hi:
            tongue = np.array([head[0] + 0.024, head[1] - 0.003, head[2]])
            p.tube('ws_blood', [tuple(tongue), tuple(tongue + (0.022, 0.0, 0.0))], 0.0014, count=3)
            for fork in (-1, 1):
                p.tube('ws_blood', [tuple(tongue + (0.022, 0.0, 0.0)), tuple(tongue + (0.034, 0.0, fork * 0.006))], 0.001, count=3)


def spider(f: Frame, x: float, y: float, z: float, yaw: float = 0.0, scale: float = 1.0) -> None:
    """A spider with a body the size of a thumb and eight jointed legs spread 0.22 m, a row of red eyes and a pair of fangs."""
    p = _Pose(f, x, y, z, yaw, scale)
    p.body('ws_chitin', (-0.034, 0.05, 0.0), (0.04, 0.032, 0.03), count=10, rows=7, tilt=0.15)
    p.body('ws_chitin', (0.016, 0.045, 0.0), (0.022, 0.016, 0.018), count=9, rows=6)
    for side in (-1, 1):
        for k, a in enumerate((0.55, 1.2, 1.9, 2.55)):
            reach = 0.11
            direction = (math.cos(a), side * math.sin(a))
            root = (0.016, 0.048, side * 0.012)
            knee = (root[0] + direction[0] * reach * 0.5, 0.11 + 0.012 * (k % 2), root[2] + direction[1] * reach * 0.5)
            foot = (root[0] + direction[0] * reach * 1.15, 0.003, root[2] + direction[1] * reach * 1.15)
            p.tube('ws_chitin', [root, knee, foot], [0.0042, 0.0034, 0.0016], count=4)
    for k, (ey, ez) in enumerate(((0.056, 0.007), (0.056, -0.007), (0.05, 0.014), (0.05, -0.014))):
        if p.hi or k < 2:
            p.eye('ws_eye_red', (0.036, ey, ez), 0.0034)
    if p.hi:
        for side in (-1, 1):
            p.tube('bone', [(0.034, 0.04, side * 0.006), (0.044, 0.026, side * 0.006)], [0.003, 0.001], count=3)


def imp(f: Frame, x: float, y: float, z: float, yaw: float = 0.0, scale: float = 1.0) -> None:
    """A pot-bellied imp 0.3 m tall, crouched with its arms up on the bars, batwinged, horned and eared, a thin tail ending in a spade, amber eyes."""
    p = _Pose(f, x, y, z, yaw, scale)
    p.body('ws_imp', (0.0, 0.1, 0.0), (0.05, 0.07, 0.045), count=12, rows=8, tilt=-0.15)
    p.body('ws_imp', (0.035, 0.19, 0.0), (0.034, 0.036, 0.032), count=10, rows=7)
    for side in (-1, 1):
        p.eye('ws_eye_amber', (0.066, 0.2, side * 0.015), 0.0065)
        p.tube('ws_imp', [(0.036, 0.22, side * 0.022), (0.03, 0.26, side * 0.04), (0.036, 0.29, side * 0.052)], [0.008, 0.006, 0.0015], count=5)
        p.tube('ws_imp', [(0.03, 0.2, side * 0.03), (0.032, 0.215, side * 0.062), (0.04, 0.24, side * 0.085)], [0.01, 0.008, 0.002], count=4)
        p.tube('ws_imp', [(0.02, 0.15, side * 0.04), (0.06, 0.21, side * 0.075), (0.09, 0.3, side * 0.085)], [0.011, 0.009, 0.006], count=5)
        p.tube('ws_imp', [(0.0, 0.04, side * 0.03), (0.06, 0.04, side * 0.045), (0.07, 0.0, side * 0.045)], [0.014, 0.011, 0.009], count=5)
        if p.hi:
            wing = [(-0.02, 0.16, side * 0.03), (-0.1, 0.27, side * 0.1), (-0.07, 0.32, side * 0.17), (-0.12, 0.2, side * 0.2), (-0.12, 0.14, side * 0.12)]
            f.polygon('ws_imp', [tuple(p.at(*v)) for v in (wing if side > 0 else wing[::-1])])
            for v in wing[1:4]:
                p.tube('plain_dark', [wing[0], v], 0.0022, count=3)
    p.tube('ws_imp', [(-0.03, 0.06, 0.0), (-0.12, 0.04, 0.02), (-0.17, 0.1, -0.02), (-0.19, 0.16, 0.0)], [0.009, 0.006, 0.004, 0.003], count=5)
    if p.hi:
        spade = [(-0.19, 0.16, 0.0), (-0.215, 0.185, 0.0), (-0.2, 0.2, 0.0), (-0.18, 0.18, 0.0)]
        f.polygon('ws_imp', [tuple(p.at(*v)) for v in spade])
        f.polygon('ws_imp', [tuple(p.at(*v)) for v in spade[::-1]])


def eyeball(f: Frame, x: float, y: float, z: float, yaw: float = 0.0, scale: float = 1.0) -> None:
    """A big eyeball 0.1 m across looking forward, on six thin jointed legs and trailing a stalk of optic nerve."""
    p = _Pose(f, x, y, z, yaw, scale)
    r = 0.05 * scale
    front = spin_y(yaw)
    turn = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) @ front
    n, rows = (14, 10) if p.hi else (8, 6)
    ellipsoid(f, 'ws_eyeball', p.at(0.0, 0.075, 0.0), (r, r, r), axes=turn, count=n, rows=rows, uv='unit')
    for k in range(6):
        side = -1 if k % 2 else 1
        a = (k // 2 - 1) * 0.55
        top = (0.02 * math.cos(a), 0.06, side * 0.04)
        knee = (0.02 * math.cos(a) + 0.05 * math.cos(a) * 0.8, 0.095, side * 0.09)
        foot = (0.108 * math.cos(a), 0.0, side * 0.12)
        p.tube('plain_dark', [top, knee, foot], [0.003, 0.0026, 0.0014], count=4)
    p.tube('ws_tail', [(-0.04, 0.07, 0.0), (-0.08, 0.04, 0.02), (-0.11, 0.015, -0.01), (-0.13, 0.006, 0.02)], [0.007, 0.0055, 0.004, 0.003], count=5)


def bat(f: Frame, x: float, y: float, z: float, yaw: float = 0.0, scale: float = 1.0) -> None:
    """A bat hanging by its feet from ``y`` with its wings wrapped about it, 0.14 m long, ears up and a red eye."""
    p = _Pose(f, x, y, z, yaw, scale)
    p.body('ws_fur', (0.0, -0.075, 0.0), (0.026, 0.05, 0.026), count=10, rows=7)
    p.body('ws_fur', (0.002, -0.14, 0.0), (0.021, 0.02, 0.02), count=8, rows=5)
    for side in (-1, 1):
        p.body('ws_imp', (0.0, -0.075, side * 0.024), (0.02, 0.055, 0.007), count=8, rows=6, tilt=0.0)
        p.tube('ws_imp', [(0.0, -0.15, side * 0.012), (0.004, -0.175, side * 0.025), (0.01, -0.19, side * 0.03)], [0.007, 0.005, 0.001], count=4)
        p.eye('ws_eye_red', (0.016, -0.14, side * 0.011), 0.0028)
        p.tube('ws_imp', [(0.0, -0.026, side * 0.008), (0.0, 0.0, side * 0.012)], 0.003, count=4)


def jellyfish(f: Frame, x: float, y: float, z: float, scale: float = 1.0) -> None:
    """A glowing jellyfish: a ribbed bell 0.1 m across over eight fine tentacles and four frilled arms, its crown at ``y + 0.07``."""
    p = _Pose(f, x, y, z, 0.0, scale)
    s = scale
    n, rows = (16, 8) if p.hi else (8, 4)
    ellipsoid(f, 'ws_jelly', p.at(0.0, 0.0, 0.0), (0.052 * s, 0.06 * s, 0.052 * s), count=n, rows=rows, cut=(0.5, 1.0), uv='unit',
              bumps=lambda d: 1.0 + 0.04 * np.sin(np.arctan2(d[:, 2], d[:, 0]) * 8.0))
    for k in range(8):
        a = 2 * math.pi * k / 8
        r0 = 0.05
        path = [(r0 * math.cos(a), 0.0, r0 * math.sin(a))] + [((r0 - 0.006 * t * 4) * math.cos(a) + 0.01 * math.sin(t * 9.0 + k), -0.04 * t, (r0 - 0.006 * t * 4) * math.sin(a) + 0.01 * math.cos(t * 8.0 + k))
                                                                for t in (1.0, 2.0, 3.0)]
        p.tube('ws_gem_teal', path, [0.003, 0.0026, 0.002, 0.001], count=4)
    for k in range(4):
        a = 2 * math.pi * k / 4 + 0.4
        path = [(0.0, 0.0, 0.0), (0.012 * math.cos(a), -0.05, 0.012 * math.sin(a)), (0.02 * math.cos(a + 1.0), -0.1, 0.02 * math.sin(a + 1.0))]
        p.tube('ws_gem_violet', path, [0.011, 0.008, 0.003], count=5)


def tentacles(f: Frame, x: float, y: float, z: float, yaw: float = 0.0, scale: float = 1.0) -> None:
    """A mound of wet stone with six dark tentacles curling from it and a pale eye looking out between them, 0.22 m tall."""
    p = _Pose(f, x, y, z, yaw, scale)
    p.body('stone_dark', (0.0, 0.03, 0.0), (0.08, 0.04, 0.07), count=10, rows=6,
           bumps=lambda d: 1.0 + 0.12 * np.sin(d[:, 0] * 9.0 + 2.0) * np.cos(d[:, 2] * 7.0))
    for k in range(6):
        a = 2 * math.pi * k / 6 + 0.3
        lean = 0.04 + 0.025 * (k % 3)
        path: list[tuple[float, float, float]] = []
        for t in np.linspace(0.0, 1.0, 9):
            wave = 0.02 * math.sin(t * 7.0 + k * 1.7)
            curl = 0.05 * max(0.0, t - 0.6) ** 1.5 * 6.0
            path.append((float(0.04 * math.cos(a) + (lean * t * 2.0 + wave) * math.cos(a) - curl * math.sin(a) * 0.3), float(0.05 + 0.2 * t - 0.03 * max(0.0, t - 0.7) * 6.0),
                         float(0.04 * math.sin(a) + (lean * t * 2.0 + wave) * math.sin(a) + curl * math.cos(a) * 0.3)))
        p.tube('ws_toad', path, [0.013 * (1 - 0.88 * t) for t in np.linspace(0.0, 1.0, 9)], count=7)
    turn = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) @ p.axes
    ellipsoid(f, 'ws_eyeball', p.at(0.04, 0.085, 0.0), (0.03 * scale,) * 3, axes=turn, count=12 if p.hi else 6, rows=8 if p.hi else 4, uv='unit')
