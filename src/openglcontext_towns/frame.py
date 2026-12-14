"""A local coordinate frame over a MeshBuilder, and the per-building displacement that ages it."""
from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterator, Sequence
from contextlib import contextmanager

import numpy as np

from openglcontext_towns.components import Component
from openglcontext_towns.materials import Material
from openglcontext_towns.meshbuilder import MeshBuilder, Vec, rotation_y
from openglcontext_towns.rng import Stream

__all__ = ['Frame', 'Weathering']


def stream_phase(weathering: Weathering, index: int) -> float:
    return weathering.waves[index % 3][1] * (1.0 + 0.37 * index)


class Weathering:
    """Lean, sag and wobble applied to every vertex of one building, and the dirt that darkens it.

    All values come from the building's stream, so the same building ages the same way
    each time. ``age`` is 0 for new work and about 1 for a building that has stood
    for generations.
    """

    def __init__(self, stream: Stream, *, age: float, height: float, size: tuple[float, float], irregularity: float = 1.0,
                 squalor: float = 0.0, soot: float = 0.0) -> None:
        self.age = age
        self.height = height
        #: Scales the lean and the wobble: 1 is square work, 2 is the crooked, settled look of an old town.
        self.irregularity = irregularity
        self.lean = (stream.normal(0.0, (0.006 + 0.012 * age) * irregularity), stream.normal(0.0, (0.004 + 0.008 * age) * irregularity))
        self.amplitude = (0.012 + 0.03 * age) * irregularity
        self.waves = [(stream.uniform(0.6, 2.2), stream.uniform(0, 6.28), stream.uniform(0.6, 2.2),
                       stream.uniform(0, 6.28)) for _ in range(3)]
        self.sag = 0.0
        self.sag_range: tuple[float, float, float, float, int] = (0.0, 1.0, 0.0, 1.0, 0)
        self.size = size
        #: ``squalor`` adds to the dirt and ``soot`` (0 to 1) darkens every colour toward a third of itself.
        self.dirt = min(1.0, 0.45 + 0.5 * age + 0.35 * squalor)
        self.soot = soot
        #: Called before a change to what :meth:`displace` or the dirt colours return, so that work waiting on the old values is done first
        #: (set by :meth:`Frame.active`).
        self.flush: Callable[[], None] | None = None

    def set_roof(self, sag: float, eave: float, ridge: float, along: tuple[float, float], axis: int) -> None:
        """Make the ridge dip by ``sag`` metres between ``along`` on local axis ``axis`` (0 x, 2 z)."""
        if self.flush is not None:
            self.flush()
        self.sag = sag
        self.sag_range = (eave, ridge, along[0], along[1], axis)

    def displace(self, local: np.ndarray) -> np.ndarray:
        """The offset of each local point (n, 3)."""
        x, y, z = local[:, 0], local[:, 1], local[:, 2]
        d = np.zeros_like(local)
        d[:, 0] = self.lean[0] * y
        d[:, 2] = self.lean[1] * y
        for k, (fa, pa, fb, pb) in enumerate(self.waves):
            d[:, k % 3] += self.amplitude * 0.5 * np.sin(fa * (x + z * 0.7) + pa) * np.sin(fb * y + pb) \
                * (1.0 if k < 2 else 0.5)
        d[:, 1] += self.amplitude * 0.35 * np.sin(1.3 * x + 0.9 * z + self.waves[0][1])
        if self.sag:
            eave, ridge, a0, a1, axis = self.sag_range
            along = local[:, axis]
            t = np.clip((along - a0) / max(a1 - a0, 1e-6), 0, 1)
            lift = np.clip((y - eave) / max(ridge - eave, 1e-6), 0, 1)
            d[:, 1] -= self.sag * np.sin(math.pi * t) * lift
        return d


class Frame:
    """A building's local space placed in the world: points, directions and boxes go through its transform."""

    def __init__(self, mesh: MeshBuilder, origin: Vec, yaw: float = 0.0,
                 weathering: Weathering | None = None, detail: int = 0) -> None:
        self.mesh = mesh
        self.origin = np.asarray(origin, dtype='f8')
        self.rotation = rotation_y(yaw)
        self.yaw = yaw
        self.weathering = weathering
        #: 0 builds everything, 1 leaves out what cannot be seen from fifty metres (greenery, stains,
        #: patches, litter, sash and shutter detail), 2 is massing: walls and a roof.
        self.detail = detail
        #: When a list, the building builder appends each wall's openings to it: ``(wall, storey, openings)``.
        self.openings: list | None = None
        #: Whether the building's inside is built too: the windows, doors and shop front of its walls are then see-through, with
        #: no dark backing behind them, and the front door leaves a way a walker fits through. The materials must include
        #: ``glass_clear`` (:func:`openglcontext_towns.heroes.library.hero_library`).
        self.hollow = False
        #: When a dict, :meth:`split` collects each part drawn apart from the frame's mesh: its mesh and its pivot in this frame.
        self.parts: dict[str, tuple[MeshBuilder, tuple[float, ...]]] | None = None

    @contextmanager
    def active(self) -> Iterator[Frame]:
        """Install this frame's displacement and dirt on the builder while building."""
        saved = (self.mesh.warp, self.mesh.color, self.mesh.defer_colors)
        weathering = self.weathering
        saved_flush = None if weathering is None else weathering.flush
        if weathering is not None:
            weathering.flush = self.mesh.flush_boxes
            inverse = self.rotation.T

            def warp(points: np.ndarray) -> np.ndarray:
                local = (points - self.origin) @ inverse.T
                return points + weathering.displace(local) @ self.rotation.T

            self.mesh.warp = warp
            dirt = weathering.dirt
            origin_y = self.origin[1]

            phases = [(stream_phase(weathering, k)) for k in range(6)]

            def color(points: np.ndarray, material: Material) -> np.ndarray:
                height = points[:, 1] - origin_y
                x, y, z = points[:, 0], height, points[:, 2]
                splash = np.exp(-np.maximum(height, 0.0) / 0.85)
                damp = np.exp(-np.maximum(height, 0.0) / 0.35)
                blotch = (np.sin(0.9 * x + phases[0]) * np.sin(0.7 * z + phases[1])
                          + 0.6 * np.sin(2.3 * x + 1.7 * y + phases[2]) * np.sin(1.9 * z + phases[3])
                          + 0.35 * np.sin(5.1 * x + 3.7 * z + phases[4]))
                blotch = 0.5 + 0.3 * blotch
                streak = np.sin(5.0 * (x + z) + phases[4]) * np.sin(2.9 * (x - z) + phases[5])
                name = material.name
                roof = name.startswith(('roof_tile', 'roof_slate', 'thatch'))
                plaster = name.startswith('plaster')
                wood = name.startswith(('oak', 'door', 'shutter', 'roof_edge'))
                # mud thrown up from the street: a brown wash that fades over the first metre or so
                mud = np.clip(dirt * 1.25 * splash, 0.0, 0.85)
                mud_tint = np.array([0.50, 0.38, 0.27])
                base = 1.0 - 0.30 * dirt * (blotch - 0.2)
                red = green = blue = base * (0.88 + 0.22 * blotch)
                red, green, blue = (red * (1 - mud + mud * mud_tint[0]), green * (1 - mud + mud * mud_tint[1]),
                                    blue * (1 - mud + mud * mud_tint[2]))
                if roof:
                    moss = np.clip((blotch - 0.42) * 3.5, 0, 1) * (0.45 + 0.8 * dirt)
                    patch = 0.78 + 0.34 * np.clip(np.sin(3.1 * x + phases[0]) * np.sin(2.7 * z + phases[3]) + 0.5, 0, 1)
                    lichen = np.clip(np.sin(7.0 * x + phases[2]) * np.sin(6.1 * z + phases[1]) - 0.55, 0, 1) * dirt
                    red = red * patch * (1 - 0.5 * moss) * (1 + 0.25 * lichen)
                    green = green * patch * (1 + 0.1 * moss) * (1 + 0.28 * lichen)
                    blue = blue * patch * (1 - 0.5 * moss) * (1 - 0.1 * lichen)
                elif plaster:
                    drip = 1.0 - 0.16 * np.clip(streak, 0, 1) * np.clip(y / 5.0, 0, 1) * (0.6 + dirt)
                    green_damp = np.clip(damp * dirt * 1.2, 0, 0.7)
                    red = red * drip * (1 - 0.35 * green_damp)
                    green = green * drip * (1 - 0.08 * green_damp)
                    blue = blue * drip * (1 - 0.45 * green_damp) * (0.97 + 0.05 * blotch)
                elif wood:
                    grey = 0.82 + 0.18 * blotch
                    red, green, blue = red * grey, green * grey, blue * grey * 0.97
                elif name.startswith(('stone', 'fieldstone')):
                    moss = np.clip(damp * dirt * 1.5, 0, 0.8)
                    red, green, blue = red * (1 - 0.35 * moss), green * (1 - 0.05 * moss), blue * (1 - 0.45 * moss)
                if weathering.soot > 0.0 and not name.startswith(('lamp', 'glass', 'light')):
                    black = 1.0 - 0.67 * weathering.soot
                    red, green, blue = red * black, green * black, blue * black
                return np.stack([np.clip(red, 0, 1), np.clip(green, 0, 1), np.clip(blue, 0, 1)], axis=1)

            self.mesh.color = color
            self.mesh.defer_colors = True
        try:
            yield self
        finally:
            self.mesh.flush_colors()
            self.mesh.warp, self.mesh.color, self.mesh.defer_colors = saved
            if weathering is not None:
                weathering.flush = saved_flush

    def point(self, local: Vec) -> np.ndarray:
        return self.origin + self.rotation @ np.asarray(local, dtype='f8')

    def cached(self, key: Hashable, build: Callable[[Frame], None]) -> Component | None:
        """The component ``key`` names, built by ``build`` on its first request; None where the mesh keeps no component cache."""
        cache = self.mesh.components
        return None if cache is None else cache.get(key, build, detail=self.detail)

    def place(self, component: Component, position: Vec = (0.0, 0.0, 0.0), yaw: float = 0.0, scale: float = 1.0) -> None:
        """Add ``component`` with its origin at the local ``position``, turned ``yaw`` radians and enlarged by ``scale``."""
        turn = rotation_y(self.yaw + yaw)
        matrix = np.eye(4)
        matrix[:3, :3] = turn * scale
        matrix[:3, 3] = self.point(position)
        self.mesh.place(component, matrix)

    def part(self, key: Hashable, build: Callable[[Frame], None], position: Vec = (0.0, 0.0, 0.0), yaw: float = 0.0) -> None:
        """A part drawn by ``build`` in a frame at its own origin, facing +z, placed at the local ``position`` turned ``yaw``.

        Where the mesh keeps a component cache the part is built once for ``key`` and every call places that build; otherwise it is
        built in place each time.
        """
        component = self.cached(key, build)
        if component is not None:
            self.place(component, position, yaw)
        else:
            build(Frame(self.mesh, self.point(position), self.yaw + yaw, None, detail=self.detail))

    def split(self, name: str, pivot: Vec) -> Frame:
        """A frame for the part ``name``: drawn with this frame's coordinates, collected as a mesh of its own whose origin is at ``pivot``.

        A part is a piece of a model that moves on its own (a pendulum, a ring, a sign's board), so a node of its own places it at its pivot
        and an animation turns it there. Where the frame collects no parts, the part is drawn into the frame's mesh in place.
        """
        if self.parts is None:
            return self
        if name not in self.parts:
            mesh = MeshBuilder(self.mesh.materials, cell=self.mesh.cell)
            self.parts[name] = (mesh, tuple(float(v) for v in pivot))
        mesh, stored = self.parts[name]
        if stored != tuple(float(v) for v in pivot):
            raise ValueError('part %r has its pivot at %r and %r' % (name, stored, tuple(pivot)))
        return Frame(mesh, self.point(-np.asarray(pivot, dtype='f8')), self.yaw, None, detail=self.detail)

    def direction(self, local: Vec) -> np.ndarray:
        return self.rotation @ np.asarray(local, dtype='f8')

    def quad(self, material: str, p0: Vec, p1: Vec, p2: Vec,
             p3: Vec, **keywords: object) -> None:
        self.mesh.quad(material, self.point(p0), self.point(p1), self.point(p2), self.point(p3),
                       **keywords)  # type: ignore[arg-type]

    def polygon(self, material: str, points: Sequence[Vec], **keywords: object) -> None:
        self.mesh.polygon(material, [self.point(p) for p in points], **keywords)  # type: ignore[arg-type]

    def box(self, material: str, origin: Vec, axes: np.ndarray, size: Sequence[float],
            **keywords: object) -> None:
        self.mesh.box(material, self.point(origin), np.asarray(axes) @ self.rotation.T, size,
                      **keywords)  # type: ignore[arg-type]
