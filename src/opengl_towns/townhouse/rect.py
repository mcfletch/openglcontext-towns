"""An axis-aligned rectangle of floor, in a building's ``x`` and ``z``."""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ['Rect']


@dataclass(frozen=True)
class Rect:
    """The floor from ``(x0, z0)`` to ``(x1, z1)``, metres; ``x0 < x1`` and ``z0 < z1``."""

    x0: float
    z0: float
    x1: float
    z1: float

    @property
    def width(self) -> float:
        """The extent along x."""
        return self.x1 - self.x0

    @property
    def depth(self) -> float:
        """The extent along z."""
        return self.z1 - self.z0

    @property
    def area(self) -> float:
        return max(self.width, 0.0) * max(self.depth, 0.0)

    @property
    def centre(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2.0, (self.z0 + self.z1) / 2.0

    def overlaps(self, other: Rect, margin: float = 0.0) -> bool:
        """Whether the two share floor, or come within ``margin`` of it."""
        return (self.x0 < other.x1 + margin - 1e-9 and other.x0 < self.x1 + margin - 1e-9
                and self.z0 < other.z1 + margin - 1e-9 and other.z0 < self.z1 + margin - 1e-9)

    def holds(self, other: Rect, slack: float = 1e-6) -> bool:
        """Whether ``other`` lies wholly on this floor."""
        return (other.x0 >= self.x0 - slack and other.x1 <= self.x1 + slack
                and other.z0 >= self.z0 - slack and other.z1 <= self.z1 + slack)

    def contains(self, x: float, z: float) -> bool:
        return self.x0 <= x <= self.x1 and self.z0 <= z <= self.z1

    def grown(self, by: float) -> Rect:
        """This rectangle with every edge moved out by ``by`` (in, where negative)."""
        return Rect(self.x0 - by, self.z0 - by, self.x1 + by, self.z1 + by)

    def clipped(self, other: Rect) -> Rect | None:
        """The floor both cover, or None."""
        x0, z0 = max(self.x0, other.x0), max(self.z0, other.z0)
        x1, z1 = min(self.x1, other.x1), min(self.z1, other.z1)
        return Rect(x0, z0, x1, z1) if x1 - x0 > 1e-6 and z1 - z0 > 1e-6 else None

    def without(self, hole: Rect) -> list[Rect]:
        """This floor with ``hole`` cut out of it, as rectangles that do not overlap."""
        cut = self.clipped(hole)
        if cut is None:
            return [self]
        pieces = (Rect(self.x0, self.z0, cut.x0, self.z1), Rect(cut.x1, self.z0, self.x1, self.z1),
                  Rect(cut.x0, self.z0, cut.x1, cut.z0), Rect(cut.x0, cut.z1, cut.x1, self.z1))
        return [p for p in pieces if p.width > 1e-6 and p.depth > 1e-6]
