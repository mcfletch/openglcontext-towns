"""The close: where the church, the nunnery and the yards stand in relation to each other.

The frame is the church's (see :mod:`openglcontext_towns.heroes.cathedral.plan`): the origin on the centre line of the west front at ground level,
+z toward the plaza, +x toward the south, where the nunnery stands. The close is a walled precinct to the south of the church. Its north side is
the church's own aisle wall.

From the plaza a gate in the close wall leads onto a paved path along the north end of the nunnery range to its door. A covered walk runs
down the front of the range, and a second leaves the church's south door across the garth and meets it. The garth north of that walk is the
cloister garth with its fountain; the ground south of it is the kitchen garden. Behind the range the poultry yard holds the hen house.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from openglcontext_towns.heroes.cathedral.plan import CathedralPlan

__all__ = ['Rect', 'SitePlan']


@dataclass(frozen=True)
class Rect:
    """A rectangle on the ground: ``x0 < x1`` and ``z1 < z0`` (the plan runs toward -z), in the site's frame."""

    x0: float
    x1: float
    z0: float
    z1: float

    @property
    def width(self) -> float:
        """The extent along x."""
        return self.x1 - self.x0

    @property
    def depth(self) -> float:
        """The extent along z."""
        return self.z0 - self.z1

    @property
    def centre(self) -> tuple[float, float]:
        """The ``(x, z)`` of the middle."""
        return ((self.x0 + self.x1) / 2.0, (self.z0 + self.z1) / 2.0)

    def contains(self, x: float, z: float, margin: float = 0.0) -> bool:
        """Whether ``(x, z)`` is inside the rectangle, ``margin`` metres from every edge."""
        return self.x0 + margin <= x <= self.x1 - margin and self.z1 + margin <= z <= self.z0 - margin

    def overlaps(self, other: Rect, gap: float = 0.0) -> bool:
        """Whether the two rectangles come within ``gap`` metres of each other."""
        return self.x0 - gap < other.x1 and other.x0 - gap < self.x1 and self.z1 - gap < other.z0 and other.z1 - gap < self.z0

    def within(self, other: Rect) -> bool:
        """Whether this rectangle lies inside ``other``."""
        return other.x0 <= self.x0 and self.x1 <= other.x1 and other.z1 <= self.z1 and self.z0 <= other.z0


@dataclass(frozen=True)
class SitePlan:
    """The close and everything in it, as rectangles on the ground."""

    church: CathedralPlan = field(default_factory=CathedralPlan)
    #: The close's wall: its inside face. The church closes the close on the north; the wall runs along the plaza, the east and the south.
    close: Rect = Rect(9.8, 52.0, -4.0, -62.0)
    #: How high the close wall stands and how thick it is.
    close_wall: float = 2.8
    close_thick: float = 0.5
    #: The nunnery range, outer faces of its walls; two storeys, its long axis along z.
    range: Rect = Rect(27.5, 36.5, -8.0, -50.0)
    #: The covered walk along the front (west) of the range, which the range's roof does not cover; and the walk that crosses the garth from the church.
    walk: Rect = Rect(24.8, 27.5, -8.0, -50.0)
    cross_walk_width: float = 2.4
    #: The gate in the close wall onto the plaza: its middle along x and its width.
    gate_x: float = 18.0
    gate_width: float = 2.6
    #: The path from the gate to the range's north door: the door's x on the north face of the range.
    door_x: float = 32.0

    # ------------------------------------------------------------------ derived

    @property
    def church_door(self) -> tuple[float, float]:
        """The ``(x, z)`` of the outside face of the church's door to the cloister walk: in the middle of its bay of the south aisle wall."""
        return (self.church.outer_x, self.church.door_bay_z())

    @property
    def cross_walk(self) -> Rect:
        """The covered walk from the church door across the garth to the walk along the range."""
        z = self.church.door_bay_z()
        return Rect(self.church.outer_x, self.walk.x0, z + self.cross_walk_width / 2.0, z - self.cross_walk_width / 2.0)

    @property
    def garth(self) -> Rect:
        """The cloister garth: between the church and the walk along the range, north of the cross walk."""
        return Rect(self.church.buttress_x + 0.5, self.walk.x0, self.walk.z0, self.cross_walk.z0)

    @property
    def kitchen_garden(self) -> Rect:
        """The ground between the church and the range, south of the cross walk."""
        return Rect(self.church.buttress_x + 0.5, self.walk.x0, self.cross_walk.z1, self.range.z1)

    @property
    def poultry_yard(self) -> Rect:
        """The ground behind the range: the hen house, its run, the compost, the woodpile and the washing line."""
        return Rect(self.range.x1 + 1.0, self.close.x1 - 0.5, self.range.z0, self.range.z1 - 2.0)

    @property
    def forecourt(self) -> Rect:
        """The paved strip between the close wall and the north end of the range, where the gate's path runs."""
        return Rect(self.close.x0 + 1.0, self.close.x1 - 0.5, self.close.z0 - self.close_thick, self.range.z0)

    @property
    def gate(self) -> tuple[float, float]:
        """The ``(x, z)`` of the middle of the gate in the close wall."""
        return (self.gate_x, self.close.z0)

    @property
    def tree(self) -> tuple[float, float]:
        """Where the fruit tree stands: in the garth, off the paths."""
        garth = self.garth
        return (garth.x0 + 0.38 * garth.width, garth.z1 + 0.28 * garth.depth)

    @property
    def fountain(self) -> tuple[float, float]:
        """The cloister garth's fountain, in the middle of the garth."""
        garth = self.garth
        return (garth.x0 + 0.72 * garth.width, (garth.z0 + garth.z1) / 2.0 + 0.22 * garth.depth)
