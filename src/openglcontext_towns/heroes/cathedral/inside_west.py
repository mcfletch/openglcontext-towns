"""The inside of the west end: the west wall with the great doorway and the rose window, the aisles' west walls, the strip of pier beside the doorway and the stub of vault between the wall and the first rib."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral import mouldings
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.cathedral.walls import shifted_outline, skin, skin_region, wall_frame
from openglcontext_towns.parts import WallFrame

__all__ = ['build_west_in', 'build_end_strip', 'west_face', 'BEHIND_PIER']

MARBLE, CARVED, WEB = 'marble_white', 'marble_carved', 'vault_plaster'
#: How far behind the face of a pier the arcade wall's own face stands where the two overlap.
BEHIND_PIER = 0.02


def west_face(plan: CathedralPlan) -> WallFrame:
    """The inner face of the west wall, normal -z, ``s`` running from the south side (x = +aisle_x) to the north (x = -aisle_x)."""
    return wall_frame((plan.aisle_x, 0.0, -plan.west_wall), (-1.0, 0.0, 0.0))


def build_west_in(f: Frame, plan: CathedralPlan) -> None:
    """The west wall from inside: across the nave under the wall rib's arch with the doorway and the rose cut out, and across both aisles with the tower's windows."""
    wall = west_face(plan)
    shift = plan.aisle_x
    door = [(shift + s, t) for s, t in plan.door_opening().outline()]
    rose = shifted_outline(plan.rose.outline(), shift)
    arch = plan.vault.transverse
    nave = [(shift - plan.nave_half, 0.0), (shift + plan.nave_half, 0.0), *[(shift + s, t) for s, t in reversed(arch.points(16))]]
    skin_region(f, plan.look.wall, wall, nave, [door, rose], cell=3.0)
    window = plan.tower_window
    side = plan.aisle_x - plan.nave_half
    south = shifted_outline(window.outline(14), side - 2.0 * window.centre)
    north = shifted_outline(window.outline(14), 2.0 * shift - side)
    ceiling = plan.stair_ceiling
    skin(f, plan.look.wall, wall, (0.0, side), (0.0, ceiling), [south], cell=3.0)
    skin(f, plan.look.wall, wall, (2.0 * shift - side, 2.0 * shift), (0.0, ceiling), [north], cell=3.0)
    if f.detail < 2:
        mouldings.along_wall(f, CARVED, wall, 0.0, 2.0 * shift, 8.9, mouldings.STRING, caps=False)
        mouldings.around(f, CARVED, wall, door, mouldings.HOOD)
        mouldings.around(f, CARVED, wall, rose, mouldings.ARCHIVOLT, closed=True)
        for hole in (south, north):
            mouldings.around(f, CARVED, wall, hole, mouldings.HOOD)
    # the stub of the vault between the wall and the first rib
    stub = plan.pier_z(0) + plan.pier_depth / 2.0
    z0, z1 = -plan.west_wall, plan.pier_z(0)
    del stub
    xs = np.linspace(-plan.nave_half, plan.nave_half, 12 if f.detail == 0 else 6)
    for a, b in zip(xs, xs[1:], strict=False):
        ya, yb = arch.height(float(a)), arch.height(float(b))
        f.quad(WEB, (float(a), ya, z0), (float(a), ya, z1), (float(b), yb, z1), (float(b), yb, z0), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0))


def build_end_strip(f: Frame, plan: CathedralPlan) -> None:
    """The 0.6 m between the west wall and the first bay, on the +x side: the nave face of the first pier from the floor to the springing of
    the vault, the arcade wall's face toward the aisle, and the aisle's outer wall and ceiling."""
    width = plan.pier_depth / 2.0
    z = -plan.west_wall - width
    wall = wall_frame((plan.nave_half, 0.0, z), (0.0, 0.0, 1.0))
    skin(f, plan.look.wall, wall, (0.0, width), (0.0, plan.vault_spring), [], cell=6.0)
    ceiling = plan.stair_ceiling
    toward = wall_frame((plan.arcade_x - BEHIND_PIER, 0.0, z + width), (0.0, 0.0, -1.0))
    skin(f, plan.look.wall, toward, (0.0, width), (0.0, ceiling), [], cell=6.0)
    outer = wall_frame((plan.aisle_x, 0.0, z), (0.0, 0.0, 1.0))
    skin(f, plan.look.wall, outer, (0.0, width), (0.0, ceiling), [], cell=6.0)
    x0, x1 = plan.arcade_x, plan.aisle_x
    f.quad(WEB, (x0, ceiling, z + width), (x0, ceiling, z), (x1, ceiling, z), (x1, ceiling, z + width), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, 1.0))
