"""A top-down picture of a town's plan: ways, blocks, plots and buildings, for checking a layout by eye."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from openglcontext_towns.town import Town

__all__ = ['draw_plan']

_WAY = {'main': (150, 120, 90), 'street': (176, 150, 118), 'lane': (196, 176, 146), 'wall': (90, 90, 96)}
_WIDTH = {'main': 8.0, 'street': 5.4, 'lane': 2.8, 'wall': 4.0}


def draw_plan(town: Town, path: str | Path, *, scale: float = 3.0, margin: float = 20.0, labels: bool = False) -> Path:
    """Write a PNG of the plan: roads, plots shaded by wealth, buildings, features, gates."""
    r = town.plan.world.radius * 1.12 + margin
    cx, cz = town.plan.world.centre
    size = int(2 * r * scale)
    image = Image.new('RGB', (size, size), (94, 112, 70))
    draw = ImageDraw.Draw(image)

    def px(p: np.ndarray) -> tuple[float, float]:
        return ((p[0] - cx + r) * scale, (p[1] - cz + r) * scale)

    for block in town.blocks:
        draw.polygon([px(p) for p in block.polygon], fill=(120, 130, 90))
    for plot in town.plots:
        wealth = plot.wealth
        shade = (int(150 + 90 * wealth), int(120 + 60 * wealth), int(90 + 20 * wealth))
        draw.polygon([px(p) for p in plot.polygon], outline=(70, 60, 45), fill=shade)
    for _id, kind, pts in sorted(town.streets.lines, key=lambda t: {'lane': 0, 'street': 1, 'main': 2}.get(t[1], 1)):
        draw.line([px(p) for p in pts], fill=_WAY.get(kind, _WAY['street']), width=max(1, int(_WIDTH.get(kind, 5.4) * scale)))
    for block in town.blocks:
        for a, b in block.lanes:
            draw.line([px(a), px(b)], fill=_WAY['lane'], width=max(1, int(2.8 * scale)))
    for building in town.buildings:
        h = building.house
        o = np.array(building.origin)
        c, s = np.cos(building.yaw), np.sin(building.yaw)
        x_axis = np.array([c, -s])
        z_axis = np.array([s, c])
        corners = [o, o + x_axis * h.width, o + x_axis * h.width - z_axis * h.depth, o - z_axis * h.depth]
        roof = {'thatch': (190, 160, 90), 'roof_slate': (96, 100, 110)}.get(h.roof.split('_ridge')[0][:6] if h.roof.startswith('thatch') else h.roof, (150, 70, 45))
        draw.polygon([px(p) for p in corners], fill=roof, outline=(40, 30, 25))
    for f in town.plan.features:
        c = np.array(f.position)
        half = np.array(f.size) / 2
        col = {'market': (210, 190, 120), 'church': (230, 230, 225), 'cathedral': (240, 240, 235)}.get(f.kind, (200, 200, 200))
        ca, sa = np.cos(f.angle), np.sin(f.angle)
        rot = np.array([[ca, sa], [-sa, ca]])
        corners = np.array([[-half[0], -half[1]], [half[0], -half[1]], [half[0], half[1]], [-half[0], half[1]]]) @ rot + c
        draw.polygon([px(p) for p in corners], fill=col, outline=(30, 30, 30))
        if labels:
            draw.text(px(c), f.name or f.kind, fill=(0, 0, 0))
    for g in town.streets.gates:
        x, y = px(g)
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(40, 40, 40))
    ring = [px(p) for p in town.streets.boundary]
    draw.line(ring + ring[:1], fill=(60, 60, 66), width=max(2, int(3 * scale)))
    path = Path(path)
    image.save(path)
    return path
