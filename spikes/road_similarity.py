"""How alike are the street networks the generator makes and those of real medieval town cores?

Real networks are OpenStreetMap extracts of old town centres, fetched by the caller and read from a directory of Overpass ``out geom``
JSON files (``--osm DIR``); nothing from them is kept in the repository. Generated ones are towns of each style. Both are measured
the same way: how straight each way between junctions is, the angles at junctions, how many ways end in nothing, how long a way
runs between junctions, and the size and thinness of the blocks between them.

    python spikes/road_similarity.py --osm /path/to/osm-json-dir
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from openglcontext_towns.geometry import area, oriented_box
from openglcontext_towns.graph import build_graph
from openglcontext_towns.roadnet import _chains


def load_osm(path: Path) -> list[tuple[np.ndarray, str]]:
    """The ways of an Overpass ``out geom`` file as polylines in metres, with the kind of highway."""
    data = json.loads(path.read_text())
    ways = [e for e in data.get('elements', []) if e.get('type') == 'way' and len(e.get('geometry', [])) >= 2]
    lat0 = float(np.mean([p['lat'] for w in ways for p in w['geometry']]))
    scale = 111320.0
    out = []
    for w in ways:
        pts = np.array([[(p['lon']) * scale * math.cos(math.radians(lat0)), p['lat'] * scale] for p in w['geometry']])
        kind = {'primary': 'main', 'secondary': 'main', 'tertiary': 'street', 'residential': 'street', 'unclassified': 'street'}.get(w['tags'].get('highway', ''), 'lane')
        out.append((pts, kind))
    return out


THIEVES_AT = (-87.0, 69.0)
THIEVES_RADIUS = 80.0


def generated(style: str, seed: int, river: bool = False, thieves: bool = False) -> list[tuple[np.ndarray, str]]:
    from openglcontext_towns.bin.town import sample_plan
    from openglcontext_towns.plan import Zone
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    line = np.array([[-420.0, 110.0], [-200.0, 70.0], [-40.0, 80.0], [120.0, 45.0], [300.0, 75.0], [450.0, 25.0]])
    plan = sample_plan(seed, 230.0, 1300, style, 2)
    if thieves:
        ring = tuple((THIEVES_AT[0] + THIEVES_RADIUS * math.cos(a), THIEVES_AT[1] + THIEVES_RADIUS * math.sin(a))
                     for a in np.linspace(0, 2 * math.pi, 16, endpoint=False))
        plan = plan.with_zone(Zone('thieves-quarter', 'thieves', ring))
    town = Town(plan.with_world(mood='day'),
                RollingTerrain(seed + 100, relief=3.0, river=line if river else None, river_width=12.0))
    ways = [(np.asarray(pts), kind) for _i, kind, pts in town.streets.lines if kind in ('main', 'street', 'lane')]
    seen = set()
    for block in town.blocks:
        for a, b in block.lanes:
            key = (round(float(a[0]), 1), round(float(a[1]), 1), round(float(b[0]), 1), round(float(b[1]), 1))
            if key not in seen:
                seen.add(key)
                ways.append((np.array([a, b]), 'lane'))
    return _lanes_to_centrelines(ways)


def _nearest_on(point: np.ndarray, lines: list[np.ndarray]) -> tuple[float, np.ndarray]:
    best, where = math.inf, point
    for line in lines:
        a, b = line[:-1], line[1:]
        d = b - a
        t = np.clip(((point - a) * d).sum(axis=1) / np.maximum((d * d).sum(axis=1), 1e-9), 0.0, 1.0)
        foot = a + t[:, None] * d
        dist = np.linalg.norm(foot - point, axis=1)
        k = int(np.argmin(dist))
        if dist[k] < best:
            best, where = float(dist[k]), foot[k]
    return best, where


def _lanes_to_centrelines(ways: list[tuple[np.ndarray, str]], reach: float = 8.0) -> list[tuple[np.ndarray, str]]:
    """Lane chords stop at the kerb of the way they meet; real data joins a lane to that way's centreline, so each chord end within
    ``reach`` metres of another way is carried to it."""
    out = []
    for k, (line, kind) in enumerate(ways):
        if kind == 'lane':
            line = np.array(line, dtype='f8')
            others = [p for j, (p, _kind) in enumerate(ways) if j != k]
            for end in (0, -1):
                dist, foot = _nearest_on(line[end], others)
                if 0.4 < dist <= reach:
                    line = np.vstack([foot, line]) if end == 0 else np.vstack([line, foot])
        out.append((line, kind))
    return out


def clip_to_disc(ways: list[tuple[np.ndarray, str]], centre: np.ndarray, radius: float) -> list[tuple[np.ndarray, str]]:
    """The parts of ``ways`` inside the disc, each run of points inside it a way of its own."""
    out = []
    for line, kind in ways:
        inside = np.linalg.norm(line - centre, axis=1) <= radius
        start = None
        for k in range(len(line) + 1):
            if k < len(line) and inside[k]:
                start = k if start is None else start
            elif start is not None:
                if k - start >= 2:
                    out.append((line[start:k], kind))
                start = None
    return out


def windows(ways: list[tuple[np.ndarray, str]], radius: float = 110.0, least: float = 1800.0) -> dict[str, float]:
    """The median of each measure over discs of ``radius`` metres laid over the network's extent, discs holding ``least`` metres of way or more.

    The density is metres of way per hectare of disc.
    """
    pts = np.vstack([p for p, _k in ways])
    found = []
    for x in np.arange(pts[:, 0].min() + radius, pts[:, 0].max() - radius, radius):
        for y in np.arange(pts[:, 1].min() + radius, pts[:, 1].max() - radius, radius):
            clipped = clip_to_disc(ways, np.array([x, y]), radius)
            if sum(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p, _k in clipped) < least:
                continue
            row = measure(clipped)
            row['density m/ha'] = row['km'] * 1000.0 / (math.pi * radius ** 2 / 10000.0)
            found.append(row)
    if not found:
        return {}
    out = {n: float(np.median([r[n] for r in found])) for n in found[0]}
    out['discs'] = float(len(found))
    return out


def measure(ways: list[tuple[np.ndarray, str]]) -> dict[str, float]:
    """The numbers that describe a network."""
    graph = build_graph([(p, k) for p, k in ways])
    pts = np.asarray(graph.points, dtype='f8')
    around: dict[int, list[tuple[int, str]]] = {}
    for (a, b), kind in graph.edges.items():
        around.setdefault(a, []).append((b, kind))
        around.setdefault(b, []).append((a, kind))
    chains = _chains(around)
    length = chord = 0.0
    sinuosity, run, turning, weight = [], [], [], []
    for nodes, _kind in chains:
        line = pts[nodes]
        seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
        total = float(seg.sum())
        if total < 8.0:
            continue
        straight = float(np.linalg.norm(line[-1] - line[0]))
        sinuosity.append(straight / total)
        run.append(total)
        weight.append(total)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        t = np.arange(0.0, total, 6.0)
        resampled = np.stack([np.interp(t, s, line[:, 0]), np.interp(t, s, line[:, 1])], axis=1)
        if len(resampled) >= 3:
            d = np.diff(resampled, axis=0)
            heading = np.arctan2(d[:, 1], d[:, 0])
            change = np.abs((np.diff(heading) + np.pi) % (2 * np.pi) - np.pi)
            turning.append(float(np.degrees(change).sum()) / total * 100.0)
        length += total
        chord += straight
    degrees = {n: len(v) for n, v in around.items()}
    junction = [n for n, d in degrees.items() if d != 2]
    ends = sum(1 for n in junction if degrees[n] == 1)
    angles = []
    for n in junction:
        if degrees[n] < 3:
            continue
        directions = []
        for other, _kind in around[n]:
            nodes = next((c for c, _k in chains if (c[0] == n and c[1] == other) or (c[-1] == n and c[-2] == other)), None)
            if nodes is None:
                continue
            walk = pts[nodes] if nodes[0] == n else pts[nodes[::-1]]
            reach = walk[np.cumsum(np.concatenate([[0.0], np.linalg.norm(np.diff(walk, axis=0), axis=1)])) >= 8.0]
            target = reach[0] if len(reach) else walk[-1]
            directions.append(math.atan2(*(target - pts[n])[::-1]))
        directions.sort()
        for a, b in zip(directions, directions[1:] + [directions[0] + 2 * math.pi]):
            angle = math.degrees(b - a)
            if angle <= 135.0:
                angles.append(angle)
    angles_a = np.array(angles) if angles else np.zeros(1)
    faces = []
    for face in graph.faces():
        poly = np.asarray(face.polygon)
        a = abs(area(poly))
        if 100.0 < a < 30000.0:
            faces.append((a, float(min(oriented_box(poly)[2]))))
    faces_a = np.array(faces) if faces else np.zeros((1, 2))
    hull = float(np.ptp(pts[:, 0]) * np.ptp(pts[:, 1])) if len(pts) else 1.0
    return {
        'ways': len(chains), 'km': length / 1000.0,
        'density m/ha': length / max(hull, 1.0) * 10000.0,
        'median run m': float(np.median(run)) if run else 0.0,
        'straight (len-weighted)': float(np.average(sinuosity, weights=weight)) if sinuosity else 0.0,
        'turn deg/100m': float(np.average(turning)) if turning else 0.0,
        'dead ends %': 100.0 * ends / max(len(junction), 1),
        'junction deg3 %': 100.0 * sum(1 for n in junction if degrees[n] == 3) / max(len(junction), 1),
        'junction deg4+ %': 100.0 * sum(1 for n in junction if degrees[n] >= 4) / max(len(junction), 1),
        'angles 75-105 %': 100.0 * float(np.mean((angles_a >= 75) & (angles_a <= 105))),
        'angles <50 %': 100.0 * float(np.mean(angles_a < 50)),
        'block median m2': float(np.median(faces_a[:, 0])),
        'block thin <14m %': 100.0 * float(np.mean(faces_a[:, 1] < 14.0)),
        'blocks': len(faces),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--osm', type=Path, help='a directory of Overpass JSON files, one per town')
    parser.add_argument('--dense', type=Path, help='a directory of Overpass JSON files of dense old cities (souks, medinas), measured in windows')
    parser.add_argument('--styles', default='fantasy:4:1,english:7:0,german:11:0,italian:5:1,breton:3:0')
    args = parser.parse_args()
    rows: dict[str, dict[str, float]] = {}
    if args.osm:
        for path in sorted(args.osm.glob('*.json')):
            rows['real ' + path.stem] = measure(load_osm(path))
    for spec in args.styles.split(','):
        style, seed, river = spec.split(':')
        rows['made ' + style] = measure(generated(style, int(seed), bool(int(river))))
    if args.dense:
        for path in sorted(args.dense.glob('*.json')):
            rows['dense ' + path.stem] = windows(load_osm(path))
        for spec in args.styles.split(','):
            style, seed, river = spec.split(':')
            quarter = clip_to_disc(generated(style, int(seed), bool(int(river)), thieves=True), np.array(THIEVES_AT), THIEVES_RADIUS)
            row = measure(quarter)
            row['density m/ha'] = row['km'] * 1000.0 / (math.pi * THIEVES_RADIUS ** 2 / 10000.0)
            rows['thieves ' + style] = row
    rows = {k: v for k, v in rows.items() if v}
    names = list(rows['made ' + args.styles.split(',')[0].split(':')[0]])
    width = max(len(n) for n in rows)
    print(' ' * width, *[f'{n[:11]:>11}' for n in names])
    for name, row in rows.items():
        print(f'{name:<{width}}', *[f'{row[n]:>11.2f}' for n in names])
    for left, right, title in (('real', 'made', 'towns'), ('dense', 'thieves', 'dense quarters')):
        a = [r for k, r in rows.items() if k.startswith(left + ' ')]
        b = [r for k, r in rows.items() if k.startswith(right + ' ')]
        if a and b:
            print()
            print('%-26s %12s %12s' % ('median over ' + title, left, right))
            for n in names:
                print('%-26s %12.2f %12.2f' % (n, float(np.median([r[n] for r in a])), float(np.median([r[n] for r in b]))))


if __name__ == '__main__':
    main()
