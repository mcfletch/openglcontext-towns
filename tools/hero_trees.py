"""Grow the trees of the hero town's clumps with ``openglcontext-trees`` and write them as the town's tree data.

    python tools/hero_trees.py            # rewrites src/openglcontext_towns/herotown/data/trees/

Each entry of :data:`TREES` is one grown tree: a species of the tree editor and the seed it grows from. For each the run writes
a near mesh and a walking-distance mesh (``<stem>.npz``, ``<stem>_walk.npz``, one unit tall), the bark and leaf pictures, the picture of
the whole tree that stands in for it far away (``<stem>_card.png``) and ``trees.json``, which lists the stems of each clump species
with their seeds and triangle counts. The card needs an offscreen GL context:

    env -u WAYLAND_DISPLAY -u DISPLAY EGL_PLATFORM=surfaceless PYOPENGL_PLATFORM=egl OPENGLCONTEXT_BACKEND=egl \\
        LIBGL_ALWAYS_SOFTWARE=1 python tools/hero_trees.py
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

from OpenGLContext.atomicfiles import staged_file
from openglcontext_trees.build import GrownTree, grow
from openglcontext_trees.document import TreeDocument
from openglcontext_trees.impostor import bake_card
from openglcontext_trees.lod import LodLevel, level_within
from openglcontext_trees.presets import preset
from openglcontext_trees.species import tree_height, write_level, write_species

from openglcontext_towns.herotown.treeaudit import problems

OUTPUT = Path(__file__).resolve().parents[1] / 'src' / 'openglcontext_towns' / 'herotown' / 'data' / 'trees'

#: Triangles of the mesh drawn within 70 m.
NEAR_TRIANGLES = 5000
#: Triangles of the mesh drawn from 70 to 200 m, its branch sides and the compass sectors whose widest branch it always keeps.
WALK_TRIANGLES, WALK_SIDES, WALK_SECTORS = 900, 4, 2
#: Pixels along the longer side of the whole-tree picture.
CARD_SIZE = 512


@dataclass(frozen=True)
class Entry:
    """One tree of the town: the clump ``kind`` it stands for, the editor species it is grown as and the seed."""

    kind: str
    species: str
    seed: int

    @property
    def stem(self) -> str:
        return '%s_%d' % (self.species.replace(' ', '_'), self.seed)


#: The trees of each clump species (``maple``, ``fir`` and ``oak`` are the names ``herotown.clumps`` gives its trees).
TREES = (
    Entry('maple', 'sugar maple', 2), Entry('maple', 'sugar maple', 3), Entry('maple', 'red maple', 4), Entry('maple', 'red maple', 3),
    Entry('fir', 'spruce', 2), Entry('fir', 'spruce', 3),
    Entry('oak', 'oak', 3), Entry('oak', 'oak', 4),
)


def audit(tree: GrownTree, level: LodLevel, which: int) -> list[str]:
    """What :mod:`~openglcontext_towns.herotown.treeaudit` finds wrong with ``level`` of ``tree`` at its unit height."""
    height = tree_height(tree)
    return problems(level.bark.positions / height, level.bark.indices, level.foliage.positions / height, level.foliage.indices, which)


def make(entry: Entry, directory: Path) -> dict[str, object]:
    """Write the files of ``entry`` into ``directory``; the manifest record of the tree."""
    tree = grow(TreeDocument(preset(entry.species), species=entry.species, seed=entry.seed))
    picture, width = bake_card(tree, size=CARD_SIZE)
    near = level_within(tree, NEAR_TRIANGLES)
    walk = level_within(tree, WALK_TRIANGLES, WALK_SIDES, WALK_SECTORS)
    for which, level in enumerate((near, walk)):
        found = audit(tree, level, which)
        if found:
            raise SystemExit('%s level %d: %s; choose another seed' % (entry.stem, which, '; '.join(found)))
    write_species(tree, str(directory), entry.stem, card_picture=(picture, width), near_triangles=NEAR_TRIANGLES)
    write_level(tree, walk, str(directory / ('%s_walk.npz' % entry.stem)))
    return {
        'stem': entry.stem, 'species': entry.species, 'seed': entry.seed, 'cardWidth': width,
        'nearTriangles': near.triangles, 'walkTriangles': walk.triangles,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out', type=Path, default=OUTPUT, help='the folder to write (default %(default)s)')
    arguments = parser.parse_args(argv)
    arguments.out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, list[dict[str, object]]] = {}
    for entry in TREES:
        record = make(entry, arguments.out)
        manifest.setdefault(entry.kind, []).append(record)
        print('%-16s near %5d  walk %5d' % (entry.stem, record['nearTriangles'], record['walkTriangles']))
    with staged_file(os.path.join(arguments.out, 'trees.json'), 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=2)
    total = sum(path.stat().st_size for path in arguments.out.iterdir())
    print('%d files, %.1f MB' % (len(list(arguments.out.iterdir())), total / 1e6))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
