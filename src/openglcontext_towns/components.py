"""Parts built once and placed many times: a market stall, a barrel, a leaf clump, a whole house.

A :class:`ComponentCache` builds a part in its own frame (origin at the part's foot, facing +z) the first time its key is asked
for, and hands every later request the same :class:`Component`. Placing a component (:meth:`Frame.place
<openglcontext_towns.frame.Frame.place>`, :meth:`MeshBuilder.place <openglcontext_towns.meshbuilder.MeshBuilder.place>`) is one array
transform of its vertices, so a hundred stalls cost one build. With a ``directory`` the components are kept on disk as well,
under a name made from the key and from the source of the generator itself, so a change to the generator never reads back
what an older one made.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import Counter
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from OpenGLContext import atomicfiles

from openglcontext_towns.cloth import ClothSheet
from openglcontext_towns.materials import Material
from openglcontext_towns.meshbuilder import MeshBuilder

if TYPE_CHECKING:
    from openglcontext_towns.frame import Frame

__all__ = ['Component', 'ComponentCache', 'component_directory', 'fingerprint', 'generator_hash']

#: What each stored array keeps, and in what type; the rest is rebuilt from these.
_FIELDS = ('positions', 'normals', 'uvs', 'tangents', 'colors')
_STORED = {'positions': 'f4', 'normals': 'f2', 'uvs': 'f4', 'tangents': 'f2', 'colors': 'u1'}


def component_directory() -> Path:
    """Where built components are kept between runs: ``$OPENGLCONTEXT_TOWNS_COMPONENTS``, or the user's cache."""
    named = os.environ.get('OPENGLCONTEXT_TOWNS_COMPONENTS')
    return Path(named) if named else Path.home() / '.cache' / 'openglcontext_towns' / 'components'


def fingerprint(*parts: object) -> str:
    """A short name for a description made of values whose ``repr`` is exact: the same parts give the same name in every run."""
    return hashlib.sha1(repr(parts).encode(), usedforsecurity=False).hexdigest()[:20]


@cache
def generator_hash() -> str:
    """A digest of this package's source, so stored components follow the code that made them."""
    digest = hashlib.sha1(usedforsecurity=False)
    for path in sorted(Path(__file__).parent.rglob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


@dataclass
class Component:
    """The triangles of one part by material, and any cloth it carries, in the part's own frame."""

    #: Material name -> ``positions``, ``normals``, ``uvs``, ``tangents``, ``colors`` (n, k) and ``indices`` (m,).
    arrays: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    cloths: tuple[ClothSheet, ...] = ()

    @property
    def triangle_count(self) -> int:
        return sum(len(a['indices']) for a in self.arrays.values()) // 3


class ComponentCache:
    """Builds components on demand, once each, from any thread."""

    def __init__(self, materials: dict[str, Material], directory: Path | None = None) -> None:
        self.materials = materials
        self.directory = directory
        self._made: dict[Hashable, Component] = {}
        self._locks: dict[Hashable, threading.Lock] = {}
        self._guard = threading.Lock()
        #: How many components were ``built``, ``loaded`` from disk and ``reused``.
        self.stats: Counter[str] = Counter()

    def get(self, key: Hashable, build: Callable[[Frame], None], *, detail: int = 0, cell: float = 1.0) -> Component:
        """The component named by ``key``, made by ``build(frame)`` (a frame at the origin, yaw 0) if it is not held yet."""
        found = self._made.get(key)
        if found is not None:
            self.stats['reused'] += 1
            return found
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            found = self._made.get(key)
            if found is not None:
                self.stats['reused'] += 1
                return found
            found = self._read(key)
            if found is None:
                found = self._build(build, detail, cell)
                self._write(key, found)
                self.stats['built'] += 1
            else:
                self.stats['loaded'] += 1
            self._made[key] = found
            return found

    # -- making ----------------------------------------------------------------

    def _build(self, build: Callable[[Frame], None], detail: int, cell: float) -> Component:
        from openglcontext_towns.frame import Frame
        scratch = MeshBuilder(self.materials, cell=cell, components=self)
        build(Frame(scratch, (0.0, 0.0, 0.0), 0.0, None, detail=detail))
        arrays = {name: batch.arrays() for name, batch in scratch.chunks.items() if batch.count}
        return Component(arrays, tuple(scratch.cloths))

    # -- the disk ----------------------------------------------------------------

    def _path(self, key: Hashable) -> Path | None:
        if self.directory is None:
            return None
        name = hashlib.sha1(repr((generator_hash(), key)).encode(), usedforsecurity=False).hexdigest()[:24]
        return self.directory / generator_hash() / (name + '.npz')

    def _read(self, key: Hashable) -> Component | None:
        path = self._path(key)
        if path is None or not path.exists():
            return None
        try:
            with np.load(path) as stored:
                meta = json.loads(str(stored['meta']))
                arrays = {}
                for i, name in enumerate(meta['materials']):
                    part = {f: stored['m%d_%s' % (i, f)] for f in _FIELDS}
                    part['colors'] = part['colors'].astype('f4') / 255.0
                    part['normals'] = part['normals'].astype('f4')
                    part['tangents'] = part['tangents'].astype('f4')
                    part['indices'] = stored['m%d_indices' % i]
                    arrays[name] = part
                cloths = tuple(ClothSheet(c['material'], stored['c%d_positions' % j], stored['c%d_uvs' % j], stored['c%d_indices' % j],
                                          list(c['pinned']), c['mass'], tuple(c['wind']), dict(c['extras']))
                               for j, c in enumerate(meta['cloths']))
        except (OSError, ValueError, KeyError):
            return None
        return Component(arrays, cloths)

    def _write(self, key: Hashable, component: Component) -> None:
        path = self._path(key)
        if path is None:
            return
        stored: dict[str, np.ndarray] = {}
        for i, part in enumerate(component.arrays.values()):
            for f in _FIELDS:
                value = part[f]
                if f == 'colors':
                    value = np.clip(np.rint(value * 255.0), 0, 255)
                stored['m%d_%s' % (i, f)] = value.astype(_STORED[f])
            stored['m%d_indices' % i] = part['indices'].astype('u4')
        meta: dict[str, Any] = {'materials': list(component.arrays), 'cloths': []}
        for j, sheet in enumerate(component.cloths):
            stored['c%d_positions' % j] = sheet.positions
            stored['c%d_uvs' % j] = sheet.uvs
            stored['c%d_indices' % j] = sheet.indices
            meta['cloths'].append({'material': sheet.material, 'pinned': [int(p) for p in sheet.pinned], 'mass': sheet.mass,
                                   'wind': list(sheet.wind), 'extras': dict(sheet.extras)})
        stored['meta'] = np.array(json.dumps(meta))
        # a file of its own for each write: another thread or another build of this town may be writing the same part
        with atomicfiles.staged_file(str(path)) as out:
            np.savez_compressed(out, **stored)  # type: ignore[arg-type] # numpy types the keyword arguments as the compress flag
