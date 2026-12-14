"""The river reflects probes of the town captured from the baked world, not a second draw of it.

A river stretch is drawn a reflection of the town by the engine's planar reflector: a second draw of the scene for
as long as the water is in view, which on a dense town is most of a frame. A *probe* is the town seen from a point on
the stretch, captured once into the six faces of a cube (:mod:`OpenGLContext.passes.mirrorprobecapture`) and kept in
a file; the water reflects that, read through a box about the stretch so near banks and buildings move across the
surface as the viewer does (:mod:`OpenGLContext.passes.mirrorprobe`). The reflection then costs a texture lookup.

:func:`bake_river_probes` opens a baked town's tilesets, one for each mood (:mod:`openglcontext_towns.moods`), streams the
whole town in around each stretch and captures it, and writes for each mood

- ``tiles/river-<k>-<mood>.hdr``, the probe of stretch ``k``, in that mood's light and sky;
- ``tiles/apron-<mood>.glb``, the apron with each river's water tag naming its probe;
- the mood's ``tileset-<mood>.json``, pointing at that apron instead of ``tiles/apron.glb``.

The apron the bake wrote, ``tiles/apron.glb``, is left as it is. ``tileset.json`` is given what the tileset of its
mood is given. A tileset opened by an engine that has no probe sampler for the water, or whose file cannot be read,
shows the river as the planar reflector draws it.

The probe is taken from a point of the water a little above it, and the box it is read through is the stretch's bounds
with a margin: the nearest banks and buildings the stretch reflects stand about that far off.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pygltflib

from openglcontext_towns.moods import MOODS

__all__ = ['APRON', 'EYE_RISE', 'MARGIN', 'RiverStretch', 'bake_river_probes', 'retarget', 'river_stretches', 'write_probed_apron']

log = logging.getLogger(__name__)

#: The apron a bake writes, relative to the dataset: the geometry beyond the town, and the river.
APRON = 'tiles/apron.glb'

#: How far above its water a stretch's probe is captured from, metres: clear of the ripple and the surface itself.
EYE_RISE = 0.4

#: How far beyond a stretch's bounds the box its probe is read through reaches, (across and along the water, up), metres.
MARGIN = (35.0, 30.0)

#: Texels on a side of a probe's face.
SIZE = 256


@dataclass(frozen=True)
class RiverStretch:
    """One river sheet of an apron: where it lies, in the sheet's own coordinates, and the point its probe is captured from"""

    name: str
    low: tuple[float, float, float]
    high: tuple[float, float, float]
    #: A point of the water, raised by :data:`EYE_RISE`.
    eye: tuple[float, float, float]

    def extent(self, margin: Sequence[float] = MARGIN) -> tuple[float, float, float]:
        """Half the box the stretch's probe is read through about :attr:`eye`: the stretch's bounds and ``margin`` (across, up)"""
        across = float(margin[0])
        return (max(self.eye[0] - self.low[0], self.high[0] - self.eye[0]) + across, float(margin[1]),
                max(self.eye[2] - self.low[2], self.high[2] - self.eye[2]) + across)


def _positions(document: pygltflib.GLTF2, index: int, blob: bytes) -> np.ndarray:
    """The ``(N, 3)`` float32 positions an accessor of a binary glTF holds"""
    accessor = document.accessors[index]
    view = document.bufferViews[accessor.bufferView]
    start = (view.byteOffset or 0) + (accessor.byteOffset or 0)
    stride = view.byteStride or 12
    if stride == 12:
        return np.frombuffer(blob, dtype='<f4', count=accessor.count * 3, offset=start).reshape(-1, 3)
    packed = np.frombuffer(blob, dtype=np.uint8, count=(accessor.count - 1) * stride + 12, offset=start)
    return np.lib.stride_tricks.as_strided(packed, (accessor.count, 12), (stride, 1)).copy().view('<f4').reshape(-1, 3)


def _is_water(material: Any) -> bool:
    hook = (getattr(material, 'extensions', None) or {}).get('OGLC_hook')
    return isinstance(hook, dict) and hook.get('kind') == 'water'


def river_stretches(apron: Path | str) -> list[RiverStretch]:
    """The river sheets of an apron, in the order the bake named them ``river-0``, ``river-1`` and so on"""
    document = pygltflib.GLTF2().load_binary(str(apron))
    blob = document.binary_blob()
    found = []
    for node in document.nodes:
        if not (node.name or '').startswith('river') or node.mesh is None:
            continue
        primitive = document.meshes[node.mesh].primitives[0]
        if primitive.material is None or not _is_water(document.materials[primitive.material]):
            continue
        points = _positions(document, primitive.attributes.POSITION, blob)
        low, high = points.min(axis=0), points.max(axis=0)
        middle = (low + high) / 2.0
        nearest = points[int(np.argmin(np.hypot(points[:, 0] - middle[0], points[:, 2] - middle[2])))]
        found.append(RiverStretch(
            node.name, tuple(float(v) for v in low), tuple(float(v) for v in high),  # type: ignore[arg-type]
            (float(nearest[0]), float(nearest[1]) + EYE_RISE, float(nearest[2]))))
    return found


def write_probed_apron(apron: Path | str, target: Path | str, probes: Mapping[str, str],
                       margin: Sequence[float] = MARGIN) -> None:
    """Write ``apron`` to ``target`` with each river named in ``probes`` reflecting the probe file ``probes`` maps it to.

    ``probes`` maps a stretch's name to its file's path relative to ``target``'s directory. The water tag of each carries the
    file, the point it was captured from and half the box it is read through, as the engine's water hook reads them
    (``reflectionProbe``, ``reflectionProbeCentre``, ``reflectionProbeExtent``); everything else in the apron is as it was.
    """
    stretches = {stretch.name: stretch for stretch in river_stretches(apron)}
    document = pygltflib.GLTF2().load_binary(str(apron))
    for node in document.nodes:
        uri = probes.get(node.name or '')
        if uri is None or node.mesh is None:
            continue
        stretch = stretches[node.name]
        material = document.materials[document.meshes[node.mesh].primitives[0].material]
        material.extensions['OGLC_hook'] = {
            **material.extensions['OGLC_hook'], 'reflectionProbe': uri,
            'reflectionProbeCentre': [float(v) for v in stretch.eye],
            'reflectionProbeExtent': [float(v) for v in stretch.extent(margin)]}
    document.save_binary(str(target))


def retarget(text: str, source: str, target: str) -> str:
    """A tileset document's text with the tile ``source`` replaced by ``target``, which it must name"""
    document = json.loads(text)
    found = 0

    def walk(node: Any) -> None:
        nonlocal found
        if isinstance(node, dict):
            for key, value in node.items():
                if key == 'uri' and value == source:
                    node[key] = target
                    found += 1
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(document)
    if not found:
        raise ValueError('the tileset does not name the apron %r' % (source,))
    return json.dumps(document, indent=1)


def _capture(tileset: Path, eyes: Sequence[tuple[float, float, float]], size: int, workers: int,
             progress: Callable[[int, int], None] | None) -> list[np.ndarray]:
    """The probe of each of ``eyes``, from the town ``tileset`` names, streamed in whole round each"""
    from OpenGLContext import windowsystem
    from OpenGLContext.context import Context
    from OpenGLContext.passes.mirrorprobecapture import bake_mirror_probes
    from OpenGLContext.scenegraph.basenodes import sceneGraph
    from OpenGLContext.scenegraph.tilesterrain import TilesTerrain

    unavailable = windowsystem.probe(windowsystem.offscreenName())
    if unavailable is not None:
        raise RuntimeError('no offscreen context to capture the probes in (%s)' % (unavailable,))
    terrain = TilesTerrain(str(tileset), workers=workers, memory_budget=1024 * 1024 * 1024)

    class Baker(Context):
        windowSystemName = 'offscreen'
        renderer = 'pbr'
        profile = 'core'

        def OnInit(self) -> None:
            self.sg = sceneGraph(children=[terrain])

    def stream(eye: tuple[float, float, float]) -> None:
        # no view: every tile round the point is refined by its distance, not only those a camera faces
        terrain.update_for_camera(np.asarray(eye, 'd'), size / 2.0)
        terrain.wait_for_loads(timeout=30.0)

    try:
        with Baker(size=(96, 96), ibl='full') as context:
            return bake_mirror_probes(context, eyes, size=size, frames_before=12, frames_per_probe=10,
                                      before_frame=stream, progress=progress)
    finally:
        terrain.shutdown()


def _counted(say: Callable[[str], None], mood: str) -> Callable[[int, int], None]:
    """A progress callback for ``mood``'s probes that reports through ``say``"""
    def report(done: int, total: int) -> None:
        say('%s: probe %d/%d' % (mood, done, total))
    return report


def bake_river_probes(directory: Path | str, size: int = SIZE, margin: Sequence[float] = MARGIN,
                      moods: Sequence[str] | None = None,
                      progress: Callable[[str], None] | None = None, workers: int = 2) -> int:
    """Capture the river's probes for each mood of the baked town in ``directory``; how many probe files were written.

    ``moods`` are the hours to capture, every mood the dataset has a ``tileset-<mood>.json`` for by default. A town with no
    river writes nothing. Raises ``RuntimeError`` where no offscreen context can be opened.
    """
    from OpenGLContext import atomicfiles
    from OpenGLContext.passes import mirrorprobe
    say = progress or (lambda text: None)
    root = Path(directory)
    apron = root / APRON
    stretches = river_stretches(apron)
    if not stretches:
        return 0
    chosen = [mood for mood in (moods if moods is not None else MOODS) if (root / ('tileset-%s.json' % mood)).exists()]
    default = (root / 'tileset.json').read_text() if (root / 'tileset.json').exists() else None
    written = 0
    for mood in chosen:
        tileset = root / ('tileset-%s.json' % mood)
        say('%s: capturing %d probes' % (mood, len(stretches)))
        original = tileset.read_text()
        faces = _capture(tileset, [stretch.eye for stretch in stretches], size, workers, _counted(say, mood))
        probes = {}
        for stretch, face in zip(stretches, faces, strict=True):
            name = '%s-%s.hdr' % (stretch.name, mood)
            atomicfiles.write_bytes(str(root / 'tiles' / name), mirrorprobe.encode(face))
            probes[stretch.name] = name
            written += 1
        target = 'tiles/apron-%s.glb' % mood
        write_probed_apron(apron, root / target, probes, margin)
        moved = retarget(original, APRON, target)
        atomicfiles.write_text(str(tileset), moved)
        if default is not None and default == original:
            atomicfiles.write_text(str(root / 'tileset.json'), moved)
    return written
