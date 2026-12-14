"""A model or a building drawn from several sides, to PNG files, through the engine's viewer on a software rasteriser.

The viewer runs offscreen through EGL on llvmpipe, so a review never opens a window and its pictures do not depend on a
GPU. ``render_model`` stands one :class:`~openglcontext_towns.heroes.model.Model` on a floor and looks at it from four sides
and above; ``render_glb`` draws the named cameras of any file.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from OpenGLContext.loaders.gltf.writer import SceneNode, camera_node, write_glb

from openglcontext_towns.engine import MaterialCache, scene_nodes
from openglcontext_towns.heroes.model import Model
from openglcontext_towns.materials import MaterialLibrary

__all__ = ['render_glb', 'render_model', 'software_environment']


def software_environment() -> dict[str, str]:
    """The environment that has the viewer draw offscreen with llvmpipe: no display, no GPU."""
    environment = {key: value for key, value in os.environ.items() if key not in ('WAYLAND_DISPLAY', 'DISPLAY')}
    environment.update(EGL_PLATFORM='surfaceless', LIBGL_ALWAYS_SOFTWARE='1', PYOPENGL_PLATFORM='egl',
                       OPENGLCONTEXT_BACKEND='egl')
    return environment


def render_glb(glb: str | Path, out_dir: str | Path, cameras: Sequence[str], *, size: str = '1280x720', ibl: float = 0.8,
               timeout: float = 600.0, anim_time: float | None = None) -> list[Path]:
    """Draw each named camera of ``glb`` into ``out_dir`` as ``<stem>_<camera>.png``; returns the files written.

    ``anim_time`` pins the document's animation to that many seconds, and the files are ``<stem>_<camera>_t<seconds>.png``.
    """
    glb = Path(glb)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    viewer = Path(sys.executable).with_name('oglc-view')
    written = []
    for name in cameras:
        suffix = '' if anim_time is None else '_t%g' % anim_time
        target = out_dir / ('%s_%s%s.png' % (glb.stem, name, suffix))
        command = [str(viewer), str(glb), '--camera', name, '--size', size, '--ibl-intensity', str(ibl),
                   '--capture-image', str(target)]
        if anim_time is not None:
            command += ['--anim-time', repr(float(anim_time))]
        done = subprocess.run(command, env=software_environment(), capture_output=True, text=True, timeout=timeout)  # noqa: S603 the engine's own viewer
        if done.returncode or not target.exists():
            raise RuntimeError('oglc-view failed for camera %s:\n%s' % (name, done.stderr[-2000:]))
        written.append(target)
    return written


def render_model(model: Model, library: MaterialLibrary, out_dir: str | Path, *, level: int = 0, size: str = '960x720',
                 distance: float | None = None) -> list[Path]:
    """Draw ``model`` at ``level`` on a pale floor from the front, the two sides and the back, and from above."""
    low, high = model.bounds()
    centre = (low + high) / 2.0
    radius = float(np.linalg.norm(high - low)) / 2.0
    distance = distance or radius * 2.6
    cache = MaterialCache(library)
    floor = [SceneNode(mesh=p, name='floor') for p in _floor(library, cache, radius * 4)]
    parts = [SceneNode(mesh=primitives, name=model.name) for primitives in [model.primitives(cache, level)]]
    views = []
    names: list[str] = []
    for name, angle, lift in (('front', 0.0, 0.25), ('right', math.pi / 2, 0.25), ('back', math.pi, 0.25),
                              ('left', -math.pi / 2, 0.25), ('high', math.pi / 4, 1.3)):
        eye = centre + np.array([math.sin(angle) * math.cos(lift) * distance, math.sin(lift) * distance,
                                 math.cos(angle) * math.cos(lift) * distance])
        views.append(camera_node(name, eye, centre, yfov=math.radians(40)))
        names.append(name)
    path = Path(out_dir) / ('%s_L%d.glb' % (model.name, level))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_glb([*floor, *parts, *views], path=str(path))
    return render_glb(path, out_dir, names, size=size)


def _floor(library: MaterialLibrary, cache: MaterialCache, half: float) -> list:
    from openglcontext_towns.meshbuilder import MeshBuilder
    mesh = MeshBuilder({n: library[n] for n in library._materials})
    mesh.quad('flagstone', (-half, -0.005, half), (half, -0.005, half), (half, -0.005, -half), (-half, -0.005, -half))
    return [node.mesh for node in scene_nodes(mesh.mesh('floor'), cache)]
