"""Named viewpoints for a scene, and a renderer that has the engine's viewer draw each one to a PNG."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = ['View', 'camera_names', 'render_views', 'starting_view']


@dataclass(frozen=True)
class View:
    """A camera position and the point it looks at, in world metres."""

    name: str
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    fov_degrees: float = 55.0


#: The cameras a walker starts at, in the order they are preferred.
STARTING_VIEWS = ('street', 'market')


def starting_view(views: Sequence[View]) -> View | None:
    """The view a walker should start at: a street camera, else the market, else the first view, None for none."""
    by_name = {view.name: view for view in views}
    for name in STARTING_VIEWS:
        if name in by_name:
            return by_name[name]
    return views[0] if views else None


def camera_names(glb: str | Path) -> list[str]:
    """The cameras a scene file names, as the engine's viewer lists them."""
    viewer = Path(sys.executable).with_name('oglc-view')
    done = subprocess.run([str(viewer), str(glb), '--list-cameras'], check=True, capture_output=True, text=True)  # noqa: S603 the engine's own viewer
    return [match.group(1) for line in done.stdout.splitlines() if (match := re.match(r'^\d+: (.+)$', line.strip()))]


def render_views(glb: str | Path, out_dir: str | Path, *, only: tuple[str, ...] = (), size: str = '1600x900',
                 environment: str | None = None, ibl: float = 0.7) -> list[Path]:
    """Render each camera of a scene file with ``oglc-view`` into ``out_dir``; returns the images written."""
    glb = Path(glb)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    viewer = Path(sys.executable).with_name('oglc-view')
    written = []
    for name in camera_names(glb):
        if only and name not in only:
            continue
        target = out_dir / ('%s_%s.png' % (glb.stem, name))
        command = [str(viewer), str(glb), '--camera', name, '--size', size, '--ibl-intensity', str(ibl),
                   '--capture-image', str(target)]
        if environment:
            command += ['--environment', environment]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=os.environ)  # noqa: S603 the engine's own viewer
        written.append(target)
    return written
