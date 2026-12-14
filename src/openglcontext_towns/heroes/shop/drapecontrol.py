"""Drawing and gathering the velvet drapes of the workshop's windows.

Each window has two nodes, ``drape-<window>-drawn`` (the cloth across the window) and ``drape-<window>-open`` (the cloth gathered at the sides),
of which the building is written with one shown. :class:`DrapeControl` swaps them in a loaded scene as :class:`~openglcontext_towns.heroes.doorcontrol.DoorControl`
swaps a door, and :func:`drape_controls` finds the control of every window of a scene.
"""
from __future__ import annotations

import re
from typing import Any

from openglcontext_towns.heroes.doorcontrol import DoorControl

__all__ = ['DrapeControl', 'drape_controls']

_OPEN = re.compile(r'drape-(?P<window>.+)-open$')


class DrapeControl(DoorControl):
    """The two drape nodes of one window: the open one is the gathered cloth, the shut one the drawn cloth."""

    @classmethod
    def for_window(cls, scene: Any, window: str) -> DrapeControl:
        """The control of the drapes of ``window`` (``'workshop-window-1'``, ``'rear-window'``)."""
        return cls(scene, opened='drape-%s-open' % window, closed='drape-%s-drawn' % window)

    @property
    def is_drawn(self) -> bool:
        """Whether the cloth is drawn across the window."""
        return not self.is_open

    def draw(self) -> None:
        """Draw the drapes across the window."""
        self.close()

    def gather(self) -> None:
        """Gather the drapes at the sides of the window."""
        self.open()


def drape_controls(scene: Any) -> dict[str, DrapeControl]:
    """The control of every window of ``scene`` that has both its drape nodes, by window name."""
    names = {name for name in scene.node_names.values() if name}
    found = {}
    for name in sorted(names):
        match = _OPEN.fullmatch(name)
        if match and 'drape-%s-drawn' % match['window'] in names:
            found[match['window']] = DrapeControl.for_window(scene, match['window'])
    return found
