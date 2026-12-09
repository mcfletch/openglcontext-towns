"""Opening and shutting the doors of a hero building: the front door, which has a ``door-closed`` node and a ``door-open`` node, and any hidden door.

The building is written with one of them shown. Showing ``door-open`` also puts into force the zones that look through
the door, which are its children, so the interior is drawn to a camera standing in front of the open door and to none in front of a
shut one. A hidden door is a pair of nodes ``secret-<route>-<door>-closed`` and ``-open`` in the same way. The control holds no GL: it
sets the ``visible`` field of two nodes of a loaded scene.
"""
from __future__ import annotations

import re
from typing import Any

__all__ = ['DoorControl', 'secret_doors']

_HIDDEN = re.compile(r'secret-(?P<name>.+)-open$')


class DoorControl:
    """The door of a loaded scene (a :class:`~OpenGLContext.loaders.gltf.scene.GLTFScene`) found by the names the building writes."""

    def __init__(self, scene: Any, *, opened: str = 'door-open', closed: str = 'door-closed') -> None:
        names = {name: index for index, name in scene.node_names.items() if name}
        missing = [name for name in (opened, closed) if name not in names]
        if missing:
            raise KeyError('the scene has no node named %s' % ', '.join(repr(name) for name in missing))
        self._open = scene.node_transforms[names[opened]]
        self._closed = scene.node_transforms[names[closed]]

    @classmethod
    def named(cls, scene: Any, base: str) -> DoorControl:
        """The control of the pair of nodes ``<base>-open`` and ``<base>-closed``."""
        return cls(scene, opened=base + '-open', closed=base + '-closed')

    @property
    def is_open(self) -> bool:
        """Whether the open door is the one shown."""
        return bool(self._open.visible)

    def set(self, opened: bool) -> None:
        """Show the open door and hide the shut one, or the reverse."""
        self._open.visible = bool(opened)
        self._closed.visible = not opened

    def open(self) -> None:
        """Stand the door open."""
        self.set(True)

    def close(self) -> None:
        """Shut the door."""
        self.set(False)

    def toggle(self) -> bool:
        """Open a shut door and shut an open one; returns whether it is now open."""
        self.set(not self.is_open)
        return self.is_open


def secret_doors(scene: Any) -> dict[str, DoorControl]:
    """The controls of every hidden door of ``scene`` that has both its nodes, by name: ``'family-door'``, ``'family-postern'`` and so on."""
    names = {name for name in scene.node_names.values() if name}
    found = {}
    for name in sorted(names):
        match = _HIDDEN.fullmatch(name)
        if match and 'secret-%s-closed' % match['name'] in names:
            found[match['name']] = DoorControl.named(scene, 'secret-' + match['name'])
    return found
