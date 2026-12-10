"""Writing files so a reader never sees half of one."""
from __future__ import annotations

from pathlib import Path


def write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` by writing a neighbour and renaming it into place."""
    partial = path.with_name(path.name + '.part')
    partial.write_text(text)
    partial.replace(path)


def write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` by writing a neighbour and renaming it into place."""
    partial = path.with_name(path.name + '.part')
    partial.write_bytes(data)
    partial.replace(path)
