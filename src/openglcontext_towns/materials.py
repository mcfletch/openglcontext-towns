"""Surface materials: a texture set, a tint and the size one tile covers on the ground."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

__all__ = ['Material', 'MaterialLibrary']


@dataclass(frozen=True)
class Material:
    """A PBR surface.

    ``texture`` names a Poly Haven style set (``<name>_diff.jpg``, ``_nor_gl.jpg``,
    ``_arm.jpg``) or is None for a plain colour. ``scale`` is how many metres one
    texture tile spans. ``grain`` is the direction the texture's pattern runs:
    ``'v'`` when planks or logs run up the image, ``'u'`` when they run across it.
    Beams are mapped so the grain follows their length either way.
    """

    name: str
    texture: str | None = None
    #: A derived colour map to use in place of ``<texture>_diff.jpg``, with the other maps from ``texture``.
    diffuse: str | None = None
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    scale: float = 1.0
    grain: str = 'v'
    roughness: float = 1.0
    metallic: float = 1.0
    normal_strength: float = 1.0
    double_sided: bool = False
    #: Draw as a cut-out: pixels with alpha below the cutoff are not drawn (leaves, grass blades).
    mask: bool = False
    alpha: float = 1.0
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: What the emitted light is multiplied by, to make a lamp or a window brighter than a lit wall.
    emissive_strength: float = 1.0
    #: Colour for a material with no texture; ``roughness`` and ``metallic`` are then plain factors.
    plain_roughness: float = 0.8
    plain_metallic: float = 0.0

    def tinted(self, name: str, tint: tuple[float, float, float], **changes: object) -> Material:
        """This material under another name and tint."""
        return replace(self, name=name, tint=tint, **changes)  # type: ignore[arg-type]


class MaterialLibrary:
    """The materials a scene uses, by name, and the folder their maps are read from."""

    def __init__(self, textures: Path) -> None:
        self.textures = Path(textures)
        self._materials: dict[str, Material] = {}

    def add(self, material: Material) -> Material:
        self._materials[material.name] = material
        return material

    def __getitem__(self, name: str) -> Material:
        return self._materials[name]

    def __contains__(self, name: str) -> bool:
        return name in self._materials

    def map_path(self, texture: str, kind: str) -> Path:
        return self.textures / ('%s_%s.jpg' % (texture, kind))

    def colour_path(self, material: Material) -> Path:
        """The colour map of a textured material."""
        assert material.texture is not None
        name = material.diffuse or material.texture
        png = self.textures / ('%s_diff.png' % name)
        return png if png.exists() else self.map_path(name, 'diff')
