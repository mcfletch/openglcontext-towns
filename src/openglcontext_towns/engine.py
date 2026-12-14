"""The engine adapter: a town's mesh as OpenGLContext nodes, and as a glTF file the engine's writer makes.

The layout and geometry code produces :class:`opengl_extrusions.Mesh` objects. This module is the only
place that knows OpenGLContext: it dresses each primitive with the kit's material (a
``PhysicalMaterial`` over the texture set), and hands the nodes to the engine's own
``GLTFWriter``, or to a ``GeneratedTileset``.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from opengl_extrusions import Mesh, Primitive
from OpenGLContext.loaders.gltf.writer import EncodedImage, SceneNode, camera_node, write_glb
from OpenGLContext.scenegraph.appearance import Appearance
from OpenGLContext.scenegraph.pbrmesh import PBRMesh
from OpenGLContext.scenegraph.physicalmaterial import PhysicalMaterial
from OpenGLContext.scenegraph.water import FLOWING

from openglcontext_towns.consolidate import consolidate
from openglcontext_towns.elevation import emissive_path
from openglcontext_towns.materials import Material, MaterialLibrary
from openglcontext_towns.views import View

__all__ = ['appearance_for', 'scene_nodes', 'write_scene', 'MaterialCache']

#: Where a cut-out stops drawing a texel, as the plants of the engine's cover system use.
ALPHA_CUTOFF = 0.45


class MaterialCache:
    """Appearances made once per material, and one image object per file, so the writer embeds each once."""

    def __init__(self, library: MaterialLibrary) -> None:
        self.library = library
        self._images: dict[Path, EncodedImage] = {}
        self._appearances: dict[str, Appearance] = {}

    def image(self, path: Path) -> EncodedImage:
        if path not in self._images:
            mime = 'image/png' if path.suffix == '.png' else 'image/jpeg'
            self._images[path] = EncodedImage(path.read_bytes(), mime_type=mime)
        return self._images[path]

    def appearance(self, name: str) -> Appearance:
        if name not in self._appearances:
            self._appearances[name] = appearance_for(self.library[name], self)
        return self._appearances[name]

    def appearances_like(self, name: str) -> list[Appearance]:
        """The appearances made so far that draw the library material ``name``: the ones of materials that join with it (:func:`~openglcontext_towns.consolidate.merge_key`)."""
        from openglcontext_towns.consolidate import merge_key
        wanted = merge_key(self.library[name])
        return [appearance for made, appearance in self._appearances.items() if merge_key(self.library[made]) == wanted]


def appearance_for(material: Material, cache: MaterialCache) -> Appearance:
    """The engine's appearance for a kit material."""
    library = cache.library
    settings: dict[str, Any] = {'baseColor': material.tint}
    if material.texture:
        settings.update(baseTexture=cache.image(library.colour_path(material)), metallic=material.metallic,
                        roughness=material.roughness)
        arm_path, normal_path = library.map_path(material.texture, 'arm'), library.map_path(material.texture, 'nor_gl')
        if arm_path.exists():
            arm = cache.image(arm_path)
            settings.update(metallicRoughnessTexture=arm, occlusionTexture=arm)
        if normal_path.exists():
            settings.update(normalTexture=cache.image(normal_path))
    else:
        settings.update(metallic=material.plain_metallic, roughness=material.plain_roughness)
    if any(material.emissive):
        settings['emissiveColor'] = material.emissive
    glow = emissive_path(library.colour_path(material)) if material.texture else None
    if glow is not None and glow.exists():
        settings.update(emissiveTexture=cache.image(glow), emissiveColor=(1.0, 1.0, 1.0))
    if material.emissive_strength != 1.0:
        settings['emissiveStrength'] = material.emissive_strength
    appearance_settings: dict[str, Any] = {}
    if material.mask:
        appearance_settings.update(alphaMode='MASK', alphaCutoff=ALPHA_CUTOFF)
    elif material.alpha < 1.0:
        appearance_settings.update(alphaMode='BLEND')
        settings['transparency'] = 1.0 - material.alpha
    return Appearance(material=PhysicalMaterial(**settings), **appearance_settings)


def scene_nodes(mesh: Mesh, cache: MaterialCache, *, join: bool = True, casts_shadow: bool = True, shadow_proxy: bool = False) -> list[SceneNode]:
    """One node for each primitive of ``mesh``, dressed with its material; with ``join``, materials that differ only in tint are one.

    Without ``casts_shadow`` the nodes say they are left out of the shadow maps, which a tile too far off to be seen shadowed need not draw.
    With ``shadow_proxy`` the tile's shadow is one more node, ``shadow_proxy``, holding every triangle of the solid materials and drawn
    into the shadow maps only; those materials' own nodes cast nothing. A cut-out material (leaves, grass) keeps casting by itself,
    since the proxy has no alpha test. A cut-out material is drawn and walked through: its nodes say ``OGLC_collides: false``, so a
    collision mesh built from the tile leaves out weeds, grass and leaves.
    """
    nodes = []
    proxied: list[Primitive] = []
    for primitive in (consolidate(mesh, cache.library) if join else mesh).primitives:
        name = primitive.extras['material']
        material = cache.library[name]
        node = PBRMesh(**cast('dict[str, Any]', primitive.arrays()), solid=not (material.double_sided or material.mask),
                       appearance=cache.appearance(name))
        extras: dict[str, Any] = {} if casts_shadow else {'OGLC_castsShadow': False}
        if shadow_proxy and casts_shadow and not material.mask:
            extras = {'OGLC_castsShadow': False}
            proxied.append(primitive)
        if material.mask:
            extras['OGLC_collides'] = False
        nodes.append(SceneNode(mesh=node, name=name, extras=extras or None))
    if proxied:
        parts = [p.arrays() for p in proxied]
        offsets = np.cumsum([0] + [len(a['positions']) for a in parts[:-1]])
        merged: dict[str, Any] = {key: np.concatenate([a[key] for a in parts]) for key in ('positions', 'normals', 'texcoords') if key in parts[0]}
        merged['indices'] = np.concatenate([a['indices'].astype('u4') + np.uint32(offset) for a, offset in zip(parts, offsets)])
        # dressed as an opaque material: a viewer that draws a blended one in a pass of its own would draw a proxy dressed so, shadow-only or not
        names = [p.extras['material'] for p in proxied]
        first = next((name for name in names if cache.library[name].alpha >= 1.0), names[0])
        nodes.append(SceneNode(mesh=PBRMesh(**merged, solid=False, appearance=cache.appearance(first)), name='shadow_proxy',
                               extras={'OGLC_shadowOnly': True}))
    return nodes


def scene_shapes(mesh: Mesh, cache: MaterialCache, *, join: bool = True) -> list[Any]:
    """One drawable ``Shape`` for each primitive of ``mesh``, for a scenegraph the engine draws directly; with ``join``, materials
    that differ only in tint are one.
    """
    from OpenGLContext.scenegraph.shape import Shape
    shapes = []
    for primitive in (consolidate(mesh, cache.library) if join else mesh).primitives:
        name = primitive.extras['material']
        material = cache.library[name]
        appearance = cache.appearance(name)
        geometry = PBRMesh(**cast('dict[str, Any]', primitive.arrays()), solid=not (material.double_sided or material.mask), appearance=appearance)
        shapes.append(Shape(geometry=geometry, appearance=appearance, collides=not material.mask))
    return shapes


def cloth_mesh(sheet: Any, cache: MaterialCache) -> PBRMesh:
    """The engine mesh of one piece of cloth, two-sided, dressed with its material."""
    return PBRMesh(positions=sheet.positions, normals=sheet.normals.astype('f4'), texcoords=sheet.uvs, indices=sheet.indices,
                   solid=False, appearance=cache.appearance(sheet.material))


def with_still_cloth(mesh: Mesh, sheets: Sequence[Any]) -> Mesh:
    """``mesh`` with each sheet of cloth added to it as triangles of its material, so a tile draws its awnings with its other geometry.

    A sheet that is not simulated is only a shape, and a node apiece costs a draw apiece in a viewer.
    """
    if not sheets:
        return mesh
    primitives = list(mesh.primitives)
    for sheet in sheets:
        n = len(sheet.positions)
        primitives.append(Primitive({'POSITION': np.asarray(sheet.positions, dtype='f4'), 'NORMAL': sheet.normals.astype('f4'),
                                     'TEXCOORD_0': np.asarray(sheet.uvs, dtype='f4'),
                                     'TANGENT': np.tile(np.array([1.0, 0.0, 0.0, 1.0], dtype='f4'), (n, 1)),
                                     'COLOR_0': np.ones((n, 4), dtype='f4')},
                                    np.asarray(sheet.indices, dtype='u4'), material=len(primitives), extras={'material': sheet.material}))
    return Mesh(primitives, mesh.name, [{'name': p.extras['material']} for p in primitives])


def cloth_nodes(sheets: Sequence[Any], cache: MaterialCache, *, simulate: bool = False) -> list[SceneNode]:
    """Each sheet as a glTF node. With ``simulate`` it is tagged ``cloth``, which the engine loads back as a soft body pinned where
    the sheet is tied; without, it is the sheet as authored, draped and still.
    """
    if not simulate:
        return [SceneNode(mesh=cloth_mesh(sheet, cache), name='cloth') for sheet in sheets]
    return [SceneNode(mesh=cloth_mesh(sheet, cache), name='cloth',
                      hook={'kind': 'cloth', 'pinned': [int(i) for i in sheet.pinned], 'mass': float(sheet.mass), 'bendCompliance': 0.03,
                      'wind': [float(v) for v in sheet.wind]}) for sheet in sheets]


def cloth_shapes(sheets: Sequence[Any], cache: MaterialCache, *, simulate: bool = False) -> list[Any]:
    """Each sheet as a drawable shape, or with ``simulate`` the engine's ``Cloth`` node around one, for a scenegraph the engine draws directly."""
    from OpenGLContext.scenegraph.shape import Shape
    from OpenGLContext.scenegraph.softnodes import Cloth
    nodes: list[Any] = []
    for sheet in sheets:
        mesh = cloth_mesh(sheet, cache)
        if not simulate:
            nodes.append(Shape(geometry=mesh, appearance=mesh.appearance))
            continue
        nodes.append(Cloth(children=[Shape(geometry=mesh, appearance=mesh.appearance)], pinned=[int(i) for i in sheet.pinned],
                           mass=float(sheet.mass), bendCompliance=0.03, wind=tuple(float(v) for v in sheet.wind)))
    return nodes


#: The fewest frames the river's reflection of the town goes without a draw: each draw is a second draw of the town.
RIVER_REFLECTION_REST = 3
#: How far from the viewer a stretch of river may be for it to reflect the town, and the length of the stretches the river is made of, metres.
#: Beyond the range a stretch is flat water showing the sky: only the river near the viewer pays for a second draw of the town.
RIVER_REFLECTION_RANGE = 150.0
SEGMENT = 100.0
#: The wave style of a town's river, so that a river seen from its bank reads as moving water: crests of ``amplitude`` metres every
#: ``wavelength`` metres running along ``flow`` at ``speed`` metres a second, ``steepness`` for how sharply they tilt the surface, and a
#: finer ``ripple`` a few metres across. Every value a viewer sees is set here; the engine's ``FLOWING`` supplies the rest.
RIVER_STYLE = FLOWING.varied(name='river', amplitude=0.15, wavelength=3.4, speed=2.0, steepness=0.1134, ripple=3.0, flow=(1.0, 0.0))


def _river_ribbon(points: np.ndarray, widths: np.ndarray, reflect: bool) -> PBRMesh | None:
    from OpenGLContext.scenegraph.water import water_ribbon
    river = water_ribbon(points, widths, RIVER_STYLE, on_gpu=True)
    if river is None:
        return None
    # glTF holds the geometry and the material, not the style: the tag says this sheet is water and spells out how it moves
    river.appearance.material.hook = {
        'kind': 'water', 'material': 'engine', 'reflect': reflect, 'reflectionRest': RIVER_REFLECTION_REST,
        'reflectionRange': RIVER_REFLECTION_RANGE,
        'style': {'style': 'flowing', 'amplitude': float(RIVER_STYLE.amplitude), 'wavelength': float(RIVER_STYLE.wavelength),
                  'speed': float(RIVER_STYLE.speed), 'steepness': float(RIVER_STYLE.steepness), 'ripple': float(RIVER_STYLE.ripple),
                  'flow': [float(v) for v in RIVER_STYLE.flow]}}
    return river


def river_mesh(terrain: object, bounds: tuple[float, float, float, float], *, reflect: bool = True) -> PBRMesh | None:
    """The engine's moving river surface over ``bounds`` as one sheet, or None for terrain with no river.

    It is ``OpenGLContext.scenegraph.water.water_ribbon`` along the river's course in :data:`RIVER_STYLE`, meshed flat with the wave
    left to the card, drawn with the engine's water material: reflective, transparent over a bed that the ground draws, and moving. With ``reflect`` false it shows the sky and not the town: a reflection is a
    second draw of the town, which is about half of a frame spent beside a river. :func:`river_meshes` is the river as it is baked.
    """
    from openglcontext_towns.rivers import river_course
    course = river_course(terrain, bounds)
    if course is None:
        return None
    return _river_ribbon(course[0], course[1], reflect)


def river_meshes(terrain: object, bounds: tuple[float, float, float, float], *, reflect: bool = True,
                 segment: float = SEGMENT) -> list[PBRMesh]:
    """The river over ``bounds`` as stretches of about ``segment`` metres, each a sheet of water with bounds of its own.

    A stretch reflects the town only for a viewer within :data:`RIVER_REFLECTION_RANGE` of it (the water hook's ``reflectionRange``), so
    the reflection, a second draw of the town, is paid for along the part of the river that can be seen close and not along the
    whole of it. Neighbouring stretches share a point of the course so that the sheets meet. An empty list is a terrain with no river.
    """
    from openglcontext_towns.rivers import river_course
    course = river_course(terrain, bounds)
    if course is None:
        return []
    points, widths = course
    gaps = np.linalg.norm(np.diff(points[:, [0, 2]], axis=0), axis=1)
    run = max(2, int(round(segment / max(float(np.mean(gaps)) if len(gaps) else segment, 1e-6))) + 1)
    out: list[PBRMesh] = []
    start = 0
    while start < len(points) - 1:
        stop = min(start + run, len(points))
        mesh = _river_ribbon(points[start:stop], widths[start:stop], reflect)
        if mesh is not None:
            out.append(mesh)
        start = stop - 1
    return out


def write_scene(mesh: Mesh, library: MaterialLibrary, path: str | Path, *, views: Sequence[View] = (),
                extra: Sequence[SceneNode] = ()) -> bytes:
    """Write ``mesh`` as a GLB with the engine's writer; returns the bytes.

    Each of ``views`` becomes a named camera in the file, so a viewer opens the scene where it was
    authored and ``oglc-view --camera NAME`` stands at the view.
    """
    cache = MaterialCache(library)
    cameras = [camera_node(v.name, v.eye, v.target, yfov=math.radians(v.fov_degrees)) for v in views]
    return write_glb([*scene_nodes(mesh, cache), *cameras, *extra], path=str(path))
