"""The cathedral of the Silver Huntress assembled as one glTF document: the church, its nunnery and its close, with every camera of the three parts.

:func:`build_cathedral` builds each part (:func:`~openglcontext_towns.heroes.cathedral.church_build.build_church`, :func:`~openglcontext_towns.heroes.cathedral.nunnery_build.build_nunnery`,
:func:`~openglcontext_towns.heroes.cathedral.yard_build.build_yard`) and gathers their nodes under one root, arranged so that a camera inside the church draws only the outside
a doorway looks out on (:mod:`~openglcontext_towns.heroes.cathedral.sight`); :func:`write_cathedral` writes it as a GLB with the cameras of the views.
The doors are node pairs named ``<door>-closed`` and ``<door>-open``: ``great-door``, ``wicket``, ``cloister-door``, ``nunnery-door``, ``yard-gate`` and ``yard-postern``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from OpenGLContext.loaders.gltf.writer import SceneNode, camera_node, write_glb

from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.heroes.cathedral import church_build, nunnery_build, sight, yard_build
from openglcontext_towns.heroes.cathedral.assembly import SitePart
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.cathedral.site import SitePlan
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.views import View

__all__ = ['Cathedral', 'build_cathedral', 'write_cathedral', 'VIEWS', 'DOOR_NAMES']

#: Every door pair of the document.
DOOR_NAMES = ('great-door', 'wicket', 'cloister-door', 'nunnery-door', 'yard-gate', 'yard-postern')

VIEWS = (*church_build.VIEWS, *nunnery_build.VIEWS, *yard_build.VIEWS)


@dataclass
class Cathedral:
    """The assembled site: its root node, the three parts, and what is missing."""

    root: SceneNode
    church: SitePart
    nunnery: SitePart
    yard: SitePart
    site: SitePlan
    missing: list[str] = field(default_factory=list)

    @property
    def parts(self) -> tuple[SitePart, SitePart, SitePart]:
        """The church, the nunnery and the yard."""
        return (self.church, self.nunnery, self.yard)

    def named(self, name: str) -> SceneNode:
        """The node a part names ``name``."""
        for part in self.parts:
            if name in part.named:
                return part.named[name]
        raise KeyError(name)

    def triangles(self, name: str, level: int = 0) -> int:
        """The triangles of the model ``name`` at ``level``, from whichever part built it."""
        for part in self.parts:
            if name in part.models:
                return part.models[name].triangles(level)
        raise KeyError(name)


def build_cathedral(library: MaterialLibrary, site: SitePlan | None = None, *, style: str = 'elvish', seed: int = 7, door_open: bool = False, wicket_open: bool = False, cloister_open: bool = False,
                    nunnery_door_open: bool = False, gate_open: bool = False) -> Cathedral:
    """Build the church in ``style`` (``'elvish'`` or ``'gothic'``, see :mod:`~openglcontext_towns.heroes.cathedral.style`), the nunnery and the close and gather their nodes under one root; each door starts shut unless its argument says it stands open."""
    site = site or SitePlan(church=CathedralPlan(style=style))
    cache = MaterialCache(library)
    church = church_build.build_church(library, cache, site.church, seed=seed, door_open=door_open, wicket_open=wicket_open, cloister_open=cloister_open)
    nunnery = nunnery_build.build_nunnery(library, cache, site, seed=seed, door_open=nunnery_door_open)
    yard = yard_build.build_yard(library, cache, site, seed=seed, gate_open=gate_open)
    root = SceneNode(name='silver-huntress', children=sight.hide_from_inside(site, cache, church, nunnery, yard), extras={'title': 'The Cathedral of the Silver Huntress', 'kind': 'cathedral'})
    missing = [*church.missing, *nunnery.missing, *yard.missing]
    return Cathedral(root, church, nunnery, yard, site, missing)


def write_cathedral(path: str | Path, library: MaterialLibrary, site: SitePlan | None = None, *, views: tuple[View, ...] = VIEWS, **options: bool | int | str) -> Cathedral:
    """Build the site and write it as a GLB at ``path``; the cameras of ``views`` are in the file.

    ``options`` are :func:`build_cathedral`'s: ``style``, ``seed``, ``door_open``, ``wicket_open``, ``cloister_open``, ``nunnery_door_open`` and ``gate_open``.
    """
    built = build_cathedral(library, site, **options)  # type: ignore[arg-type] # each key is one of build_cathedral's own
    cameras = [camera_node(v.name, v.eye, v.target, yfov=math.radians(v.fov_degrees)) for v in views]
    write_glb([built.root, *cameras], path=str(path))
    return built
