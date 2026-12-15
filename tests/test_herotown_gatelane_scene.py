"""The materials of the gate lane's meshes."""
import numpy as np
import pytest

from openglcontext_towns.consolidate import consolidate
from openglcontext_towns.engine import MaterialCache, appearance_for
from openglcontext_towns.herotown.gatelane import layout as gl
from openglcontext_towns.herotown.gatelane.scene import LaneScene


@pytest.fixture(scope='module')
def scene(textures):
    return LaneScene(gl.plan_gatelane(7), textures, None, crop_size=64)


def test_a_lit_window_glows_through_its_leads_once_the_tile_is_joined(scene):
    mesh = scene.builder()
    for x, name in enumerate(('glass', 'glass_lit')):
        mesh.quad(name, *(np.array(p, 'f8') for p in ((x, 0, 0), (x + 1, 0, 0), (x + 1, 1, 0), (x, 1, 0))))
    drawn = [appearance_for(scene.library[p.extras['material']], MaterialCache(scene.library)).material
             for p in consolidate(mesh.mesh(), scene.library).primitives]
    assert [bool(m.emissiveTexture) for m in drawn] == [False, True]


def test_no_tree_or_grass_picture_shines_by_itself_in_the_night(scene):
    shining = [name for name, material in scene.materials.items()
               if name.startswith('hero_') and name.endswith(('_card', '_leaves')) and max(material.emissive) > 0.0]
    assert scene.trees and not shining
