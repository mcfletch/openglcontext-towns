"""A model built at several levels of detail is one mesh per level, shared by every node that places it."""
import numpy as np
from OpenGLContext.loaders.gltf.writer import GLTFWriter

from opengl_towns.engine import MaterialCache
from opengl_towns.heroes.model import build_model, placed, quaternion_y
from opengl_towns.parts import beam


def _block(frame):
    frame.box('oak_dark', np.array([-0.5, 0.0, -0.5]), np.eye(3), (1.0, 1.0, 1.0))
    if frame.detail == 0:
        beam(frame, 'iron', np.array([-0.4, 1.0, 0.0]), np.array([0.4, 1.0, 0.0]), 0.05, 0.05, np.array([0.0, 1.0, 0.0]))


class TestModel:
    def test_each_detail_is_a_level_and_the_finest_comes_first(self, hero_lib):
        model = build_model(hero_lib, 'block', _block, levels=(0, 2))
        assert len(model.levels) == 2
        assert model.triangles(0) > model.triangles(1)

    def test_a_level_beyond_the_last_is_the_last(self, hero_lib):
        model = build_model(hero_lib, 'block', _block, levels=(0, 2))
        assert model.triangles(5) == model.triangles(1)

    def test_bounds_hold_the_geometry(self, hero_lib):
        low, high = build_model(hero_lib, 'block', _block).bounds()
        assert np.allclose(low, (-0.5, 0.0, -0.5)) and np.allclose(high, (0.5, 1.025, 0.5))

    def test_a_level_is_drawn_once_however_often_it_is_asked_for(self, hero_lib):
        model = build_model(hero_lib, 'block', _block)
        cache = MaterialCache(hero_lib)
        assert model.primitives(cache, 0) is model.primitives(cache, 0)


class TestPlacing:
    def test_nodes_share_one_mesh_per_level_in_the_document(self, hero_lib):
        model = build_model(hero_lib, 'block', _block, levels=(0, 2))
        cache = MaterialCache(hero_lib)
        writer = GLTFWriter()
        for x in range(6):
            writer.add_node(placed(model, cache, (x * 2.0, 0.0, 0.0), 0.3 * x))
        document = writer.document()
        assert len(document['meshes']) == 2
        assert len([n for n in document['nodes'] if 'mesh' in n]) == 12

    def test_the_node_carries_the_placement_and_names_its_levels(self, hero_lib):
        model = build_model(hero_lib, 'block', _block, levels=(0, 2))
        node = placed(model, MaterialCache(hero_lib), (1.0, 2.0, 3.0), 0.5)
        assert node.translation == (1.0, 2.0, 3.0) and node.rotation == quaternion_y(0.5)
        assert len(node.lod) == 1 and len(node.lod_coverage) == 2

    def test_a_one_level_model_has_no_alternatives(self, hero_lib):
        model = build_model(hero_lib, 'block', _block, levels=(0,))
        node = placed(model, MaterialCache(hero_lib), (0.0, 0.0, 0.0))
        assert not node.lod and node.lod_coverage is None

    def test_a_quarter_turn_is_the_quaternion_of_a_quarter_turn(self):
        x, y, z, w = quaternion_y(np.pi / 2)
        assert (x, z) == (0.0, 0.0) and np.isclose(y, np.sin(np.pi / 4)) and np.isclose(w, np.cos(np.pi / 4))
