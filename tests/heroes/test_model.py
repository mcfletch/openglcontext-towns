"""A model built at several levels of detail is one mesh per level, shared by every node that places it."""
import numpy as np
import pytest
from OpenGLContext.loaders.gltf.writer import GLTFWriter

from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.heroes.model import build_model, part_nodes, placed, quaternion_y
from openglcontext_towns.parts import beam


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


PIVOT = (0.0, 1.0, 0.0)


def _pendulum(frame):
    """A block with a rod hung from the point 1 m up: the rod is a part that turns about it."""
    frame.box('oak_dark', np.array([-0.5, 0.0, -0.5]), np.eye(3), (1.0, 0.9, 1.0))
    if frame.detail < 2:
        rod = frame.split('rod', PIVOT)
        rod.box('iron', np.array([-0.02, 0.4, -0.02]), np.eye(3), (0.04, 0.6, 0.04))


class TestParts:
    def test_a_part_is_a_model_of_its_own_with_its_origin_at_the_pivot(self, hero_lib):
        model = build_model(hero_lib, 'pendulum', _pendulum)
        low, high = model.parts['rod'].bounds()
        assert np.allclose(low, (-0.02, -0.6, -0.02)) and np.allclose(high, (0.02, 0.0, 0.02))
        assert model.pivots['rod'] == PIVOT

    def test_the_bounds_hold_the_parts_at_rest(self, hero_lib):
        low, high = build_model(hero_lib, 'pendulum', _pendulum).bounds()
        assert float(high[1]) == pytest.approx(1.0) and float(low[1]) == pytest.approx(0.0)

    def test_the_body_leaves_the_part_out(self, hero_lib):
        model = build_model(hero_lib, 'pendulum', _pendulum)
        body = np.concatenate([np.asarray(p.positions) for p in model.levels[0].primitives])
        assert float(body[:, 1].max()) == pytest.approx(0.9) and len(model.levels[0].primitives) == 1

    def test_a_part_has_the_levels_it_was_drawn_at(self, hero_lib):
        model = build_model(hero_lib, 'pendulum', _pendulum)
        assert len(model.levels) == 3 and [len(level.primitives) for level in model.parts['rod'].levels] == [1, 1, 0]
        assert model.triangles(0) > model.body_triangles(0) and model.triangles(2) == model.body_triangles(2)

    def test_a_frame_that_collects_no_parts_draws_one_in_place(self, hero_lib):
        from openglcontext_towns.frame import Frame
        from openglcontext_towns.meshbuilder import MeshBuilder
        mesh = MeshBuilder({n: hero_lib[n] for n in hero_lib._materials})
        _pendulum(Frame(mesh, (0.0, 0.0, 0.0)))
        points = np.concatenate([np.asarray(p.positions) for p in mesh.mesh('whole').primitives])
        assert float(points[:, 1].max()) == pytest.approx(1.0)

    def test_a_part_cannot_be_split_at_two_pivots(self, hero_lib):
        def broken(frame):
            frame.split('rod', (0.0, 1.0, 0.0))
            frame.split('rod', (0.0, 2.0, 0.0))
        with pytest.raises(ValueError, match='pivot'):
            build_model(hero_lib, 'broken', broken)

    def test_the_part_nodes_sit_at_their_pivots_and_do_not_collide(self, hero_lib):
        model = build_model(hero_lib, 'pendulum', _pendulum)
        nodes = part_nodes(model, MaterialCache(hero_lib), 'clock-1')
        assert [n.name for n in nodes] == ['clock-1-rod'] and nodes[0].translation == PIVOT
        assert nodes[0].extras == {'OGLC_collides': False}
