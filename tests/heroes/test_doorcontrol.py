"""The door's control sets the visibility of the two door nodes of a loaded scene."""
import pytest
from OpenGLContext.loaders.gltf import loader
from OpenGLContext.loaders.gltf.writer import GLTFWriter, SceneNode, ZoneNode, zone_box
from OpenGLContext.scenegraph.pbrmesh import PBRMesh

from opengl_towns.heroes.doorcontrol import DoorControl


def _leaf():
    return PBRMesh(positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], normals=[[0, 0, 1]] * 3, indices=[0, 1, 2])


def _scene(opened=False):
    interior = SceneNode(mesh=_leaf(), name='interior')
    view = SceneNode(name='view', zone=ZoneNode('view', zone_box((2, 2, 2)), shows=(interior,)))
    writer = GLTFWriter()
    writer.add_node(SceneNode(name='hall', children=[
        interior, SceneNode(name='door-closed', visible=not opened, children=[SceneNode(mesh=_leaf(), name='leaf')]),
        SceneNode(name='door-open', visible=opened, children=[view])]))
    return loader.load_gltf(writer.to_glb(), base_url='http://example/hall.glb')


class TestDoorControl:
    def test_a_building_written_shut_reads_as_shut(self):
        assert not DoorControl(_scene(False)).is_open

    def test_a_building_written_open_reads_as_open(self):
        assert DoorControl(_scene(True)).is_open

    def test_opening_shows_the_open_door_and_hides_the_shut_one(self):
        scene = _scene(False)
        control = DoorControl(scene)
        control.open()
        names = {name: scene.node_transforms[i] for i, name in scene.node_names.items()}
        assert names['door-open'].visible and not names['door-closed'].visible

    def test_shutting_reverses_it(self):
        control = DoorControl(_scene(True))
        control.close()
        assert not control.is_open

    def test_toggle_answers_the_new_state(self):
        control = DoorControl(_scene(False))
        assert control.toggle() is True and control.toggle() is False

    def test_a_scene_without_the_nodes_is_refused_with_their_names(self):
        writer = GLTFWriter()
        writer.add_node(SceneNode(mesh=_leaf(), name='wall'))
        scene = loader.load_gltf(writer.to_glb(), base_url='http://example/w.glb')
        with pytest.raises(KeyError, match='door-open'):
            DoorControl(scene)
