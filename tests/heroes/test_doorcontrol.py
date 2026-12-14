"""The door's control sets the visibility of the two door nodes of a loaded scene."""
import pytest
from OpenGLContext.loaders.gltf import loader
from OpenGLContext.loaders.gltf.writer import GLTFWriter, SceneNode, ZoneNode, zone_box
from OpenGLContext.scenegraph.pbrmesh import PBRMesh

from openglcontext_towns.heroes.doorcontrol import DoorControl, secret_doors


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


def _hidden_scene(opened=()):
    writer = GLTFWriter()
    nodes = [SceneNode(mesh=_leaf(), name='hall')]
    for base in ('secret-family-door', 'secret-family-postern', 'secret-dormitory-door'):
        started = base.removeprefix('secret-') in opened
        nodes += [SceneNode(name=base + '-closed', visible=not started, children=[SceneNode(mesh=_leaf(), name=base + '-closed-leaf')]),
                  SceneNode(name=base + '-open', visible=started, children=[SceneNode(mesh=_leaf(), name=base + '-open-leaf')])]
    writer.add_node(SceneNode(name='hall', children=nodes))
    return loader.load_gltf(writer.to_glb(), base_url='http://example/hall.glb')


class TestHiddenDoors:
    def test_each_hidden_door_is_found_by_the_name_of_its_pair(self):
        doors = secret_doors(_hidden_scene())
        assert sorted(doors) == ['dormitory-door', 'family-door', 'family-postern']

    def test_a_hidden_door_starts_as_the_document_wrote_it(self):
        doors = secret_doors(_hidden_scene(opened=('family-postern',)))
        assert [doors[name].is_open for name in sorted(doors)] == [False, False, True]

    def test_opening_one_leaves_the_others_as_they_were(self):
        scene = _hidden_scene()
        doors = secret_doors(scene)
        doors['family-door'].open()
        assert doors['family-door'].is_open and not doors['family-postern'].is_open and not doors['dormitory-door'].is_open

    def test_named_builds_a_control_from_the_base_name(self):
        control = DoorControl.named(_hidden_scene(), 'secret-family-door')
        assert not control.is_open
        control.toggle()
        assert control.is_open

    def test_a_scene_with_no_hidden_doors_has_none(self):
        assert secret_doors(_scene()) == {}
