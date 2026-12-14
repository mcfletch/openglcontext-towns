"""The drape control draws and gathers a window's drapes in a loaded scene by the node names the workshop layout gives them."""
from OpenGLContext.loaders.gltf import loader
from OpenGLContext.loaders.gltf.writer import GLTFWriter, SceneNode
from OpenGLContext.scenegraph.pbrmesh import PBRMesh

from openglcontext_towns.heroes.shop.drapecontrol import DrapeControl, drape_controls
from openglcontext_towns.heroes.shop.plan import ShopPlan
from openglcontext_towns.heroes.shop.workshop_layout import workshop_layout


def _cloth():
    return PBRMesh(positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], normals=[[0, 0, 1]] * 3, indices=[0, 1, 2])


def _scene(windows, drawn=()):
    writer = GLTFWriter()
    nodes = [SceneNode(mesh=_cloth(), name='wall')]
    for window in windows:
        for state in ('drawn', 'open'):
            shown = (state == 'drawn') == (window in drawn)
            nodes.append(SceneNode(name='drape-%s-%s' % (window, state), visible=shown, children=[SceneNode(mesh=_cloth(), name='%s-%s-cloth' % (window, state))]))
    writer.add_node(SceneNode(name='workshop', children=nodes))
    return loader.load_gltf(writer.to_glb(), base_url='http://example/workshop.glb')


def _visible(scene, name):
    return next(scene.node_transforms[i].visible for i, n in scene.node_names.items() if n == name)


class TestDrapeControl:
    def test_a_drape_written_gathered_reads_as_gathered(self):
        control = DrapeControl.for_window(_scene(['rear-window']), 'rear-window')
        assert not control.is_drawn and control.is_open

    def test_drawing_shows_the_drawn_cloth_and_hides_the_gathered_one(self):
        scene = _scene(['rear-window'])
        DrapeControl.for_window(scene, 'rear-window').draw()
        assert _visible(scene, 'drape-rear-window-drawn') and not _visible(scene, 'drape-rear-window-open')

    def test_gathering_reverses_it(self):
        scene = _scene(['workshop-window-1'], drawn=['workshop-window-1'])
        control = DrapeControl.for_window(scene, 'workshop-window-1')
        assert control.is_drawn
        control.gather()
        assert control.is_open and _visible(scene, 'drape-workshop-window-1-open')

    def test_toggle_answers_whether_it_is_now_open(self):
        control = DrapeControl.for_window(_scene(['rear-window']), 'rear-window')
        assert control.toggle() is False and control.toggle() is True

    def test_every_window_with_both_nodes_has_a_control_and_the_windows_are_independent(self):
        scene = _scene(['a', 'b', 'c'], drawn=['b'])
        controls = drape_controls(scene)
        assert sorted(controls) == ['a', 'b', 'c']
        controls['a'].draw()
        assert controls['a'].is_drawn and controls['b'].is_drawn and controls['c'].is_open

    def test_a_window_with_one_node_has_no_control(self):
        writer = GLTFWriter()
        writer.add_node(SceneNode(name='drape-x-open', children=[SceneNode(mesh=_cloth(), name='cloth')]))
        scene = loader.load_gltf(writer.to_glb(), base_url='http://example/x.glb')
        assert drape_controls(scene) == {}


def test_the_layouts_drape_nodes_are_the_names_the_control_looks_for():
    plan = ShopPlan()
    names = {p.node for p in workshop_layout(plan) if p.window}
    for window in plan.windows(1):
        assert {'drape-%s-open' % window.name, 'drape-%s-drawn' % window.name} <= names
