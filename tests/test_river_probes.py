"""A baked town's river reflects probes captured from the baked world; the files and documents that carry them, with no GL."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pygltflib
import pytest
from OpenGLContext.loaders.gltf.writer import SceneNode, write_glb

from openglcontext_towns.probes import EYE_RISE, MARGIN, retarget, river_stretches, write_probed_apron


def _apron(tmp_path: Path, stretches: int = 2) -> Path:
    """An apron holding ``stretches`` river sheets, each at its own place along x."""
    from OpenGLContext.scenegraph.appearance import Appearance
    from OpenGLContext.scenegraph.pbrmesh import PBRMesh
    from OpenGLContext.scenegraph.physicalmaterial import PhysicalMaterial
    nodes = []
    for k in range(stretches):
        x = 100.0 * k
        material = PhysicalMaterial(baseColor=(0.01, 0.04, 0.06))
        material.hook = {'kind': 'water', 'material': 'engine', 'reflect': True, 'reflectionRange': 150.0}
        mesh = PBRMesh(
            positions=np.array([(x, -0.4, 10), (x + 100, -0.4, 10), (x + 100, -0.4, 30), (x, -0.4, 30)], 'f'),
            normals=np.array([(0, 1, 0)] * 4, 'f'), indices=np.array([0, 1, 2, 0, 2, 3], np.uint32),
            appearance=Appearance(material=material))
        nodes.append(SceneNode(mesh=mesh, name='river-%d' % k))
    path = tmp_path / 'apron.glb'
    path.write_bytes(write_glb(nodes))
    return path


def test_each_river_node_is_a_stretch_with_its_bounds(tmp_path):
    found = river_stretches(_apron(tmp_path, 2))
    assert [stretch.name for stretch in found] == ['river-0', 'river-1']
    assert found[1].low == pytest.approx((100.0, -0.4, 10.0))
    assert found[1].high == pytest.approx((200.0, -0.4, 30.0))


def test_a_stretch_is_captured_from_a_point_of_its_water_a_little_above_it(tmp_path):
    stretch = river_stretches(_apron(tmp_path, 1))[0]
    x, y, z = stretch.eye
    assert y == pytest.approx(-0.4 + EYE_RISE, abs=1e-5)
    assert stretch.low[0] <= x <= stretch.high[0] and stretch.low[2] <= z <= stretch.high[2]


def test_the_box_a_probe_is_read_through_holds_the_stretch_and_its_margin(tmp_path):
    stretch = river_stretches(_apron(tmp_path, 1))[0]
    extent = stretch.extent(MARGIN)
    for axis in (0, 2):
        assert stretch.eye[axis] - extent[axis] <= stretch.low[axis] - MARGIN[0] + 1e-6
        assert stretch.eye[axis] + extent[axis] >= stretch.high[axis] + MARGIN[0] - 1e-6
    assert extent[1] == pytest.approx(MARGIN[1])


def test_a_stretch_given_a_probe_names_it_in_its_water_tag(tmp_path):
    apron = _apron(tmp_path, 2)
    target = tmp_path / 'apron-night.glb'
    write_probed_apron(apron, target, {'river-1': 'river-1-night.hdr'}, MARGIN)
    document = pygltflib.GLTF2().load_binary(str(target))
    tags = {material.extensions['OGLC_hook'].get('reflectionProbe') for material in document.materials
            if 'OGLC_hook' in (material.extensions or {})}
    assert tags == {None, 'river-1-night.hdr'}
    one = next(m for m in document.materials if (m.extensions or {}).get('OGLC_hook', {}).get('reflectionProbe'))
    tag = one.extensions['OGLC_hook']
    assert tag['reflectionProbeCentre'] == pytest.approx(list(river_stretches(apron)[1].eye))
    assert len(tag['reflectionProbeExtent']) == 3
    assert tag['kind'] == 'water' and tag['reflectionRange'] == 150.0


def test_the_apron_the_probes_were_taken_for_is_not_changed(tmp_path):
    apron = _apron(tmp_path)
    before = apron.read_bytes()
    write_probed_apron(apron, tmp_path / 'other.glb', {'river-0': 'a.hdr'}, MARGIN)
    assert apron.read_bytes() == before


def test_a_tileset_is_pointed_at_the_apron_of_its_mood():
    text = json.dumps({'root': {'children': [{'content': {'uri': 'tiles/apron.glb'}}, {'content': {'uri': 'tiles/0_0_full.glb'}}]}})
    moved = json.loads(retarget(text, 'tiles/apron.glb', 'tiles/apron-night.glb'))
    uris = [child['content']['uri'] for child in moved['root']['children']]
    assert uris == ['tiles/apron-night.glb', 'tiles/0_0_full.glb']


def test_a_tileset_that_does_not_name_the_apron_is_refused():
    with pytest.raises(ValueError, match='apron'):
        retarget(json.dumps({'root': {}}), 'tiles/apron.glb', 'tiles/apron-night.glb')




def test_the_command_describes_itself(capsys):
    from openglcontext_towns.bin.town import main
    with pytest.raises(SystemExit) as stopped:
        main(['river-probes', '--help'])
    assert stopped.value.code == 0
    assert '--margin' in capsys.readouterr().out
