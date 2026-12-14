"""A kit material's alpha reaches the engine's material, so glass and stain are drawn translucent and not opaque."""
import json
import struct

import pytest
from OpenGLContext.loaders.gltf.writer import SceneNode, write_glb

from openglcontext_towns.engine import MaterialCache, appearance_for, scene_nodes
from openglcontext_towns.meshbuilder import MeshBuilder


def test_a_blended_material_carries_its_transparency(library):
    appearance = appearance_for(library['glass'] if library['glass'].alpha < 1.0 else library['stain'], MaterialCache(library))
    assert appearance.alphaMode == 'BLEND'
    assert float(appearance.material.transparency) == pytest.approx(1.0 - (library['glass'].alpha if library['glass'].alpha < 1.0 else library['stain'].alpha))


def test_an_opaque_material_has_no_transparency(library):
    appearance = appearance_for(library['oak_dark'], MaterialCache(library))
    assert float(appearance.material.transparency) == 0.0 and appearance.alphaMode != 'BLEND'


def test_a_cut_out_material_is_masked_and_not_translucent(library):
    name = next(n for n in library._materials if library[n].mask)
    appearance = appearance_for(library[name], MaterialCache(library))
    assert appearance.alphaMode == 'MASK' and float(appearance.material.transparency) == 0.0


def test_the_written_material_has_the_alpha_in_its_base_colour(library):
    from openglcontext_towns.materials import Material
    library.add(Material('test_pane', tint=(0.6, 0.7, 0.8), alpha=0.3, double_sided=True))
    mesh = MeshBuilder({n: library[n] for n in library._materials})
    mesh.quad('test_pane', (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))
    nodes = [SceneNode(mesh=n.mesh, name='pane') for n in scene_nodes(mesh.mesh('pane'), MaterialCache(library))]
    data = write_glb(nodes)
    document = json.loads(data[20:20 + struct.unpack('<I', data[12:16])[0]])
    factors = [m['pbrMetallicRoughness']['baseColorFactor'] for m in document['materials']]
    assert any(f[3] == pytest.approx(0.3) for f in factors)
    assert any(m.get('alphaMode') == 'BLEND' for m in document['materials'])
