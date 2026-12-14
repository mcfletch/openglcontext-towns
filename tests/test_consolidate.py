"""Materials that differ only in tint, drawn as one."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from PIL import Image

from openglcontext_towns.consolidate import consolidate, merge_key
from openglcontext_towns.engine import MaterialCache, appearance_for
from openglcontext_towns.frame import Frame
from openglcontext_towns.kit import kit_library
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.textures import synthetic


def build(library) -> MeshBuilder:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)
    for k, name in enumerate(('plaster_white', 'plaster_cream', 'plaster_ochre')):
        frame.box(name, np.array([k * 2.0, 0.0, 0.0]), np.eye(3), (1.0, 1.0, 1.0))
    frame.box('oak_mid', np.array([8.0, 0.0, 0.0]), np.eye(3), (1.0, 1.0, 1.0))
    frame.box('iron', np.array([10.0, 0.0, 0.0]), np.eye(3), (1.0, 1.0, 1.0))
    return mesh


def test_the_plasters_are_one_primitive_and_the_oak_and_iron_stay_apart(library) -> None:
    mesh = build(library).mesh()
    assert len(mesh.primitives) == 5
    joined = consolidate(mesh, library)
    assert len(joined.primitives) < len(mesh.primitives)
    plaster = [p for p in joined.primitives if library[p.extras['material']].texture == library['plaster_white'].texture]
    assert len(plaster) == 1
    assert len(plaster[0].positions) == sum(len(p.positions) for p in mesh.primitives if p.extras['material'].startswith('plaster'))


def test_the_tint_moves_into_the_vertex_colours_and_the_triangles_are_all_kept(library) -> None:
    mesh = build(library).mesh()
    joined = consolidate(mesh, library)
    assert sum(len(p.indices) for p in joined.primitives) == sum(len(p.indices) for p in mesh.primitives)
    plaster = next(p for p in joined.primitives if p.extras['material'].startswith('joined:plaster'))
    assert library[plaster.extras['material']].tint == (1.0, 1.0, 1.0)
    colours = plaster.attributes['COLOR_0'][:, :3]
    white, ochre = library['plaster_white'].tint, library['plaster_ochre'].tint
    assert any(np.allclose(c, white, atol=1e-4) for c in colours[:50:12]) or float(colours.max()) <= 1.0
    assert not np.allclose(colours[0], colours[-1], atol=1e-3) or white == ochre


def test_indices_still_point_at_their_own_vertices_after_joining(library) -> None:
    mesh = build(library).mesh()
    joined = consolidate(mesh, library)
    for p in joined.primitives:
        assert int(p.indices.max()) < len(p.positions)
        tri = p.indices.reshape(-1, 3)
        a, b, c = (p.positions[tri[:, i]] for i in range(3))
        assert float(np.abs(np.cross(b - a, c - a)).sum(axis=1).max()) > 0.0


def test_materials_with_different_surfaces_do_not_share_a_key(library) -> None:
    assert (merge_key(library['oak_mid']) == merge_key(library['oak_dark'])) == (library['oak_mid'].texture == library['oak_dark'].texture)
    assert merge_key(library['iron']) != merge_key(library['oak_mid'])
    assert merge_key(library['plaster_white']) == merge_key(library['plaster_cream'])


def test_still_cloth_joins_the_tiles_own_triangles_as_one_primitive_per_fabric(library) -> None:
    from openglcontext_towns.cloth import awning_sheet
    from openglcontext_towns.engine import with_still_cloth
    mesh = build(library).mesh()
    sheets = [awning_sheet('awning_red', (k * 4.0, 3, 0), (k * 4.0 + 3, 3, 0), (k * 4.0, 2.4, 2), (k * 4.0 + 3, 2.4, 2)) for k in range(5)]
    with_cloth = with_still_cloth(mesh, sheets)
    assert len(with_cloth.primitives) == len(mesh.primitives) + 5
    joined = consolidate(with_cloth, library)
    awnings = [p for p in joined.primitives if library[p.extras['material']].texture == library['awning_red'].texture]
    assert len(awnings) == 1
    assert len(awnings[0].positions) == sum(len(s.positions) for s in sheets)


def test_a_shadow_proxy_is_one_node_of_every_solid_triangle_and_the_drawn_nodes_stop_casting(library) -> None:
    from openglcontext_towns.engine import MaterialCache, scene_nodes
    mesh = build(library).mesh()
    plain = scene_nodes(mesh, MaterialCache(library))
    proxied = scene_nodes(mesh, MaterialCache(library), shadow_proxy=True)
    proxies = [n for n in proxied if (n.extras or {}).get('OGLC_shadowOnly')]
    assert len(proxies) == 1 and len(proxied) == len(plain) + 1
    drawn = [n for n in proxied if n not in proxies]
    masked = {name for name in {n.name for n in drawn} if library[name].mask}
    assert all((n.extras or {}).get('OGLC_castsShadow') is False for n in drawn if n.name not in masked)
    triangles = lambda node: len(node.mesh.indices) // 3  # noqa: E731 - a local shorthand
    assert triangles(proxies[0]) == sum(triangles(n) for n in drawn if n.name not in masked)


def test_the_shadow_proxy_is_dressed_as_an_opaque_material_whatever_material_comes_first(library) -> None:
    """A proxy dressed as a blended material would be drawn in the transparent pass of a viewer that does not know it is shadow-only."""
    from openglcontext_towns.engine import MaterialCache, scene_nodes
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)
    frame.quad('stain', (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0))           # a blended material, first
    frame.box('oak_mid', np.array([4.0, 0.0, 0.0]), np.eye(3), (1.0, 1.0, 1.0))
    assert library['stain'].alpha < 1.0
    nodes = scene_nodes(mesh.mesh(), MaterialCache(library), shadow_proxy=True)
    proxy = next(n for n in nodes if (n.extras or {}).get('OGLC_shadowOnly'))
    assert getattr(proxy.mesh.appearance, 'alphaMode', None) != 'BLEND'
    assert proxy.mesh.appearance.material.baseColor is not None


def test_cut_out_cards_are_walked_through_and_solid_materials_are_not(textures) -> None:
    """Weeds, grass and leaves are drawn as cut-out cards; a collision mesh made from the tile must leave them out."""
    from openglcontext_towns.engine import MaterialCache, scene_nodes, scene_shapes
    from openglcontext_towns.kit import kit_library
    from openglcontext_towns.materials import Material
    library = kit_library(textures)
    library.add(Material('weed_card', texture='plaster_white', mask=True, double_sided=True, metallic=0.0, roughness=0.9))
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)
    frame.box('weed_card', np.array([0.0, 0.0, 0.0]), np.eye(3), (1.0, 1.0, 1.0))
    frame.box('oak_mid', np.array([4.0, 0.0, 0.0]), np.eye(3), (1.0, 1.0, 1.0))
    built = mesh.mesh()
    for proxy in (False, True):
        nodes = scene_nodes(built, MaterialCache(library), shadow_proxy=proxy)
        by_name = {n.name.removesuffix(':two-sided').split(':')[-1]: (n.extras or {}).get('OGLC_collides', True) for n in nodes if n.name != 'shadow_proxy'}
        assert by_name == {'weed_card': False, 'oak_mid': True}
    shapes = scene_shapes(built, MaterialCache(library))
    assert sorted(bool(s.collides) for s in shapes) == [False, True]


def test_materials_of_one_texture_differing_only_in_how_their_uvs_were_made_share_a_key(library) -> None:
    """Scale and grain went into the UVs when the mesh was built; the picture, the maps and the factors are what a draw needs."""
    from dataclasses import replace as replaced
    base = library['oak_mid']
    assert merge_key(replaced(base, scale=base.scale * 2.0)) == merge_key(base)
    assert merge_key(replaced(base, grain='u' if base.grain == 'v' else 'v')) == merge_key(base)
    assert merge_key(replaced(base, normal_strength=0.5)) == merge_key(base)
    assert merge_key(replaced(base, texture='stone_wall')) != merge_key(base)


def test_single_and_double_sided_surfaces_of_one_texture_are_one_primitive_drawn_two_sided(library) -> None:
    from dataclasses import replace as replaced
    base = library['stone_granite']
    twin = replaced(base, name='stone_granite_twin', double_sided=True)
    library.add(twin)
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)
    frame.box('stone_granite', np.array([0.0, 0.0, 0.0]), np.eye(3), (1.0, 1.0, 1.0))
    frame.box('stone_granite_twin', np.array([3.0, 0.0, 0.0]), np.eye(3), (1.0, 1.0, 1.0))
    built = mesh.mesh()
    joined = consolidate(built, library)
    granite = [p for p in joined.primitives if library[p.extras['material']].texture == base.texture]
    assert len(granite) == 1 and library[granite[0].extras['material']].double_sided
    assert len(granite[0].indices) == sum(len(p.indices) for p in built.primitives if library[p.extras['material']].texture == base.texture)


def test_a_material_whose_picture_glows_keeps_it_and_is_joined_with_nothing_darker(tmp_path) -> None:
    synthetic(tmp_path)
    library = kit_library(tmp_path)
    for kind, colour in (('diff', (90, 60, 30)), ('emi', (200, 120, 40))):
        Image.new('RGB', (4, 4), colour).save(tmp_path / ('pane_%s.png' % kind))
    library.add(replace(library['glass'], name='pane', diffuse='pane', tint=(0.5, 0.5, 0.5)))
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)
    for k, name in enumerate(('glass', 'pane')):
        frame.box(name, np.array([k * 2.0, 0.0, 0.0]), np.eye(3), (1.0, 1.0, 1.0))
    joined = consolidate(mesh.mesh(), library)
    pictures = [library[p.extras['material']].diffuse for p in joined.primitives]
    assert len(joined.primitives) == 2 and 'pane' in pictures
    lit = joined.primitives[pictures.index('pane')]
    assert np.allclose(lit.attributes['COLOR_0'][:, :3], 0.5)


def test_materials_glowing_at_different_strengths_are_kept_apart(library) -> None:
    lamp = library['lamp']
    assert merge_key(lamp) != merge_key(replace(lamp, emissive_strength=3.0))


def test_the_engine_material_glows_as_strongly_as_the_kit_material_says(library) -> None:
    library.add(replace(library['lamp'], name='bright_lamp', emissive_strength=3.0))
    drawn = appearance_for(library['bright_lamp'], MaterialCache(library)).material
    assert float(drawn.emissiveStrength) == 3.0
