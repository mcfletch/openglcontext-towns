"""Stored models: levels of detail written as one glTF binary and read back without the engine."""
from __future__ import annotations

import json
import struct
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from openglcontext_towns.glbmodel import Level, read_model, write_model


def jpeg(size: int = 16) -> bytes:
    pixels = np.random.default_rng(5).integers(0, 255, (size, size, 3), dtype=np.uint8)
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format='JPEG', quality=90)
    return buffer.getvalue()


def grid(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``count`` triangles over a strip of vertices: positions and the triangles that index them."""
    rng = np.random.default_rng(seed)
    positions = rng.random((count + 2, 3)).astype('f4')
    triangles = np.array([[k, k + 1, k + 2] for k in range(count)], dtype='u4')
    return positions, triangles


def level(count: int, seed: int, *, uvs: bool = False, colours: bool = False) -> Level:
    positions, triangles = grid(count, seed)
    rng = np.random.default_rng(seed + 100)
    normals = rng.random(positions.shape).astype('f4')
    return Level(positions, normals, triangles, rng.random((len(positions), 2)).astype('f4') if uvs else None,
                 rng.random(positions.shape).astype('f4') if colours else None)


def document(data: bytes) -> dict:
    length = struct.unpack('<I', data[12:16])[0]
    return json.loads(data[20:20 + length])


@pytest.fixture()
def skinned() -> tuple[list[Level], bytes]:
    return [level(40, 1, uvs=True), level(10, 2, colours=True), level(3, 3, colours=True)], jpeg()


class TestRoundTrip:
    def test_every_level_comes_back_array_for_array(self, skinned, tmp_path):
        levels, skin = skinned
        data = write_model(tmp_path / 'thing.glb', 'thing', levels, skin=skin)
        model = read_model(data)
        assert len(model.levels) == 3
        for wrote, read in zip(levels, model.levels):
            for field in ('positions', 'normals', 'triangles', 'uvs', 'colours'):
                before, after = getattr(wrote, field), getattr(read, field)
                if before is None:
                    assert after is None, field
                else:
                    assert after is not None and np.array_equal(before, after), field
                    assert after.dtype == before.dtype, field

    def test_the_file_written_is_the_bytes_returned(self, skinned, tmp_path):
        levels, skin = skinned
        data = write_model(tmp_path / 'thing.glb', 'thing', levels, skin=skin)
        assert (tmp_path / 'thing.glb').read_bytes() == data

    def test_the_skin_comes_back_byte_for_byte(self, skinned, tmp_path):
        levels, skin = skinned
        assert read_model(write_model(tmp_path / 'thing.glb', 'thing', levels, skin=skin)).skin == skin

    def test_a_model_with_no_skin_reads_none(self, tmp_path):
        levels = [level(30, 4), level(8, 5)]
        model = read_model(write_model(tmp_path / 'plain.glb', 'plain', levels))
        assert model.skin is None and len(model.levels) == 2
        assert all(read.uvs is None and read.colours is None for read in model.levels)

    def test_a_single_level_is_a_model_of_one_level(self, tmp_path):
        model = read_model(write_model(tmp_path / 'one.glb', 'one', [level(12, 6)]))
        assert len(model.levels) == 1 and len(model.levels[0].triangles) == 12

    def test_the_name_is_the_one_written(self, skinned, tmp_path):
        levels, skin = skinned
        assert read_model(write_model(tmp_path / 'thing.glb', 'thing', levels, skin=skin)).name == 'thing'


class TestTheFile:
    def test_it_is_one_node_whose_coarser_levels_are_msft_lod_alternatives(self, skinned, tmp_path):
        levels, skin = skinned
        doc = document(write_model(tmp_path / 'thing.glb', 'thing', levels, skin=skin))
        assert 'MSFT_lod' in doc['extensionsUsed']
        roots = [doc['nodes'][i] for i in doc['scenes'][0]['nodes']]
        assert [n['name'] for n in roots] == ['thing']
        ids = roots[0]['extensions']['MSFT_lod']['ids']
        assert len(ids) == 2 and all('mesh' in doc['nodes'][i] for i in ids)
        coverage = roots[0]['extras']['MSFT_screencoverage']
        assert len(coverage) == 3 and coverage == sorted(coverage, reverse=True)

    def test_the_skin_is_embedded_once_as_the_finest_level_s_base_colour(self, skinned, tmp_path):
        levels, skin = skinned
        doc = document(write_model(tmp_path / 'thing.glb', 'thing', levels, skin=skin))
        assert len(doc['images']) == 1 and doc['images'][0]['mimeType'] == 'image/jpeg' and 'bufferView' in doc['images'][0]
        textured = [m for m in doc['materials'] if 'baseColorTexture' in m['pbrMetallicRoughness']]
        assert len(textured) == 1
        fine = doc['meshes'][doc['nodes'][doc['scenes'][0]['nodes'][0]]['mesh']]
        assert doc['materials'][fine['primitives'][0]['material']] is textured[0]
        assert 'COLOR_0' not in fine['primitives'][0]['attributes']
        assert 'TEXCOORD_0' in fine['primitives'][0]['attributes']

    def test_the_coarser_levels_share_one_material_and_carry_vertex_colours(self, skinned, tmp_path):
        levels, skin = skinned
        doc = document(write_model(tmp_path / 'thing.glb', 'thing', levels, skin=skin))
        root = doc['nodes'][doc['scenes'][0]['nodes'][0]]
        far = [doc['meshes'][doc['nodes'][i]['mesh']]['primitives'][0] for i in root['extensions']['MSFT_lod']['ids']]
        assert len({p['material'] for p in far}) == 1
        assert all('COLOR_0' in p['attributes'] and 'TEXCOORD_0' not in p['attributes'] for p in far)

    def test_the_look_of_the_skin_is_the_material_s(self, skinned, tmp_path):
        levels, skin = skinned
        doc = document(write_model(tmp_path / 'thing.glb', 'thing', levels, skin=skin, roughness=0.42))
        textured = next(m for m in doc['materials'] if 'baseColorTexture' in m['pbrMetallicRoughness'])
        assert textured['pbrMetallicRoughness']['roughnessFactor'] == pytest.approx(0.42)
        assert textured['pbrMetallicRoughness']['metallicFactor'] == 0.0

    def test_pygltflib_reads_it(self, skinned, tmp_path):
        pygltflib = pytest.importorskip('pygltflib')
        levels, skin = skinned
        write_model(tmp_path / 'thing.glb', 'thing', levels, skin=skin)
        loaded = pygltflib.GLTF2().load(str(tmp_path / 'thing.glb'))
        assert len(loaded.meshes) == 3 and len(loaded.images) == 1


class TestReadingWhatIsNotAModel:
    def test_bytes_that_are_not_a_glb_are_refused(self):
        with pytest.raises(ValueError, match='glb'):
            read_model(b'PK\x03\x04 not a model')

    def test_a_glb_with_no_mesh_is_refused(self):
        body = json.dumps({'asset': {'version': '2.0'}, 'scenes': [{'nodes': []}], 'scene': 0}).encode()
        body += b' ' * (-len(body) % 4)
        data = struct.pack('<4sII', b'glTF', 2, 20 + len(body)) + struct.pack('<II', len(body), 0x4E4F534A) + body
        with pytest.raises(ValueError, match='mesh'):
            read_model(data)
