"""Stored models: levels of detail kept as one glTF binary each.

A model file is a standard ``.glb``: one root node named for the model whose mesh is the finest level, and the coarser levels as its
``MSFT_lod`` alternatives with ``MSFT_screencoverage`` on the root, so a glTF viewer or Blender opens it and an engine that reads
``MSFT_lod`` switches levels itself. A level that wears a skin has texture coordinates, and the skin is a JPEG embedded in the file as the
base-colour texture of the finest level's material. A level that carries its colour in the vertices has ``COLOR_0`` and a plain material.

:func:`read_model` needs numpy and the standard library only. :func:`write_model` writes with the engine's glTF writer, which is the
``engine`` extra, and is for the tools that make the models.
"""
from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ['Level', 'ModelFile', 'read_model', 'write_model']

_GLB_MAGIC = b'glTF'
_JSON_CHUNK, _BIN_CHUNK = 0x4E4F534A, 0x004E4942
_DTYPES = {5120: '<i1', 5121: '<u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
_WIDTHS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


@dataclass(frozen=True)
class Level:
    """One level of detail: ``uvs`` into the skin, or ``colours`` (linear RGB) at the vertices; ``triangles`` is ``(n, 3)`` vertex indices."""

    positions: np.ndarray
    normals: np.ndarray
    triangles: np.ndarray
    uvs: np.ndarray | None = None
    colours: np.ndarray | None = None


@dataclass(frozen=True)
class ModelFile:
    """What a model file holds: its name, its levels finest first, and the encoded image the finest level wears, or None."""

    name: str
    levels: tuple[Level, ...]
    skin: bytes | None = None


# ---- reading ---------------------------------------------------------------------------------------------------------------------------

def _chunks(data: bytes) -> tuple[dict[str, Any], bytes]:
    """The JSON document and the binary chunk of a ``.glb``."""
    if len(data) < 20 or data[:4] != _GLB_MAGIC:
        raise ValueError('not a glb file: it does not begin with the glTF header')
    version, total = struct.unpack_from('<II', data, 4)
    if version != 2:
        raise ValueError('glb version %d is not read, only 2' % version)
    document: dict[str, Any] | None = None
    blob = b''
    offset = 12
    while offset + 8 <= min(total, len(data)):
        length, kind = struct.unpack_from('<II', data, offset)
        body = data[offset + 8:offset + 8 + length]
        if kind == _JSON_CHUNK:
            document = json.loads(body)
        elif kind == _BIN_CHUNK:
            blob = body
        offset += 8 + length
    if document is None:
        raise ValueError('glb file has no JSON chunk')
    return document, blob


def _view(document: dict[str, Any], blob: bytes, index: int) -> bytes:
    view = document['bufferViews'][index]
    if view.get('buffer', 0) != 0 or 'uri' in document['buffers'][0]:
        raise ValueError('only the binary chunk of a glb is read; buffer %s is elsewhere' % view.get('buffer', 0))
    start = view.get('byteOffset', 0)
    return blob[start:start + view['byteLength']]


def _accessor(document: dict[str, Any], blob: bytes, index: int) -> np.ndarray:
    """The accessor ``index`` as an array of shape ``(count, width)``, normalised integers kept as stored."""
    accessor = document['accessors'][index]
    if 'sparse' in accessor:
        raise ValueError('sparse accessors are not read')
    dtype = np.dtype(_DTYPES[accessor['componentType']])
    width = _WIDTHS[accessor['type']]
    count = accessor['count']
    view = document['bufferViews'][accessor['bufferView']]
    stride = view.get('byteStride', 0)
    raw = _view(document, blob, accessor['bufferView'])
    start = accessor.get('byteOffset', 0)
    if stride and stride != dtype.itemsize * width:
        rows = np.ndarray((count, width), dtype, raw, start, (stride, dtype.itemsize))
        return np.array(rows).astype(dtype.newbyteorder('='))
    return np.frombuffer(raw, dtype, count * width, start).reshape(count, width).astype(dtype.newbyteorder('='))


def _level(document: dict[str, Any], blob: bytes, node: dict[str, Any]) -> Level:
    primitive = document['meshes'][node['mesh']]['primitives'][0]
    attributes = primitive['attributes']
    triangles = _accessor(document, blob, primitive['indices']).reshape(-1, 3).astype('<u4')
    colours = _accessor(document, blob, attributes['COLOR_0'])[:, :3] if 'COLOR_0' in attributes else None
    return Level(_accessor(document, blob, attributes['POSITION']), _accessor(document, blob, attributes['NORMAL']), triangles,
                 _accessor(document, blob, attributes['TEXCOORD_0']) if 'TEXCOORD_0' in attributes else None,
                 None if colours is None else np.ascontiguousarray(colours))


def _skin(document: dict[str, Any], blob: bytes, node: dict[str, Any]) -> bytes | None:
    """The image the finest level's material wears as its base colour, if it has one."""
    primitive = document['meshes'][node['mesh']]['primitives'][0]
    material = document['materials'][primitive['material']] if 'material' in primitive else {}
    texture = material.get('pbrMetallicRoughness', {}).get('baseColorTexture')
    if texture is None:
        return None
    image = document['images'][document['textures'][texture['index']]['source']]
    return _view(document, blob, image['bufferView'])


def read_model(data: bytes) -> ModelFile:
    """The model in the ``.glb`` bytes ``data``.

    The first root node of the scene that has a mesh is the finest level and the ``MSFT_lod`` alternatives it names are the coarser
    ones, in the order the file lists them. Raises :class:`ValueError` for bytes that are not a glb or hold no mesh.
    """
    document, blob = _chunks(data)
    nodes = document.get('nodes', [])
    roots = [nodes[i] for i in document.get('scenes', [{}])[document.get('scene', 0)].get('nodes', [])]
    root = next((node for node in roots if 'mesh' in node), None)
    if root is None:
        raise ValueError('glb file has no mesh in its scene')
    alternatives = [nodes[i] for i in root.get('extensions', {}).get('MSFT_lod', {}).get('ids', [])]
    levels = tuple(_level(document, blob, node) for node in [root, *alternatives])
    return ModelFile(root.get('name', ''), levels, _skin(document, blob, root))


# ---- writing ---------------------------------------------------------------------------------------------------------------------------

def write_model(path: str | Path, name: str, levels: Sequence[Level], *, skin: bytes | None = None, roughness: float = 0.7,
                alpha: float = 1.0, emissive: tuple[float, float, float] = (0.0, 0.0, 0.0), tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
                coverage: Sequence[float] | None = None) -> bytes:
    """Write ``levels`` as the model ``name`` in the glb ``path``; returns the bytes.

    ``skin`` is an encoded image (JPEG or PNG) that the levels with texture coordinates wear as the base colour of their material;
    ``roughness``, ``alpha``, ``emissive`` and ``tint`` describe that material, and also the plain one of a level that has neither a
    skin nor vertex colours. A level with vertex colours is drawn in a material of its own, white and rough at 0.7, so that every coarse
    level of every model is one material. ``coverage`` is ``MSFT_screencoverage``, one figure for each level, decreasing; it defaults
    to 0.12 for the finest level, a third of the figure before for each level after it, and 0 for the last.
    """
    from OpenGLContext.loaders.gltf.writer import EncodedImage, SceneNode, write_glb
    from OpenGLContext.scenegraph.appearance import Appearance
    from OpenGLContext.scenegraph.pbrmesh import PBRMesh
    from OpenGLContext.scenegraph.physicalmaterial import PhysicalMaterial

    def appearance(**settings: Any) -> Appearance:
        extra: dict[str, Any] = {}
        if alpha < 1.0:
            extra['alphaMode'] = 'BLEND'
            settings['transparency'] = 1.0 - alpha
        return Appearance(material=PhysicalMaterial(**settings), **extra)

    mime = 'image/png' if skin is not None and skin[:4] == b'\x89PNG' else 'image/jpeg'
    worn = appearance(baseColor=tint, metallic=0.0, roughness=roughness, emissiveColor=emissive,
                      **({} if skin is None else {'baseTexture': EncodedImage(skin, mime_type=mime)}))
    plain = appearance(baseColor=tint, metallic=0.0, roughness=roughness, emissiveColor=emissive)
    far = Appearance(material=PhysicalMaterial(baseColor=(1.0, 1.0, 1.0), metallic=0.0, roughness=0.7))

    def node(level: Level, label: str) -> SceneNode:
        if level.colours is not None:
            dress = far
        else:
            dress = worn if level.uvs is not None and skin is not None else plain
        mesh = PBRMesh(positions=level.positions, normals=level.normals, texcoords=level.uvs, colors=level.colours,
                       indices=np.asarray(level.triangles, dtype='u4').reshape(-1), solid=alpha >= 1.0, appearance=dress)
        return SceneNode(mesh=[mesh], name=label)

    nodes = [node(level, '%s-L%d' % (name, k)) for k, level in enumerate(levels)]
    figures = list(coverage if coverage is not None else [0.12 / 3 ** k for k in range(len(nodes) - 1)] + [0.0])
    root = SceneNode(mesh=nodes[0].mesh, name=name, lod=nodes[1:], lod_coverage=figures if len(nodes) > 1 else None)
    return write_glb([root], path=str(path))
