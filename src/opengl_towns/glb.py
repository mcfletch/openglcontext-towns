"""Write a MeshBuilder's triangles and materials as a self-contained binary glTF.

The writer is deliberately small and has no dependency on the engine, so the
layout code runs wherever NumPy does. Texture maps are embedded as the JPEG
bytes they were read as. Cameras and one directional light can be named, so a
viewer opens the document from a chosen viewpoint.
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

from opengl_towns.materials import Material, MaterialLibrary
from opengl_towns.meshbuilder import MeshBuilder, unit_vector

__all__ = ['Camera', 'Sun', 'write_glb', 'look_at_quaternion']

_FLOAT, _UINT, _USHORT = 5126, 5125, 5123
_ARRAY, _ELEMENT = 34962, 34963


@dataclass(frozen=True)
class Camera:
    name: str
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    fov_degrees: float = 55.0


@dataclass(frozen=True)
class Sun:
    """A directional light travelling along ``direction`` (from the sun toward the ground)."""

    direction: tuple[float, float, float] = (-0.45, -0.7, -0.55)
    color: tuple[float, float, float] = (1.0, 0.92, 0.78)
    lux: float = 3.5


def look_at_quaternion(eye: np.ndarray, target: np.ndarray, up: tuple[float, float, float] = (0, 1, 0)) -> list[float]:
    """The xyzw quaternion that turns a glTF camera (looking down -Z) toward ``target``."""
    forward = unit_vector(np.asarray(target, dtype='f8') - np.asarray(eye, dtype='f8'))
    right = unit_vector(np.cross(forward, up))
    true_up = np.cross(right, forward)
    matrix = np.stack([right, true_up, -forward], axis=1)
    trace = float(np.trace(matrix))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        quat = [(matrix[2, 1] - matrix[1, 2]) / s, (matrix[0, 2] - matrix[2, 0]) / s,
                (matrix[1, 0] - matrix[0, 1]) / s, 0.25 * s]
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        s = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2
        quat = [0.25 * s, (matrix[0, 1] + matrix[1, 0]) / s, (matrix[0, 2] + matrix[2, 0]) / s,
                (matrix[2, 1] - matrix[1, 2]) / s]
    elif matrix[1, 1] > matrix[2, 2]:
        s = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2
        quat = [(matrix[0, 1] + matrix[1, 0]) / s, 0.25 * s, (matrix[1, 2] + matrix[2, 1]) / s,
                (matrix[0, 2] - matrix[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2
        quat = [(matrix[0, 2] + matrix[2, 0]) / s, (matrix[1, 2] + matrix[2, 1]) / s, 0.25 * s,
                (matrix[1, 0] - matrix[0, 1]) / s]
    return [float(q) for q in quat]


class _Buffer:
    def __init__(self) -> None:
        self.blob = bytearray()
        self.views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []

    def view(self, data: bytes, target: int | None = None) -> int:
        while len(self.blob) % 4:
            self.blob.append(0)
        entry: dict[str, Any] = {'buffer': 0, 'byteOffset': len(self.blob), 'byteLength': len(data)}
        if target:
            entry['target'] = target
        self.blob.extend(data)
        self.views.append(entry)
        return len(self.views) - 1

    def accessor(self, array: np.ndarray, kind: str, component: int, target: int,
                 bounds: bool = False) -> int:
        entry: dict[str, Any] = {'bufferView': self.view(array.tobytes(), target),
                                 'componentType': component, 'count': int(len(array)), 'type': kind}
        if bounds:
            entry['min'] = [float(x) for x in array.min(axis=0)]
            entry['max'] = [float(x) for x in array.max(axis=0)]
        self.accessors.append(entry)
        return len(self.accessors) - 1


def write_glb(builder: MeshBuilder, library: MaterialLibrary, *, cameras: tuple[Camera, ...] = (),
              sun: Sun | None = Sun(), name: str = 'town') -> bytes:
    """The document as GLB bytes: one mesh, one primitive per material."""
    buffer = _Buffer()
    images: list[dict[str, Any]] = []
    image_index: dict[str, int] = {}
    textures: list[dict[str, Any]] = []
    texture_index: dict[str, int] = {}

    def texture(path_key: str, path: Any) -> int:
        if path_key in texture_index:
            return texture_index[path_key]
        if path_key not in image_index:
            images.append({'bufferView': buffer.view(path.read_bytes()), 'mimeType': 'image/jpeg'})
            image_index[path_key] = len(images) - 1
        textures.append({'sampler': 0, 'source': image_index[path_key]})
        texture_index[path_key] = len(textures) - 1
        return texture_index[path_key]

    materials_json: list[dict[str, Any]] = []
    primitives: list[dict[str, Any]] = []
    for material_name, chunk in builder.chunks.items():
        material: Material = library[material_name]
        arrays = chunk.arrays()
        attributes = {
            'POSITION': buffer.accessor(arrays['positions'], 'VEC3', _FLOAT, _ARRAY, True),
            'NORMAL': buffer.accessor(arrays['normals'], 'VEC3', _FLOAT, _ARRAY),
            'TEXCOORD_0': buffer.accessor(arrays['uvs'], 'VEC2', _FLOAT, _ARRAY),
            'TANGENT': buffer.accessor(arrays['tangents'], 'VEC4', _FLOAT, _ARRAY),
            'COLOR_0': buffer.accessor(arrays['colors'], 'VEC4', _FLOAT, _ARRAY),
        }
        indices = arrays['indices']
        if len(arrays['positions']) < 65536:
            indices_accessor = buffer.accessor(indices.astype('u2'), 'SCALAR', _USHORT, _ELEMENT)
        else:
            indices_accessor = buffer.accessor(indices, 'SCALAR', _UINT, _ELEMENT)
        pbr: dict[str, Any] = {
            'baseColorFactor': [*material.tint, material.alpha]}
        entry: dict[str, Any] = {'name': material.name, 'pbrMetallicRoughness': pbr}
        if material.texture:
            colour = library.colour_path(material)
            pbr['baseColorTexture'] = {'index': texture('colour:' + colour.name, colour)}
            arm = {'index': texture(material.texture + ':arm',
                                    library.map_path(material.texture, 'arm'))}
            pbr['metallicRoughnessTexture'] = arm
            pbr['roughnessFactor'] = material.roughness
            pbr['metallicFactor'] = material.metallic
            entry['occlusionTexture'] = dict(arm)
            entry['normalTexture'] = {'index': texture(
                material.texture + ':nor', library.map_path(material.texture, 'nor_gl')),
                'scale': material.normal_strength}
        else:
            pbr['roughnessFactor'] = material.plain_roughness
            pbr['metallicFactor'] = material.plain_metallic
        if any(material.emissive):
            entry['emissiveFactor'] = list(material.emissive)
        if material.double_sided:
            entry['doubleSided'] = True
        if material.alpha < 1.0:
            entry['alphaMode'] = 'BLEND'
        materials_json.append(entry)
        primitives.append({'attributes': attributes, 'indices': indices_accessor,
                           'material': len(materials_json) - 1, 'mode': 4})

    nodes: list[dict[str, Any]] = [{'name': name, 'mesh': 0}]
    scene_nodes = [0]
    document: dict[str, Any] = {
        'asset': {'version': '2.0', 'generator': 'opengl_towns'},
        'extensionsUsed': ['KHR_lights_punctual'],
        'scene': 0,
        'scenes': [{'nodes': scene_nodes}],
        'nodes': nodes,
        'meshes': [{'name': name, 'primitives': primitives}],
        'materials': materials_json,
        'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}],
    }
    cameras_json = []
    for camera in cameras:
        cameras_json.append({'name': camera.name, 'type': 'perspective', 'perspective': {
            'yfov': math.radians(camera.fov_degrees), 'znear': 0.1, 'zfar': 2000.0}})
        nodes.append({'name': camera.name, 'camera': len(cameras_json) - 1,
                      'translation': list(camera.eye),
                      'rotation': look_at_quaternion(np.array(camera.eye), np.array(camera.target))})
        scene_nodes.append(len(nodes) - 1)
    if cameras_json:
        document['cameras'] = cameras_json
    if sun is not None:
        direction = unit_vector(sun.direction)
        # a directional light shines along its local -Z
        quat = look_at_quaternion(np.zeros(3), direction)
        document['extensions'] = {'KHR_lights_punctual': {'lights': [{
            'type': 'directional', 'color': list(sun.color), 'intensity': sun.lux,
            'name': 'sun'}]}}
        nodes.append({'name': 'sun', 'rotation': quat,
                      'extensions': {'KHR_lights_punctual': {'light': 0}}})
        scene_nodes.append(len(nodes) - 1)
    if textures:
        document['textures'] = textures
        document['images'] = images
    document['bufferViews'] = buffer.views
    document['accessors'] = buffer.accessors
    document['buffers'] = [{'byteLength': len(buffer.blob)}]
    text = json.dumps(document, separators=(',', ':')).encode('utf-8')
    text += b' ' * (-len(text) % 4)
    blob = bytes(buffer.blob) + b'\0' * (-len(buffer.blob) % 4)
    total = 12 + 8 + len(text) + 8 + len(blob)
    return (struct.pack('<III', 0x46546C67, 2, total)
            + struct.pack('<II', len(text), 0x4E4F534A) + text
            + struct.pack('<II', len(blob), 0x004E4942) + blob)
