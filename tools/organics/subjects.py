"""The meats, fowl and fish of the butcher's and fishmonger's: what each is drawn from and how much of it is kept."""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ['STUDIO', 'Subject', 'SUBJECTS']


@dataclass(frozen=True)
class Subject:
    """One thing to be modelled from a picture."""

    #: What the picture shows; :data:`STUDIO` is appended to it.
    prompt: str
    #: The seed of the picture.
    seed: int
    #: Triangles of the finest level.
    triangles: int
    #: Pixels a side of the finest level's skin.
    texture: int = 512
    #: Degrees to turn the generated mesh about +y so that it faces +z.
    turn: float = 0.0
    #: The picture looks down on a thing that lies flat: the mesh is laid on its back so the pictured side faces up.
    lay: bool = False
    #: Degrees to roll the generated mesh about +x, applied before ``roll`` and ``turn``; a positive angle takes +y toward +z.
    pitch: float = 0.0
    #: Degrees to roll the generated mesh about +z, applied before ``turn``; a positive angle takes +x toward +y.
    roll: float = 0.0
    #: The seed of the mesh.
    mesh_seed: int = 1
    #: The share of the mesh's height, from the bottom, within which triangles are a plate or shadow the mesher built under the thing and are dropped.
    plate: float = 0.0
    #: The picture shows only the side that faces +z once the mesh stands; the far side takes the colours of the near side's rim.
    wrap: bool = False
    #: The picture shows a thing hung upside down. The mesher is given the picture turned over, which is the way up it reconstructs best,
    #: and the mesh is turned over again.
    hung: bool = False


STUDIO = 'The whole of it centred in the picture with margin all around. Photorealistic, fine surface detail, soft even studio lighting, plain pure white background, no shadow, no text.'

SUBJECTS: dict[str, Subject] = {
    'pig_carcass': Subject('A side of pork: a dressed pig carcass split lengthwise, one half hanging head down from a steel hook through the hind trotter, the cut face toward the camera showing '
                           'red meat, white fat, ribs and the backbone, pale pink skin along the outer edge, a small trotter at the bottom. Front view.', 1, 5000, 1024, pitch=-90, turn=180, wrap=True),
    'sheep_carcass': Subject('A side of lamb: a dressed lamb carcass cut in half lengthwise, one half hanging from a steel hook through the hind leg, shown as a flat pod with the cut face toward the camera: '
                             'red meat, ribs and the backbone, pale skinned outer edge with thin white fat, the shank at the bottom, no head. Front view.', 1, 4500, 1024),
    'beef_side': Subject('A side of beef hanging from the hindquarter, a half carcass of red meat with white fat and the ribs and backbone showing along the cut face. Front view.', 1, 5000, 1024),
    'ham': Subject('A whole dry-cured ham leg with the trotter still on, dark brown wrinkled skin all around, a pale fat cap at the broad end, the slim hock and the hoof at the bottom, '
                   'no cut face. Side view.', 2, 1500, pitch=73),
    'fowl': Subject('A plucked trussed whole chicken resting breast up on its back, pale yellow-pink skin with goose bumps, the thighs tucked in and the legs tied with string, no head. '
                    'Three quarter view from slightly above.', 1, 1500, mesh_seed=2, plate=0.13),
    'hare': Subject('A dead brown hare hanging by its hind legs, head down, long ears hanging, grey-brown fur with a white belly. Front view.', 1, 1500, turn=180, hung=True),
    'fish_herring': Subject('A single fresh herring photographed from the side, lying horizontal on a white surface with its head to the left and its tail to the right, flank facing the camera, '
                            'bright silver scales, blue-green back, round dark eye, slim body.', 1, 1200, pitch=-90, turn=90),
    'fish_trout': Subject('A single fresh brown trout, side view with its head to the left and its flank facing the camera, olive back, golden-silver flank with black and red spots, pale belly, '
                          'tail fin at the right.', 1, 1200),
    'fish_pike': Subject('A single fresh pike photographed from the side, lying horizontal on a white surface with its head to the left and its tail to the right, flank facing the camera, long body with a flat duck-bill snout, olive green with pale yellow bars and spots, '
                         'fins far back near the tail.', 1, 1200, mesh_seed=3),
}
