"""The living things, and the things that were, of the magic shop: what each is drawn from and how much of it is kept."""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ['Subject', 'SUBJECTS']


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
    #: The seed of the mesh.
    mesh_seed: int = 1


STUDIO = 'The whole of it centred in the picture with margin all around. Photorealistic, fine surface detail, soft even studio lighting, plain pure white background, no shadow, no text.'

SUBJECTS: dict[str, Subject] = {
    'imp': Subject(
        'A small crouching imp creature, the whole body: dark crimson wrinkled leathery skin with mottled darker patches, two short ridged horns, large pointed ears, glaring amber eyes, '
        'sharp little teeth, thin clawed arms and legs, small folded bat wings, long thin tail curled around its feet. Three quarter front view.', 3, 4500, 1024),
    'rat': Subject('A live brown rat on all four paws, coarse brown fur, pink ears and paws, beady dark red eyes, long scaly pink tail curled beside it. Side three quarter view.', 4, 1800),
    'rat_up': Subject('A live brown rat standing upright on its hind legs sniffing the air, front paws held to its chest, coarse brown fur, long pink tail on the ground. Three quarter view.', 2, 1800),
    'raven': Subject('A live black raven standing on both feet, glossy blue-black feathers, heavy black beak, one amber eye. Side three quarter view of the whole bird with its legs, feet and tail.', 5, 2400),
    'toad': Subject('A fat warty common toad squatting, olive brown bumpy skin, pale throat, gold eyes with dark pupils. Three quarter front view.', 2, 1500),
    'snake': Subject('A two-headed snake: one snake body in a flat coil with two separate necks and two heads reared up side by side, green scales with a black diamond pattern, forked red tongues. '
                     'Three quarter view from slightly above.', 7, 3600, 1024),
    'spider': Subject('A large black tarantula spider with eight thick hairy jointed legs spread wide and standing, small shining red eyes. Three quarter view from above.', 6, 2600),
    'eyeball_walker': Subject('A fantasy creature that is one large round eyeball with an amber iris, wet yellowed white with red veins, standing on six thin jointed insect legs. Three quarter front view.', 9, 2600),
    'eyeball': Subject('A single preserved eyeball, a perfect sphere, yellowed white with fine red veins, an amber iris with a black slit pupil looking straight at the camera. Front view.', 3, 400, 256),
    'bat': Subject('A live bat hanging upside down asleep, feet at the top, wings wrapped tightly around its body, brown fur, large pointed ears at the bottom. Front view.', 4, 1400),
    'bat_dried': Subject('A mummified dried bat specimen hanging upside down by its feet, shrivelled black-brown leathery wings folded half around the thin body, bones showing under the skin. Front view.', 8, 1200),
    'bat_wings': Subject('A pair of dried bat wings laid flat side by side and tied together with thread, thin brown leather membrane stretched over long finger bones. Seen from directly above.', 5, 800, 512, lay=True),
    'jellyfish': Subject('A single translucent jellyfish with a round pale blue-green bell and long thin frilled tentacles hanging straight down. Front view.', 11, 1600),
    'tentacles': Subject('Six olive green octopus tentacles with pale pink suckers curling upward out of a low mound of wet dark rock, one pale eye watching between them. Front view from slightly above.', 4, 3600),
    'owl': Subject('A taxidermy barn owl standing upright, wings folded, white heart-shaped face turned to the viewer, golden brown speckled back, amber glass eyes, feathered legs and talons. Three quarter front view.',
                   3, 3000, 1024),
    'skull': Subject('An old human skull with its lower jaw, yellowed ivory bone with brown stains and fine cracks, a museum anatomy specimen. Three quarter front view.', 2, 2400, 1024),
    'skeleton': Subject('A museum anatomy specimen: the upper half of a human skeleton hanging upright from a small iron ring on top of the skull, with skull, spine, rib cage, both arm bones hanging at the sides '
                        'and pelvis, no legs, old yellowed bone joined with wire. Front view.', 5, 5000, 1024),
    'fish_dried': Subject('A traditional air-dried stockfish hanging by its tail with its head down: a gaunt shrivelled fish mummy, matte grey-brown leathery skin drawn tight over the bones, deep lengthwise wrinkles, '
                          'ragged torn fins, an empty eye socket, no shine and no bright colour. Side view.', 5, 600, 256),
    'lizard_dried': Subject('A dried mummified lizard specimen with its legs splayed and long tail straight, rough brown leathery skin. Seen from directly above, head at the top.', 4, 900),
    'herbs': Subject('A bunch of dried culinary herbs tied at the stems with brown twine and hanging upside down, the knot at the top, brittle sage-green and tan leaves spreading downward. Front view.', 2, 1600),
    'lavender': Subject('A bunch of dried lavender tied at the stems with twine and hanging upside down, the knot at the top, many thin stems ending in faded purple flower heads at the bottom. Front view.', 6, 1600),
    'chillies': Subject('A short string of dried wrinkled dark red chilli peppers hanging vertically from a cord. Front view.', 3, 900, 256),
    'garlic': Subject('A single whole head of garlic with papery off-white skin with purple streaks and a dry twisted stem on top. Front view.', 2, 300, 256),
    'mandrake': Subject('A mandrake root shaped like a tiny person standing: a gnarled tan-brown root body with a wrinkled face, two root arms and two root legs with hairy rootlets, a tuft of dark green leaves on its head. Front view.',
                        7, 1800),
    'frog_dried': Subject('A single dried flattened frog specimen with all four legs splayed out, shrivelled olive-brown leathery skin. Seen from directly above, head at the top.', 3, 500, 256, lay=True),
    'newt': Subject('A newt with its body and long tail curved in an S shape, dark mottled slimy skin and an orange spotted belly, four small legs. Side view.', 4, 800, 256),
    'shrunken_head': Subject('A shrunken head curio, a small dried dark brown leathery head with its eyes and lips stitched shut with coarse cord, long lank black hair. Front view.', 3, 1800),
    'hand': Subject('A mummified hand museum specimen standing upright on its wrist, fingers slightly curled, dry shrivelled grey-brown skin tight over the knuckles, cracked dark horn-coloured nails. Front view.', 9, 1600),
    'pale_thing': Subject('A small pale curled creature preserved as a specimen, like a hairless white salamander embryo with a big smooth head, closed eyes, tiny limbs and a curled tail. Side view.', 8, 900, 256),
    'apple': Subject('A single over-ripe red apple going soft with brown bruises and a short dry stem. Front view.', 4, 300, 256),
    'loaf': Subject('Half of a round rustic loaf of bread resting flat, the cut face showing the dry crumb, thick floured brown crust. Three quarter view.', 3, 500),
    'bone': Subject('A single old gnawed animal leg bone with knobbed ends, yellowed with brown stains, lying horizontally. Side view.', 2, 400, 256),
    'fang': Subject('A single large curved animal fang tooth, ivory with a darker yellow-brown root. Side view.', 3, 150, 128),
    'root_claw': Subject('The head of a wooden wizard staff: the top of a thick gnarled dark brown stick splits into five twisted root fingers that curl up and close around a smooth round dark green stone. Front view.',
                         8, 1800),
    'mask': Subject('A thin pale porcelain face mask, only the front shell of a face with no ears and no head behind it, where the mouth would be the surface is completely blank and smooth, a long straight nose, '
                    'two almond eyes of polished green glass, fine hairline cracks in the glaze. Front view.', 12, 1200),
    'feathers': Subject('A small dull pewter cup holding a fan of seven long glossy black raven feathers standing upright and spreading. Front view.', 6, 1400),
    'horn': Subject('An old curved drinking horn, cream shading to dark brown, with a chased brass rim and a brass tip, lying on a small carved oak cradle. Side view.', 3, 900),
    'quills': Subject('A brown glazed stoneware pot holding five quill pens with ragged white, grey and black feathers standing upright and leaning apart, ink stains at the rim. Front view.', 3, 1400),
    'teeth_dish': Subject('A small shallow brass dish heaped with yellowed animal teeth, knucklebones and two tiny bird skulls. Three quarter view from above.', 4, 1600),
}
