"""What each organic model is drawn from and how much of it is kept: the magic shop's creatures, specimens and stock, and the trades' meats, fowl and fish, and the hero town's farm animals."""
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
    'wyvern_skeleton': Subject('The complete weathered skeleton of a wyvern lying on its side on bare dry earth, seen from directly above: a long thin neck ending in a horned skull with a long toothed jaw, '
                               'a barrel ribcage of curved ribs, one folded wing made only of bare long finger bones and arm bones with no skin and no membrane, '
                               'two hind legs and a long tapering tail, old yellowed bone with brown stains.', 3, 2800, 1024),
    'eagle_finial': Subject('A weathered carved stone imperial eagle statue on a small square block, wings half open, head turned to the side, hooked beak, '
                            'sandstone worn smooth by rain, patches of green lichen and moss. Three quarter front view.', 2, 1200, 1024),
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
    'sheep': Subject('A live domestic sheep standing on all four legs in a side view with its head to the left, thick woolly cream-white fleece, a dark grey face and dark legs, small ears, '
                     'a short tail. Full side view of the whole animal with all four legs and hooves.', 1, 1200),
    'pig': Subject('A live domestic pig standing on all four legs in a side view with its head to the left, pink skin with a few large black spots and sparse bristles, flopped ears, a short snout, '
                   'a small curly tail. Full side view of the whole animal with all four legs and trotters.', 1, 1200, turn=-43),
    'hen': Subject('A live brown farmyard hen standing on both feet in a side view with her head to the left, rust-brown and buff feathers, a small red comb and wattle, a yellow beak, '
                   'yellow legs, a short fanned tail. Full side view of the whole bird with its legs and feet.', 1, 450),
    'cow': Subject('A live dairy cow standing on all four legs in a side view with its head to the left, a brown and white patched hide, short horns, a pink nose, a full udder, '
                   'a tail hanging down. Full side view of the whole animal with all four legs and hooves.', 1, 2000, 1024, turn=90),
    'cabbage': Subject('One whole savoy cabbage as it grows in a garden: a tight pale green crinkled head cupped by large open dark blue-green outer leaves '
                       'with pale veins, matte leaves with a dusty bloom. Three quarter view from above.', 2, 600),
    'cabbage_white': Subject('One whole white cabbage as it grows in a garden: a round pale grey-green smooth head with a few broad loose outer leaves spreading flat '
                             'around it, matte dusty leaves, some holes and yellowing edges. Three quarter view from above.', 3, 550),
    'lettuce': Subject('One whole loose-leaf lettuce as it grows in a garden: an open rosette of ruffled light green leaves tinged bronze at the edges, matte. '
                       'Three quarter view from above.', 2, 500),
    'pumpkin': Subject('One whole ripe field pumpkin, deep dull orange, broad and a little flattened, deeply ribbed, mottled matte skin with pale scars, '
                       'a thick dry curved tan stalk. Three quarter view from slightly above.', 4, 900),
    'squash': Subject('One whole heirloom winter squash, matte grey-green and warty, ribbed, squat, with a short dry brown stalk. '
                      'Three quarter view from slightly above.', 2, 800),
    'onion_bulb': Subject('One freshly pulled onion standing on its roots, papery golden-brown matte skin, a short neck of folded dry leaves at the top. Front view.', 2, 220, 256, plate=0.1),
    'scarecrow': Subject('An old weathered farm scarecrow in a field, the whole figure: its head a lumpy faded burlap sack tied at the neck with twine, two mismatched dark '
                         'buttons for eyes and a crooked line of black stitches for a mouth, no nose, under a torn drooping straw hat; a ragged patched dull brown tunic '
                         'belted with rope over torn trousers, both arms straight out to the sides on a wooden crossbar, ragged straw bursting from the cuffs, neck and hem, '
                         'on a single rough wooden post. Muted dirty colours. Front view.', 5, 3000, 1024),
}
