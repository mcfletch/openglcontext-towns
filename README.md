# openglcontext_towns

Procedural medieval towns as glTF. A town is a plan (streets, blocks, plots, a building
for each plot) derived deterministically from a seed and a small document of authored
intent, and the buildings are assembled from a kit of timber frames, plaster, stone,
roofs, windows, doors, yards and landmarks. Meshes are `opengl_extrusions` meshes and the
scene is written with OpenGLContext's glTF writer, so the engine renders a town as it
renders any other model.

## Making a town

    oglc-town export samples/town.glb --style fantasy --thieves --region 110
    oglc-view samples/town.glb --camera market

`oglc-town export` builds the area within `--region` metres of the market. Buildings within
`--near` metres of the market or of any camera are built in full, those within `--mid` metres
with the detail a walker sees, and the rest as walls and a roof. The cameras are `aerial`,
`market`, `stalls`, `street` and `church`; `oglc-view --camera NAME` starts at one of them.

| Option | Effect |
| --- | --- |
| `--seed N` | the town; the same seed always gives the same town |
| `--style` | `english`, `fantasy`, `german`, `breton` or `italian` |
| `--year` | the town's age, which sets how much has been built and rebuilt |
| `--relief M` | how hilly the ground is, in metres |
| `--river` | a river drawn with the engine's water surface, with bridges, wharves, cranes, boats and barges; a long bridge carries a row of houses on each side |
| `--layout radial\|grid` | how the streets are laid out; `radial` is the default and `grid` that of `--style italian` |
| `--density D` | how tightly the town is built, 1 to 3 (see below); 1 is the open town |
| `--radius M` | the wall radius in metres: 90 is a hamlet, 230 a market town, 400 and over a city |
| `--parishes N` | N smaller parish churches on a ring between the market and the wall |
| `--shot NAME=X,H,Z/X,H,Z` | an extra camera, eye and look point with heights above the ground; repeatable |
| `--mood day\|dusk\|night` | the hour: dusk and night light windows, and set the light, the sky and the fog in `view` |
| `--no-reflections` | the river shows the sky and not the town; each reflection is a second draw of the town, which is about half of a frame with the river in view |
| `--thieves` | a quarter of narrow lanes, some roofed over or bridged between upper floors |
| `--overlay` | draw the plan over the ground: wealth, streets, lanes, plots, zones and features |
| `--centre` | the middle of the exported region: `X,Z` in metres or `gate` for the main gate; the cameras that fall in it are kept |
| `--interiors N` | build the rooms of the N buildings nearest the street camera, with a camera inside the nearest |
| `--no-cache` | build every part afresh instead of reading built parts from the component cache |
| `--plan-file F` | read the plan from a JSON file written by `oglc-town save` |

`oglc-town view` walks the town in the engine's window. The town is cut into square tiles
(`--cell`, 48 m) that `GeneratedTiles` makes as the camera comes within `--reach` metres and drops
when it leaves; a tile within `--near` metres is built in full, within `--mid` as a walker sees it, and
beyond as walls and roofs. The same options choose the style, seed, river and relief as for `export`. `--camera NAME` starts at one of
the plan's cameras, `--eye X,Z` (or `X,H,Z` with a height above the ground) and `--look X,Z` place the camera, and
`--tour M` walks it M metres a frame toward the look point.

## Walking a town

    python demos/walk_town.py --style fantasy --river
    python demos/walk_town.py --style fantasy --radius 320 --density 3 --thieves --camera recess
    python demos/walk_town.py --tilt 0.5 --max-slope 1.0 --radius 160     # a mountainside, its roads stepped
    python demos/walk_town.py --squalor 0.8 --darkness 0.7 --mood dusk    # a poor, sooty town with jumbled stalls
    python demos/walk_town.py --story                                     # dusk falls, a gibbet, a house burns, another falls

`demos/walk_town.py` generates a town and opens it in the engine's window with the walker on the ground. It is `oglc-town view`
written out as a script, for reading and changing. `--radius`, `--density`, `--thieves` and `--parishes` set the size and character of
the town, and `--camera` starts at one of the plan's views, among them a building of each kind the town has: civic, arcade, smithy,
bakery, tavern, inn, crosswing, porch, bay and recess.

## Hero buildings

    oglc-hero tavern tavern.glb
    oglc-view tavern.glb --camera hearth
    oglc-hero tavern tavern-open.glb --door open
    oglc-view tavern-open.glb --camera street
    oglc-hero tavern tavern-ways.glb --secret-open family-door family-postern dormitory-door dormitory-postern

`openglcontext_towns.heroes` makes single buildings to be walked into and used as stages (design and history in `plans/HERO-BUILDINGS.md`).
`oglc-hero tavern` writes the Wyvern's Nest: a fieldstone drum tower 24 m across and 23 m high, broken by a siege and rebuilt above its second storey
in timber and plaster, with a roofed porch and a pair of iron-bound oak doors cut with ward glyphs under a carved oak tympanum; a common room 19 m across and 7.1 m high round a double-sided
stone hearth, with a 1.5 m ring of cooking pots, a lane for the staff, and a bar with kegs; trestle tables and benches between the bar and a
ring of sixteen oak columns; curtained alcoves in the thickness of the wall; a gallery 3 m wide at 2.9 m with 3.4 m of headroom under its beams, reached by a stair along the wall; five rooms
above; an annex of two private rooms and a store; a stable; a woodyard; and a vegetable garden, all inside the curtain wall of the fortress the tower was: fieldstone 5.1 m high with a flagged wall-walk at 4 m, crenellations some of them shattered, arrow loops, stairs up to the walk, buttresses, a street gate under a segmental arch with the groove and slot of its portcullis, the sockets of its spikes filled in, a raised worn floor and a corbelled parapet with murder holes, a rear gate and a postern, hitching rails, troughs, a well and a mounting block in the forecourt and before the stable, and painted signs (the wyvern on its nest on a wrought-iron bracket at the porch, a board on a post at the gate, a wyvern skull over the door). The lower wall has arrow slits and no other windows; the upper floor has large leaded casements.

- The exterior is three levels of detail (`MSFT_lod`, switched by the share of the window the building covers). The walls of the interior have two,
  and every furnishing has three; a furnishing is one mesh, shared by every node that places it.
- The interior is divided into areas, one node each under `interior`: `interior-hall` (common room and gallery), `interior-mural-stair`, the five
  upper rooms (`interior-family`, `-guest-front`, `-guest-east`, `-guest-back`, `-staff`), `interior-secret` (the hidden stair), `interior-annex` and
  its private rooms (`interior-annex-north`, `-annex-south`). `OGLC_zone` nodes with `KHR_node_visibility` draw the areas a camera can see from
  where it stands. For a camera outside every zone, no area is drawn:

  | camera | areas drawn |
  |---|---|
  | common room and gallery | hall, stair in the wall, annex, hidden stair |
  | upper floor | the five rooms, hidden stair, stair in the wall |
  | the annex's corridor and the passage to it | hall, stair in the wall, annex and both private rooms |
  | a private room of the annex | annex and both private rooms |
  | the hidden stair | hidden stair and the rooms it looks up into |
  | the forecourt, with the front door open | hall, stair in the wall, annex, its north room, the three front rooms upstairs |

  An area that is not drawn casts no shadow; the lamps stay lit. The zones are listed in `openglcontext_towns.heroes.tavern.sight`, which a change to
  the walls, doors or windows has to be checked against.
- With the door open, a zone in front of it draws the interior within 18 m and the room stand-in (one lit room, 700 triangles) from there to 70 m.
  The zones are children of the `door-open` node, which starts hidden: an application opens the door by showing `door-open` and hiding
  `door-closed`, and the door writes open with `--door open`.
- A camera indoors that looks out through one opening is drawn only the part of the outdoors that opening faces
  (`openglcontext_towns.heroes.tavern.outlook`). The things out of doors are grouped by the openings they show through, in nodes named
  `outdoors-door`, `outdoors-door-north` and so on:

  | camera | drawn out of doors |
  |---|---|
  | common room and gallery, front door open | what is ahead of the door, and the porch |
  | common room and gallery, front door shut | nothing |
  | the annex's north room | the building, and what lies north or east of the annex |
  | foot of the hidden stair, postern open | what is on the postern's side of the tower |
  | foot of the hidden stair, postern shut | nothing |
  | upper floor, stair in the wall, corridor, south room, store | everything |

  From the common room and the hidden stair, `outlook-linings` is drawn in place of `exterior`: the parts of the building that face
  indoors, such as the window glass and the splays. What is hidden keeps casting its shadow indoors, through meshes drawn only into
  the shadow maps: one for the building at its finest level and one or two for the things out of doors at their coarsest. A camera
  out of doors is drawn everything.
  A change to the walls, doors or windows has to be checked against these places.
- The hearths, chandeliers, torches, alcove candles and room lamps are `KHR_lights_punctual` lights that light what is inside the building; the fire baskets at the porch light the forecourt.
- The building is timber and stone throughout: exposed oak frames with plaster only in the panels, wainscot, broad plank floors, and a moulding on every edge
  (skirting, dado rail, cornice under a carved frieze, casings with carved heads, column capitals and braces, corbels, string course, eaves fascia and soffit). `openglcontext_towns.heroes.trim`
  sweeps a profile along a path; the iron (torches, firebacks, firedogs, baskets, door furniture) is in `furnishings_iron`.
- Two hidden ways lead out of the sleeping rooms: the family's, a bookcase door in the tower's stone wall (the carved wyvern's eye is the latch) and a winding stair in the thickness of the wall down to a low
  postern at the foot, and the dormitory's, a trapdoor under hay in the stable's loft and a ladder shaft to a stone-faced door in the stable's rear wall. Each door is a pair of nodes (`secret-family-door-closed` and `-open`, and
  `secret-<route>-postern-...`, `secret-dormitory-door-...`); `openglcontext_towns.heroes.doorcontrol.secret_doors(scene)` returns a `DoorControl` for each, and `--secret-open` writes the named doors open. The stair has zones of its own, which draw it and the
  rooms it climbs to for a camera in the wall, or outside the open postern. The upper rooms are furnished by role: the family's room (a carved double bed, the boy's toys, the thief's tools, a map table, a stove, herbs and laundry), three guest rooms and the staff's room; the stable's loft sleeps six.
- `--no-ground` leaves out the grass, forecourt and yard, for a building set in a town. The cameras of the file (`street`, `door`, `hearth`, `bar`,
  `alcoves`, `gallery`, `upstairs`, `annex`, `stable`, `garden`, `aerial`) stand inside and out.

The pictures (carved panels, tapestries and floor; the shop's ashlar, tile, runed door, sign and jar labels; the fire's charred wood and embers; the cellar's brick, sewer water, chalk ring and crate sigils) are drawn in code by `openglcontext_towns.heroes.artwork` into the texture directory
the first time a building is written.

### Fieldstone

`openglcontext_towns.heroes.stonework` makes the tower's fieldstone from Poly Haven's `stone_wall` photograph (CC0), with the colour muted and the joints
darkened. `oglc-towns-textures fetch` downloads it at 2048 pixels, which is 1024 pixels a metre; with only the 1024 pixel set the walls have 512.
One tile is 2 m square on every stone surface: walls, alcoves, window splays, passages and the stair in the wall. `fieldstone_sooted` is the same
set tinted brown, used above 2.77 m in the common room, on the arrow slits' inner splays and in the stair in the wall.

At level 0 the walls a camera comes close to are built in relief (`openglcontext_towns.heroes.relief`, from the photograph's displacement map): the
common room from the wainscot to 2.4 m above the gallery floor, the alcoves, the front door's passage, the ruined wall upstairs, and the outside
of the tower from 0.45 m to 3.4 m. Stones stand up to 15 mm proud of the wall and joints sit up to 55 mm behind it. The relief tapers to nothing
at the edges of each face and round each opening. It takes about 180,000 triangles inside and 60,000 outside. The other levels are flat.

### The Hand and Eye (magic shop)

    oglc-hero shop shop.glb --no-ground
    oglc-view shop.glb --camera shop
    python demos/walk_shop.py --camera storeroom

`oglc-hero shop` writes a narrow street building 7 m wide and 11.5 m deep that opens straight on the pavement: a dressed-ashlar ground floor with a
1.3 by 2.35 m oak door cut with runes (a picture with a glow map, a knocker in the shape of an eye), a barred window of bottle-glass roundels and
iron lanterns either side of the door; two timber-and-plaster storeys that overhang it on carved bearers and corbels, the first with blackened
casements, the second a jettied gable under a steep red clay-tile roof with a stone stack, gutters, ravens and a hanging sign on an iron bracket.

- Ground floor: the shop room (6.0 by 4.7 m, dark, lit by a stone fireplace and three magic lanterns of teal, violet and amber glass as low-range
  lights), a carved counter with the till, scales, bell, ledger and a glass case of rings and amulets, and a plank door to the storeroom at the left end of the back wall beside the fireplace.
  The fireplace is a stone stack with a 1.0 m firebox under a stone lintel and an oak mantel set in stone sockets, a flagstone apron 0.95 m deep with a kerb of dressed stones, a fender, fire irons and a log basket;
  the ceiling joists are trimmed round the stack (doubled trimmers and a header) and every joist end bears on an oak wall plate carried on stone corbels. Three bays of shelves with a battened back panel and a stepped cornice
  stand on the right-hand part of the back wall, at least 1.5 m from the fire, holding blown-glass jars of eyes and newts, phials of shimmering liquid, drinking horns, crystals, shrunken monkey heads, mandrake roots and the like.
  The storeroom (6.0 by 5.4 m) holds racks of planks on posts with a group of stock on every board: locked treasure chests in five makes (iron-banded, flat-topped with brass corners, studded leather, inlaid, a small coffer),
  lidded crates with one of four sigils painted or burnt on the front, open crates of wands, scrolls, potions, rings, boots, cloaks, daggers, orbs, tomes and masks, glass-fronted cases of wood and brass with one wand, ring, pendant or dagger each,
  racks of 24 to 40 component bottles and a drilled block of 24 small ones, scroll cases, tomes and wrapped parcels. Three barrels stand on the floor (one of salt), with a freestanding vitrine, an iron chest, a ladder, a barrow and a hoist on a ceiling beam
  over the stairwell. The steep stair (17 risers) to the workshop runs along the right wall behind a half-height door, and a trapdoor in the floor, 0.9 by 2.4 m, covers the stair to the cellar.
- Every item is a node of its own, `item-<kind>-<n>`, with `extras.item` = `{name, kind, price, tags}` for a game that sells and buys; items of one kind
  are one mesh in three levels, shared by every node that places it. The shop room holds about 170 items and the storeroom about 430, of 55 kinds; the workshop's furnishing (about 230 pieces) is placed from `workshop_layout`.
- The workshop is the top habitable level (the whole storey, 6.0 by 11.2 m, 2.8 m to the beams), over it an attic in the roof reached by an open-tread ladder pitched at 56 degrees through a hatch 0.9 by 2.1 m, which a walker climbs by walking up it (1.8 m tall, 0.3 m radius, 0.35 m step or more).
  The shell has the floor with the stair's opening, the chimney breast, windows barred on the inside, the ceiling with the attic hatch, and the attic's floor, knee walls and gables. The plan in `openglcontext_towns.heroes.shop.plan`
  holds the places of the bed corner, the summoning circle, the bookcases, the drapes, the hanging lanterns and the lanes that stay clear.
- The workshop is the shopkeeper's: the lair of an obsessed mind, crowded and strange. `openglcontext_towns.heroes.shop.workshop_layout.workshop_layout(plan)` lists about 230 pieces, each a node of its own
  with `extras.prop` = `{name, kind, tags}` and items of one kind sharing one mesh in three levels. Sixteen oak bookcases hold runs of old books in twelve forms (banded calf, oxblood with brass corners, clasped grimoires, a book of iron plates,
  scales, an eye, a swollen tome, a stitched pamphlet, a notebook with loose sheets), standing, leaning, stacked flat, wedged crosswise and pulled half out, with jars, candles, scrolls and skulls in the gaps; a stuffed owl, cages and rolled charts
  stand on the tops. An unmade bed, a dresser with its drawers hanging out and a washstand with pink water fill the bed corner. Six stained tables hold a copper still with a glass worm and a bubbling receiver, an hourglass, a crystal in a cradle wired to a globe of captured smoke,
  a gyroscope, a pump hosed to a tank, flasks over spirit burners, a half-built clockwork man with his chest open, a vice gripping a half-carved bone rune, bellows, strange weights, a jar of a preserved hand wired to a box of dials, open books, ledgers and stacks of old papers.
  A tall clock with its works bare, a telescope, a glowing runestone and a frame of stacked cages stand on the floor; a half skeleton, bats, herbs, fish and a constellation of wire and glass beads hang from the beams. Eleven drawn charts (stars, anatomy, alchemy, a map with red lines,
  an orrery, a palm, a tree of names, a machine, the moon, sigils, a plan of the town) are pinned to the walls and pegged to cords across the beams, beside a board of notes joined by red string and a slate of chalk writing; scrolls lie loose, in a rack, in a bucket and in a stand.
  A summoning circle is drawn on the floor with a faint glow. Six magic lanterns hang from the beams and three of the strongest glows add a light of their own, all with short ranges, so the room stays dark and pooled at night.
- The workshop's velvet drapes are a pair of nodes for each window, `drape-<window>-drawn` and `-open`; `openglcontext_towns.heroes.shop.drapecontrol.drape_controls(scene)` returns a `DrapeControl` for each, `--drapes drawn|open` writes them drawn or gathered, and `k` in the demo toggles them.
- The cellar is a vaulted hall 6 by 10 m under the whole building, its floor 2.5 m below the storeroom's: three bays across and five along under groin vaults of brick on stone piers and pilasters, ribs of dressed stone over every arch, flagged
  floor, drain channel, iron lanterns on brackets, an altar slab with candle stubs before a chalk ring, a wine rack, barrels of salt, crates with sigils, sacks, a chain post and shackles, a travelling trunk and a loose stone in the right wall over a stash
  (`extras.stash` lists what is behind it). The stair from the trapdoor is solid oak, 12 risers, steep but within the walker's 50 degrees, with a handrail. The front wall opens through a heavy plank-and-iron door to a sewer: a brick barrel vault under the
  street, 9 m long and barred at both ends, with a dry ledge on the cellar's side and a channel of dark water 0.3 m below it. The street's hatch is the sewer's manhole, with an iron ladder to the ledge. The sewer door has a lock box with a keyhole, two barrel
  bolts and a peephole slot on the cellar side, two bar brackets with an oak bar standing beside them, and a hasp, staple and heavy padlock on the sewer side; its sill is scraped in an arc by the swing.
  The trapdoor is two leaves (`cellar-trap-closed`, `cellar-trap-open`, with a new padlock on an old hasp on the storeroom side and bolts on the cellar side); neither collides, so a walker goes down the stairwell whichever is shown.
  The sewer door is a pair of nodes, `sewer-door-closed` and `sewer-door-open`, and the shown leaf is the one that collides. `DoorControl.named(scene, 'cellar-trap')` and `DoorControl.named(scene, 'sewer-door')` toggle them, `--cellar open` and
  `--sewer-door open` write them open, and `t` and `l` in the demo toggle them. The cellar is drawn to a camera in it, in the storeroom while the trapdoor is open, and in the shop while the storeroom's door is open.
- The two fires (the shop's and the workshop's, one above the other) are charred logs crossed on iron firedogs over a heap of coals, with light maps in their cracks, and flames and sparks drawn as the engine's particles. Each plume is an
  `OGLC_hook` node of kind `fire` whose sprite sheet of four tongues travels in the file as a `data:` URI (`openglcontext_towns.heroes.shop.flames`). The viewer's OpenGLContext needs the particle fields `upright`, `sheetColumns`, `sheetRows`
  and `prewarm`; without them the flames are round glows.
- The imp, the rats and the ravens (in their cages, stacked, stuffed on a perch and on the roof) are stored meshes with painted skins, generated from pictures and kept one to a `.glb` with the skin inside: `openglcontext_towns.heroes.organics` places them, and
  [tools/organics/README.md](tools/organics/README.md) says how they are made.
- Zones draw what a camera can see (`openglcontext_towns.heroes.shop.sight`). The ground floor is two nodes, `interior-shop` and `interior-storeroom`. With the
  storeroom's door shut, a camera in one room is not drawn the other, and from the street only the shop is drawn; with it open, both are. The workshop draws
  the storeroom under its stair and not the shop. At the window or the open front door the shop is drawn within 6 m, and a stand-in of it from there to 60 m.
  `door-open`/`door-closed` and `store-door-open`/`store-door-closed` are the doors (`DoorControl` and `DoorControl.named(scene, 'store-door')`). As in the tavern, the engine builds
  its collision mesh once from every node, so the leaf of a door shown when the file is written is the one that collides.
- A game that places the shop in a town supplies the sun: the file carries only its own lights, so a viewer that adds a default rig only when a file has none
  needs `oglc-view --lights on` to light the outside.
- The cameras are `street`, `door`, `shop`, `shelves`, `storeroom`, `stairs`, `workshop`, `trapdoor`, `cellar`, `sewer` and `aerial`. `--no-ground` leaves out the strip of paving.
- Motion: the file carries one animation of 60 seconds, which `oglc-view` and the walk demo play in a loop. The sign's board swings on its bracket; the lamps, cages, herbs, dried bats and fish and the skeleton hang from pivot nodes and sway a few degrees, none in step with another;
  the embers and the cracks of the burning logs glow brighter and dimmer and the lights of the fires, the door lanterns and the cellar flicker three to eight times a second while the magic lanterns and the workshop's glows pulse slowly; the balance's beam rocks on its pin with its pans level; the
  workshop's clock has a pendulum (period 2 s) and seven turning wheels, the gyroscope's rings, the armillary's rings, the orrery's three arms, the smoke globe's curls, the crystal on its cradle and the automaton's chest gears turn and its head looks about;
  the still's bubbles bob, the hoist's chain sways, the emissive glass and glows breathe, and the sewer water flows along its channel. The moving parts are nodes of their own under the node that places the model (`<node>-<part>`, pivot at the point the real part turns on;
  `Frame.split`, `Model.parts`, `part_nodes`); `openglcontext_towns.heroes.shop.motion` holds what each does as data and `motion_build` makes the animation. The stuffed raven, the drapes and the furniture stand still, and nothing that collides moves.
  `--still` (`oglc-hero shop`, `demos/walk_shop.py`) writes the same nodes without the animation.

### The Cathedral of the Silver Huntress

    oglc-hero cathedral cathedral.glb --door open --wicket open
    oglc-view cathedral.glb --camera church-nave
    oglc-hero cathedral human.glb --style gothic
    python demos/walk_cathedral.py --camera church-balcony --style elvish

`oglc-hero cathedral` writes a marble church, the nunnery beside it and the walled close they stand in, to one glTF file. `--style elvish` (the default) builds the church of the elves and `--style gothic` a human
church for a setting without them. Both have the same plan, nunnery, close, doors, balconies and cameras.

The church is 52 m long and 22 m across its buttresses, white marble with fine blue veins, with two towers and a bell in the south one. The great doors are 8.6 m high, two leaves of dark oak with a wicket in the
left leaf. The nave is 10 m wide and 23 m to the crown of its vault; its parabolic arcades open on aisles below and on a balcony above each aisle, with benches for 96 of the rich, reached by a stair along
each aisle's outer wall. The main floor has no seat: a runner leads down the processional to a communion rail, three steps to the choir and two more to the altar, which stands in a half-circle apse of nine tall
lancets of stained glass (the goddess in the middle and four windows of her legend on either side), before her statue. Statues stand on the piers and in the portal; wheel chandeliers, candelabra, votive stands,
banners and a font furnish the rest.

| | `elvish` | `gothic` |
| --- | --- | --- |
| Arches | sharper, with screens of cusped tracery hanging in their heads | blunt, open |
| Piers and vault | seven slender shafts that fan into a lattice of ribs | three stout shafts, crossed ribs |
| Walls | carved in a lattice of boughs and flowers | plain fitted slabs |
| Windows | stone tracery over pale glass, the rose a wheel of twelve petals | a mullion and saturated glass |
| Balcony and communion rail | pierced screens of crossing boughs | pierced panels and turned balusters |
| Great doors | a silver tree on each leaf, under a tympanum of silver tracery | silver straps and studs, under a carved tympanum |
| Towers and roof | needle spires 62 m high over open lanterns, pale blue-green copper, a crest of leaves | verdigris spires 49 m high, blue slate |
| Light | cool lamps and pools of dappled light on the floor | candle-warm lamps |
| Statues | a goddess 3.8 m high with a white stag, veiled priestesses and acolytes | carved figures of the goddess and her attendants |

The elvish tracery is geometry at the two nearer levels of detail. At the farthest it is a cut-out picture (`alphaMode` MASK) over the windows, and the apse's windows show their glass alone. The dappled light is a blended, glowing decal on the floor; it does not
move with the sun. The elvish statues are meshes made from pictures by an image-to-mesh service and stored as one `.glb` each in `src/openglcontext_towns/heroes/cathedral/statuary/`; [tools/statues/README.md](tools/statues/README.md) says
how to make them again.

- The nunnery is a plain range of limewash and grey slate with a covered walk down its front and a second walk from the church's south door: a study hall, a larger library, a refectory, a small kitchen
  and larder on the ground floor; two rows of bare cells, the abbess's room, a washroom and an oratory above. The close holds a cloister garth with a fountain and an apple tree, a kitchen garden,
  a poultry yard with a hen house, a well, a woodpile and a washing line, inside a wall with a gate and a postern.
- The exterior of each part is three levels of detail (`MSFT_lod`), the interior shells two; a bay, a pier or a bench is one mesh shared by every node that places it. The interiors are drawn to a camera inside,
  before an open door within 14 m, and (for the church) at the cloister door; a stand-in of the nave shows through the open great doors from there to 140 m.
- A camera inside the church draws nothing outside it but what an open door looks out on; the windows and the shadow of the walls stay (`openglcontext_towns.heroes.cathedral.sight`). A camera on one floor of the
  nunnery draws that floor, and at the stair both.
- The doors are pairs of nodes, `great-door`, `wicket`, `cloister-door`, `nunnery-door`, `yard-gate` and `yard-postern`, each `<door>-closed` and `<door>-open`; the demo's keys `o`, `w`, `c`, `n`, `g` and `p`
  drive them with `DoorControl`. `--door`, `--wicket`, `--cloister-door`, `--nunnery-door` and `--gate` write them open.
- Every node a game reads carries `extras`: seats have `seat` and `reserved`, statues `statue` and `deity`, the `window-*` markers say what each apse window and the rose show.

## The hero town

    oglc-herotown build OUT                       # the tile set: land, village, palisade, fields, tree clumps and the tavern's tile
    oglc-herotown view OUT --camera gate-approach # open it in oglc-view at a named camera
    oglc-herotown cameras                         # gate-approach, lane, well, path-up, tavern-forecourt, tavern-door, cliff-base, cliff-west, cliff-east, hill-from-field, aerial, field, tree-clump
    oglc-herotown stats OUT                       # draw calls, triangles and instances of each tile and of a view
    oglc-herotown walkcheck                       # walk the causeway and try each cliff with the engine's character controller

`openglcontext_towns.herotown` composes a village of about forty generated buildings round the Wyvern's Nest, which stands on a hill with
three cliffs and one way up, inside an irregular timber palisade that follows the houses, with one gate, with a well in the middle, a smithy and a bakery, farm fields to about
400 m beyond the wall, clumps of five to ten trees across the land, and thirty-six kinds of small feature. The layout (`herotown.layout`) is data:
each building is a plot with a position, a facing, a role and a wealth, and `derive_building` makes the building, so a changed generator
or a different `--style` changes every building and moves none. `plans/HERO-TOWN.md` has the plan in metres and the counts.

The gate lane is the village's crowded quarter at night, from the gate past the well up to the stronghold, built as a tile set of its own:

    oglc-herotown slice OUT                    # the tile set, and what each tile costs
    oglc-herotown slice-view OUT --camera lane # gate, lane, yard, well, back, tavern, outside (Vulkan renderer)
    oglc-herotown slice-walk OUT               # walk it with the engine's character controller

## House interiors

    oglc-townhouse house.glb                      # the demonstration house
    oglc-view house.glb                           # starts in the street; press g to walk
    oglc-townhouse other.glb --seed 3             # another house of the town
    oglc-townhouse that.glb --id p4fd291f4f34a    # the building with this id
    oglc-townhouse forge.glb --trade smithy       # a smithy (--seed 2 draws another); bakery, butcher, chandler, potter, draper, tavern, inn
    oglc-view forge.glb --camera workshop         # shopfront, workshop and upper are the trade cameras
    oglc-townhouse --survey                       # how many of the town's buildings have a walkable inside

`openglcontext_towns.townhouse` writes one building of a town with its inside (design in `plans/TOWNHOUSE-INTERIORS.md`). The exterior is the
town generator's, with see-through windows and the front door standing open, on a piece of street. The inside is made by rules from the
building's `BuildingSpec`:

- the floor plan places a hearth on the chimney's wall, a stair with a railed stairwell and, on a wide upper storey, a partition with a
  door. The stair is a half turn 1.8 m or 1.6 m wide or, in a plan too tight for that, a spiral round a post in a well 1.6 m
  square. Every door of an outside wall keeps floor in front of it that a walker reaches. A house too narrow for a stair and a door in
  each of its front and back walls is built without the back door, and a hovel whose fireplace leaves no way to its front door has no
  fireplace;
- every storey of a house built with its inside is at least 2.5 m, which leaves headroom over a stair one storey above another;
- a house with a cross wing is planned as its main block, which stands behind the wing, and its front door is placed beside the wing;
  the wing is a room on each storey, reached by a doorway in the main block's front wall, and is furnished and walked like the rest;
- an inn has a carriage passage from the arch in its front wall to the arch in its back wall, clear of furniture, with a room each side of it
  and a door into each: the taproom, where the front door is, and a kitchen or the landlord's room with the stair. Each upper storey has a
  gallery along the stair and a row of guest rooms with a door apiece, and the top storey of a house of three is a dormitory. A lantern hangs
  on a bracket beside the arch;
- each room is a kitchen, hall, shop, workroom, store, solar, bedchamber, garret or landing, by the storey it is on and what the building is;
- a furnisher places the furniture of `openglcontext_towns.heroes.furnishings` by the rules for that kind of room, keeping a way to every room;
- the ground floor of a smithy, bakery, butcher, chandler, potter or draper is that trade's premises: a counter at the street window with
  the trade's goods and a till, the forge or oven in the fireplace's place, the trade's props along the walls and a floor to suit it, lit
  by the fire and by candles. A tavern has a bar with back shelves and kegs, tables with benches and stools, and rooms to let above;
- the walls are timber framed round the openings the outside has.

The file's cameras are `street`, `door`, one named for each room (`ground-kitchen`, `first-solar`), `stair` and `stairwell`, and for a
trade shop or tavern `shopfront`, `workshop` and `upper`, and `wing-ground-hall` and the like for the rooms of a cross wing. `--style` picks the sample town (`fantasy` by default) and `--textures` the texture directory.

Viewing needs an OpenGLContext with clustered lighting (the demonstration house has more than twenty lights). Walking needs one that applies
`OGLC_collides` to a node with `MSFT_lod` levels, so that wall candles do not block the walker.

Some buildings have no floor plan, and `oglc-townhouse` names the rule that failed: a ruin, a carriage arch that does not run through the
house, a front door that stands behind the cross wing, a storey under 1.98 m, no place for a stair or for the door from the passage into a
room, or a floor that cannot be walked round its stair. In the six sample towns (7,040 buildings) 6,984 are planned and the engine's
character controller walks every one of them from the street into every room, up every stair and back out: all but 25 of the 6,772 houses,
tenements, merchants, shops and hovels, 46 of 50 civic buildings and 191 of 218 inns, of which 8 stand behind an arcade too shallow for a
stair. 486 of the 553 buildings with a cross wing have rooms in it. A front gable or turret that reaches into the main block is cut away
where it is inside a room.

## Trade props

    oglc-trade-props trade-props.glb
    oglc-view trade-props.glb --camera smithy

`openglcontext_towns.heroes.trades` holds the props of seven trades (smithy, bakery, butcher, chandler, potter, draper and the common shop kit), 62 in all,
and 151 small goods in ten categories: loaves, joints, candles, pots in many glazes, bolts of cloth, horseshoes, baskets of apples and so on. Props and
goods are furnishings of the hero kit with three levels of detail. `scatter_goods(category, rect, stream, density)` lays goods on a counter or shelf
without overlaps, and `kit.TRADES` says which props and goods each trade has. `oglc-trade-props` writes seven shop interiors in one file with a
camera for each. Carcasses and fish are models made with the generation service and stored with the shop's in `openglcontext_towns.heroes.organics` (`tools/organics/README.md`). The list of props, the goods
API and the limits are in `plans/TRADE-PROPS.md`.

## Reviewing buildings

    oglc-town gallery samples/gallery --style fantasy --seed 12 --radius 420 --density 2 --thieves --count 500
    oglc-view samples/gallery/tileset.json

The medium build of a building (its walls and roof as a few quads) wears a picture of each wall of the full build (the front, back and sides of a building of one block; the front of one with a wing)
(`openglcontext_towns.elevation`, `HouseSpec.pictures`): the full build seen square from the street, each triangle drawn with its material's colour map,
tint and weathering at 40 pixels a metre, so the windows, shutters, timbers, balcony, door and sign are where the full build has them. A picture is made
the first time a process builds the medium build of a design, kept as `front_<design>_diff.png` beside the library's textures, and made again by the
next process; the far build flattens it to its mean colour. A baked or streamed medium tile packs the pictures of its buildings into one atlas image (`openglcontext_towns.atlas`: each picture with a 4-pixel border of its own edge, up to 4096 pixels square, the pictures reduced together when they do not fit), so its walls are one draw. Where the full build has lit windows or lamps in view, the picture has a second image of that light (`<name>_emi.png`, packed into the atlas in the same way) that the material draws as its emissive map, so a medium house shows its lit windows at dusk as the full build does.

`oglc-town gallery` builds a few hundred of a town's buildings once, as a 3D Tiles dataset with a tile for each block of fifty (`samples/gallery/tileset.json`), which the viewer streams as the camera moves and stands each as three builds in a row on flat ground: the full build,
the medium build of the walking tiles and the far build of the distant ones (`openglcontext_towns.gallery`). It takes a few minutes where a
baked town takes much longer, and it shows a difference between the levels (a missing tower, another pattern of timbers, another tone) from
one camera. `gallery.json` lists every building with its number, kind, trade, signature and the triangles of each build, and the `oglc-view`
command (`--eye` and `--look-at`) that stands in front of it; each tile also carries the cameras of its own buildings. The selection takes one building of
each distinct look in turn (kind, trade, arcade, turret, wings, annex, roof and storeys among them), so the rarest are in before any look
repeats.

`demos/walk_gallery.py` walks the gallery: it builds it if it is missing and stands in front of a chosen building (`--kind inn`,
`--building 405`, `--list` for the numbers), with gravity and collision, or flying with `--fly`.

`demos/walk_trades.py` builds a street lined with the first of each kind of building the town has (`openglcontext_towns.tradestreet`): a civic
hall, an arcaded merchant's house, an inn, a tavern, a bakery, a smithy, a butcher, a chandler, a potter, a draper and the plain kinds, each with
its sign and front facing a cobbled street, and walks it from one end (`--fly` to fly, `--no-view` to write `trade-street.glb` only).

## Squalor and darkness

`World.squalor` and `World.darkness` (0 to 1, `--squalor` and `--darkness` on every `oglc-town` command and in `plan.json`) describe a run-down
town and a sooty one (`plans/2026-11-07-squalor-and-darkness.md`). Squalor raises the dirt that rises up a building's walls (`Weathering.squalor`);
darkness darkens every colour of a building's walls, roofs and beams toward a third of itself (`Weathering.soot`), lamps and glass excepted.
The ground and the streets darken and squalor browns them with mud, and the cloth of stalls and awnings is darkened and dusted (`openglcontext_towns.grime`, applied to each
tile's vertex colours). Market stalls stand crooked and unevenly spaced, with crates and barrels left in the aisles, as the setting rises (`landmarks.stall_layout`,
`jumble` = the larger of squalor and 0.6 of darkness).
The draped cloth of a stall's awning, the sky and haze, props and the unbuilt lots do not follow either setting yet. `demos/walk_trades.py --darkness 1 --squalor 0.8` shows
it.

## Gorge towns

    oglc-town export gorge.glb --style fantasy --seed 4 --radius 230 --river --river-width 40 --gorge 25 --region 100
    python demos/walk_town.py --river --river-width 40 --gorge 25 --camera bridge

`--gorge` is the depth in metres of a cut through a plateau (`RollingTerrain(gorge=)`): the land stands level at the lips, the walls fall at
better than 45 degrees from the rim, and the river runs at the bottom, a fifth of the gorge's depth, in a channel a quarter of the width
between the rims. Plots are built on the lips, none on the walls; a plot is refused where the ground under any corner passes the world's
slope limit. Roads that descend the wall are laid as flights of steps, the bridges cross at the lip and the quays stand at the bottom.

## Coast towns

    oglc-town export coast.glb --style fantasy --seed 4 --radius 230 --coast 50 --region 85
    python demos/walk_town.py --coast 50

`--coast Z` puts a sea 700 m wide to the +z side of the town with its shore Z metres from the middle (the water begins a few metres past
that; a value inside the wall, such as 50 in a town of radius 230, makes a harbour). It is a river as wide as the sea and cut 12 m deep
(`bin.town.sea_course`), so the engine's moving water, reflections, boats and the wharf and quay code apply to it. A building with any corner of
its footprint under water is left out, and the wall is built in pieces of at most 8 m that stop where either end is over open water (all of the
points 20 m to each side wet), so it ends at the shore. Wharves are laid only where the bank stands more than a metre over the water; the flat
bank at the shore of this sea (1.3 m) has boats and a small jetty and no quay wall yet.

## Hillside towns

    oglc-town export hill.glb --style fantasy --seed 4 --radius 160 --tilt 0.5 --max-slope 1.0 --relief 6 --region 60

`--tilt` raises the ground toward +z by that much for each metre (0.5 is 27 degrees) and `--max-slope` (`World.max_slope`, 0.45 by default, held
to 0.1 to 1.5) is the steepest ground a plot is built on; at the default a slope of 0.6 has no buildings. On a 27 degree slope a town of
520 buildings has footings of 2.0 m at the median and 6.2 m at most, and roads graded at 33% at the median and 99% at most, and a stretch of a way that falls more than 20% is laid as
steps (`roadmesh.STEP_GRADE`, `RISE` 19 cm, `TREAD` 34 cm) with a timber handrail 95 cm high along each side
(`plans/2026-11-07-story-toybox.md`, section 1).

## Telling a story to a town

    python demos/tell_story.py --view

`openglcontext_towns.story` is the edit log of a town: a `TownState` is a plan and an ordered list of `Edit` records (`place`, `remove`, `rename`,
`set_world`, `add_zone`, `repaint`, `burn`, `collapse`, `restore`, `open`, `close`), and the same log on the same plan gives the same plan, so a saved game is `plan.json` and a log
(`TownState.log_json`, `from_json`). Each edit names the area it changes (`touched`) and the 48 m tiles that area overlaps (`cells`), so a
viewer builds those again and no others; an edit to the hour or a setting is the whole world. A bad edit raises `EditError` saying what
to change. `find_buildings` (by kind, trade and nearness) and `describe_building` (kind, size, storeys, doors, features) answer what a
story needs to know, and `find_path(town, start, goal)` gives the way along the roads and its length, round any barricade a story has placed (or an `EditError` saying a barricade closes the way). `tool_definitions()` lists the edits and
queries as tools (a `name`, a `description` and a JSON Schema `input_schema`) for an LLM harness to register, and `call_tool(state, town, name, arguments)`
runs one: an edit returns the new state and a sentence, a query returns the answer, and a call that cannot be made returns the state unchanged and a
message saying what to change. `burn` leaves a building's walls standing blackened under the rafters of a roof that is gone, `collapse` leaves its first storey as a roofless
shell with rubble inside, and `restore` puts it back (`HouseSpec.state`, `openglcontext_towns.ruins`). A building's id comes from its plot, and an
edit to the world or its zones can change the plots, so the edits that name a building follow the ones that change the map.
`open` leaves a building's front door open by `amount` (0 to 1, 1 by default: the leaf swung in on its hinges with the doorway dark behind it, `HouseSpec.door_ajar`) and `close` shuts it.
`building_locator(town)` is the `locate` of a `TownState` that gives those edits their bounds. A feature of a kind the tile builder has no model for (church, castle, townhall, guildhall, market, barricade and gibbet have; a barricade's `size` is its width across the street and its `angle` turns it to lie across the way) is kept in the plan and
draws nothing. `story.tell(state, edit, tiles, node)` applies an edit to a running world: `TownTiles.retell` builds from the new plan from then on and
`GeneratedTiles.invalidate` drops the tiles the edit touches, which are made again as the camera is near them while every other tile stays
(`TownGeometry.retold` shares the built parts, so buildings that did not change are not made again). `walk_town.py --story-every 20` tells
the built-in story one edit each 20 seconds while you walk (`viewer.view_town(story=, story_every=)`). `demos/tell_story.py` plays a log, prints each edit's area and tiles, and exports the town before and after.

## A town as 3D Tiles

    oglc-town bake samples/tiles-fantasy --style fantasy --river --extent 130
    oglc-view samples/tiles-fantasy/tileset.json

`samples/make-samples.sh` bakes the sample towns: the fantasy town at three sizes (`tiles-fantasy-hamlet`, `tiles-fantasy`,
`tiles-fantasy-city`), a packed one (`tiles-fantasy-packed`, density 3) and the other styles.

`oglc-town bake DIR` writes the town as a 3D Tiles 1.1 dataset: `tileset.json`, a `tiles/` folder with one `.glb` per tile
and a `tiles/textures/` folder the tiles name their pictures in by relative path, so a tile holds geometry only. The ground is cut
into `--cell` metre squares out to `--extent` metres from the origin and the cells are grouped in a quadtree: a cell is a tile of its
full detail, each 2 by 2 group of cells is a tile of the walking detail of all four, each 4 by 4 group a tile of walls and roofs,
and each tile is drawn in place of the tiles under it until the camera is within `--mid` metres (default 60, groups of four) or `--near`
metres (default 25, cells), measured for a 1080-line window; a smaller window refines nearer, at the viewer's screen-space error of 16 pixels. The distant tiles are out of the shadow maps. Materials that differ
only in colour are written as one primitive with the colour in the vertex colours, because a viewer pays for each primitive it
draws (`openglcontext_towns.consolidate`). The country beyond the town and the river are one more tile. Awnings are the draped sheets;
they are written with the tile's other triangles, one primitive for each fabric; `--simulate-cloth` writes each as a node tagged for the
engine to step as a soft body, which costs a draw and the physics service a frame's time for every awning in view. The baker needs the `openglcontext-editor` package.

The tileset names the camera a viewer opens at (`asset.extras.camera`, an eye and a target in metres): standing on a main street
about 70 m from the market, else in the market, at eye height above the graded road, so the walk starts in the town. `--eye` and
`--look-at` on `oglc-view` open elsewhere.

`bake` also writes `tileset-day.json`, `tileset-dusk.json` and `tileset-night.json`: the same tiles under a root document with that hour's
sky, light and haze in `asset.extras.environment` (`openglcontext_towns.moods`); `tileset.json` is the one for `--mood`. Open one with
`oglc-view samples/tiles-fantasy/tileset-night.json`. The sky, light and haze are the hour's; lit windows, lamp glow, light pools and wet paving are
in the tiles of the `--mood` they were baked at, so a night town to walk is baked with `--mood night`.

The light of a night town's lamps (the posts along the main streets and streets) and lit windows is baked into the tiles' vertex colours
(`openglcontext_towns.nightlight`): each vertex within 15 m of a lamp, or 9 m of a house's lit windows, is brightened in the lamp's warm colour by
the cosine of its angle to the lamp and a falloff to nothing at that reach, so a street has pools of light on its cobbles and on the
walls beside the lamps and is dark between them. The engine lights a frame with eight lamps at most, which a street does not fit in. The
light has no shadow and no highlight; a lamp lights the tiles beside its own, since each tile reads the lamps within reach of its edge.

`oglc-view` opens the dataset at the camera the root names (`asset.extras.camera`).

`oglc-town bake` also writes `walk.json`, the eye positions of a walk of about 900 m along the town's streets (`openglcontext_towns.walkroute`):
it starts by the market, takes the ways it has walked least and goes straight on where it can. `oglc-town walk-route OUT.json` with a
bake's town options writes one for a dataset already baked, and `oglc-view town/tileset.json --walk-route town/walk.json` walks it
(`--walk-length` and `--walk-speed` set the length and the pace). `tools/walkthrough.py` in the workspace walks every sample at 3840 x 2160
with session telemetry and judges the frames.

The viewer chooses a tile's detail by its error in pixels (`--sse`, 16 by default), so a 3840 x 2160 window refines at twice the
distance of a 1920 x 1080 one and draws about twice the shapes: 537 against 271 in an arcade street, at 20 us of Python a shape.
`--sse 32` at 3840 x 2160 selects the tiles a 1080p window does, and takes the frame from 18.1 to 12.4 ms on a Radeon 8060S.

`oglc-town view` walks the same town from the generator instead, on the ground with the buildings solid, and draws grass and
small flowers over the open ground from the forest demo's baked cover (`--fly` flies, `--no-grass` leaves the grass out).

### The river's reflection as a probe

A stretch's reflection of the town is a second draw of it. `oglc-town river-probes DIR` (or `oglc-town bake ... --river-probes`) replaces
that draw with a probe: for each mood the dataset has a `tileset-<mood>.json` for, it opens the baked town in an offscreen GL context,
streams the whole town in around each stretch, and captures the town from a point 0.4 m above the middle of the stretch's water into six
faces of scene-linear radiance. It writes `tiles/river-<k>-<mood>.hdr` (a Radiance picture, 256 texels a face by default, `--size`),
`tiles/apron-<mood>.glb` (the apron with each water tag naming its probe, its capture point and the half-size of the box it is read
through) and points that mood's tileset at the new apron. `tiles/apron.glb` is left as baked. The box is the stretch's bounds with a margin
of 35 m across the water and 30 m up (`--margin ACROSS UP`); near banks move across the water as the viewer does, and a bridge over the
stretch is placed by the box and not by where it is. The probe holds the town as it stood at capture, in the mood's light. A stretch with
a probe is drawn no view of the scene, so `reflectionRange`, the zones above and `--no-reflections` have nothing to decide for it; an engine
that cannot read the file draws the stretch's reflection as before. See the engine's `docs/reflections.rst`.

## Streets and lots

A town's streets follow one of two layouts. A radial town has routes from its gates to the market, with ring streets crossing them
at a fixed distance from the market and a street between two routes that are far apart; the routes follow the ground
(`openglcontext_towns.routing`) and a ring is left out where the ground would send it a long way round. A grid town has straight streets
turned a little from the compass, the four round the market main streets, stopping at a landmark's ground, and every second
one stopping at a river. A way that ends within 5 m of another is taken onto it, so the two make a junction. A street runs along
each bank of a river, 4 m back from the water, so a street that reaches the river ends on it; a way that crosses the river is a
bridge. A stretch of way that ends in nothing (no other way, no gate, no landmark's entrance, not within 8 m of the wall or in
water) is cut back to the last place it meets another way, and a way that meets none is left out; a road the plan draws is kept as drawn.

Buildings are fitted to the lots the blocks give them. A lot too narrow to build on joins its neighbour, a plot that runs into
those either side at a corner is narrowed from that end, and a building that would stand over a road or another building loses its
wings, then stands back from the frontage, then is made narrower on either side, and is left out only when the narrowest version
would still overlap. A block with less than a fifth of its ground built on and at least 260 square metres is a public square (`Town.squares`): paved to a kerb,
with a well, a fountain or a tree in the middle, trees at a few corners, benches, a lamp and, where there is room, a few market stalls (`yards.block_square`).
A plot with no building is a garden, an orchard or a work yard, fenced on its sides and back and along the
street with a gate; a few are left as ruins or scrub. Behind a house the yard is fenced, with a paved or earth strip where it is
shallow.

## Density

`--density` (`World.density`) runs from 1, the open town, to 3, a packed city; a value outside that range is held to it. At 1 houses
have gardens and orchards behind them, trees stand in the verge, plots are left open and the ground between the houses is grass.
As the density rises:

- the streets lie closer, plots are cut narrower and as deep as the block allows, and blocks are cut by lanes sooner;
- houses stand on the edge of the street with no gap between them and are built back to the rear of the plot, rise a storey or two
  higher (to four storeys, five on a plot 6.5 m wide or more), and lose their wings and cross wings;
- streets are 1.4 m narrower and lanes 0.8 m narrower, with a thinner verge; the main roads and the wall's walk keep their width;
- blocks as thin as 8 m and as small as 250 square metres are kept, where an open town drops those under 12 m and 500;
- a lot is built on whatever its shape, the house made narrower or shallower until it fits;
- the yard behind a house is a paved court or work yard, the garden, kitchen and orchard kinds weighted out, and street trees,
  flowers, brambles and ruins are left out;
- the ground inside the wall is trodden earth and gravel, so the grass cover has nothing to grow on.

The town's density is raised toward the middle (`Fields.crowding_at`): at density 2 the core is crowded and the edge half so. A thieves'
quarter is crowded to at least 0.75 of the way to packed whatever the density. At 3 the only open ground is a major road or a public
square. Some lots whose shape the street corners cut away stay without a building; they are paved courts. The ways of a thieves' quarter and
of poor ground bend sideways by up to 1.6 m at each vertex (`streets.wobble`), and a crowded town's ways keep more of their bends.

## Roads

The roads are one graph (`Town.road_graph`): every main way, street and lane, and the lanes the blocks are cut by, each once and none
across the market square. A lane cut through a block ends at the block's edge, a verge short of the way beside it; `join_ends` carries
it on along its own direction, up to 9 m, to that way's centreline, so the lane and the way share a node and meet in a junction. Each way is offset to its width either side of its centreline, the ways that meet are trimmed to one
border with a polygon over the junction, and a stone kerb runs along the border, laid only where the ground outside it is not paved by another way, so the paving of ways that
overlap is one surface edged by one kerb; a way that ends in nothing ends in a square kerb
(`roadnet.build_surface`, `roadmesh.mesh_roads`, `Town.road_surface`). A road is crowned at the middle. Each way has a level along it taken
from the ground across it: the mean of the ground at its two edges where that is level from side to side, and near the
lower edge where it falls away. The ground is cut or filled to that level beside the road (`RoadGrading`, `TownGeometry.height`),
so buildings, footpaths and props follow the ground the road lies on, and a stone retaining wall holds the ground back on the upper side
unless a building stands at the edge. The ground mesh is sunk 0.22 m under a road's surface. A building whose footprint
lies over a way is not built, and its plot is left as open ground. A dusk or night town has wet cobbles on every street.
Along open ground beside a street there are low walls, hedges and fences in runs with gaps for gates; unbuilt plots grow brambles or
hold a ruin or a few boulders, and trees stand in the verge of streets and, less often, of lanes. A boulder is one of eight stones of the engine's `natural.stone` for its
material, built once and placed with a turn and a size.

A road that reaches the wall away from a gate stops 6 m short of it (`streets.stand_off_wall`) and ends at a flagstone landing and a flight of
stone steps up the wall's inner face to the wall walk (`fortifications.wall_stair`): 0.19 m rises and 0.3 m treads along the wall, a solid
block of stone under each tread, and a parapet along the open side. The flight runs to the side with room for it, away from buildings
and towers.

A bridge is a stone structure: side walls over segmental arches, a vault the width of the bridge under each, and a parapet along the
roadway. The roadway meets each road a hand's breadth over its crown and arches up between them; a bridge carrying houses is level.
Ways that meet in the water and continue each other are one bridge, and ways that leave a meeting point the same way share one deck.

## Rivers

`RollingTerrain(river=...)` cuts a channel along a polyline with level banks `bank_height` metres above the water (1.7 m by default,
between five and six feet), blending into the hills over three times the channel's half width. Bridge decks stand at the height of the
road meeting them, so an arch has about a metre of headroom over the water. The river is written as stretches of about 100 m, each a sheet of water with its own bounds and a `reflectionRange` of 150 m (`engine.river_meshes`): a stretch reflects the town, a second draw of it, only for a viewer within that range, and is flat water showing the sky elsewhere. Within that range the apron also carries `OGLC_zone` boxes naming the stretches (`openglcontext_towns.reflectionzones`): for a viewer at each of three heights above the ground, the 6 m squares from which a point of the water is in line of sight past the ground and the buildings (taken at their storeys' height), grown by one square and merged into boxes, and one box over the extent for a viewer above 30 m. A viewer outside every box sees the river reflect the environment probe and not the town; the engine draws no reflection for it. The bake, `oglc-town export` and the streamed apron write them. A wharf (`waterworks.wharf`) is a timber quay with its deck
0.9 m over the water, and where the bank behind it is higher than the deck a flight of stone steps (19 cm rises, 34 cm treads) leads
down to the middle of its landward edge. A walled town leaves out the wharves and boats where the bank stands less than a metre over the
water (`tiles.LOW_BANK`): the wall shuts the river in and a boat has nowhere to go from there.

## Kinds of building

A plot's frontage, wealth and nearness to the market choose what stands on it: hovels, tenements and houses, shops, merchants'
houses, inns, and halls of stone with steps, a pediment and on some a clock cupola. A house may have a rear wing, a cross wing at
the frontage with the main block set back beside it (an L in plan), a gable bay, a turret, a porch over the door, or an arcade of
round arches on columns across the ground floor with the upper floors carried over a covered walk. About a fifth have a lean-to annex
against the back wall (one storey, under a single slope that meets the wall below the eaves, with a window and often a door), some have a
bow window on the ground floor beside the door, and a stone ground floor often has its doorway set back 0.6 to 0.9 m into the wall
(`annexes.lean_to_annex`, `HouseSpec.annex_depth`, `bay` and `recess`). Crowded ground has no annexes. Inns take one of four shapes: a coaching inn with a carriageway through the front and a wing along each side of the yard, a galleried inn, a corner inn with a stair turret, or the plain block. Shops and some houses carry a
trade: a bakery, butcher, chandler, potter, draper, smithy (a glowing forge behind an open front, an anvil and a quench barrel
outside) or tavern (a table and benches, barrels), each with a blade board on an iron arm, square to the wall so it is seen along the
street: 0.7 m across and 0.8 m tall, with the trade's picture on both faces (`trades.pictogram`: a loaf, cleaver, candle, pot, anvil, bolts of cloth,
a mug or, for an inn, a key), and goods on the footpath. A painted board 0.6 m tall and up to 1.6 m across (`trades.trade_board`, the same
picture on the trade's colour) faces the street, on the wall above the jetty beam, under the eaves of a one-storey front or, where a balcony covers the upper wall,
hung between the balcony's posts. `walk_trades.py --camera bakery` stands across the street from one
front of the trade street. `walk_town.py --camera inn` stands in front of the
nearest inn.
`openglcontext_towns.compose` builds a building from its volumes and `biography.footprints` lists them, so clearance from roads, overlap
tests and the walker's colliders follow the plan the walls make.

## Repeated parts

Ordinary houses (hovels, tenements, houses and shops) are drawn from a few designs: houses of one kind, width and height
are copies of one of `designs` patterns (a pattern also fixes the roof form, the ridge direction and whether the house has a wing, a gable bay or a turret) (`World.designs`, 6 by default; 0 gives every house its own), and neighbours on
one frontage take different patterns. A town of 1,500 buildings is about 270 designs. Landmarks, inns and merchants'
houses are one-offs.

Each design, and each stall, barrel, leaf clump, lamp post and planter, is built once in its own frame and placed by one
array transform wherever it stands (`ComponentCache`, `Frame.part`, `MeshBuilder.place`). Built parts are kept in
`$OPENGLCONTEXT_TOWNS_COMPONENTS` or `~/.cache/openglcontext_towns/components`, in a folder named for a digest of the generator's source
and a file named for a digest of the part's description, so a run after the first reads what the first built, and a change
to the generator never reads back what an older one made. Folders of older digests are not removed. A building's
description is its house, its age and its style; the stream that seeds its weathering and its texture offsets comes from
that description, so two buildings with one description are the same mesh. `oglc-town view --no-cache` builds everything again.

`oglc-town plan out.png` draws the plan as a map and `oglc-town save plan.json` writes it as a
document that can be edited and read back with `--plan-file`.

## Layout

| Module | Contents |
| --- | --- |
| `rng`, `geometry`, `noise`, `terrain` | the hash-keyed random source, polygon operations, noise, ground |
| `plan`, `fields`, `routing`, `streets`, `graph`, `blocks`, `plots`, `biography`, `town` | the plan and its stages |
| `meshbuilder`, `materials`, `kit`, `textures`, `engine` | meshes, materials, the Poly Haven texture sets, the engine adapter |
| `parts`, `house`, `gothic`, `church`, `props`, `dressing`, `yard`, `yards`, `outbuildings` | the building kit |
| `roads` | road levels along each way, the ground cut or filled to them, and the sink that keeps the ground mesh under the surface |
| `bake`, `cover`, `walk`, `leafcards` | the town as a 3D Tiles dataset; grass over open ground; building colliders for walking; foliage card pictures |
| `components` | built parts kept in memory and on disk, placed by transform; ordinary houses drawn from a few designs (`biography.pool_designs`) |
| `scenery` | lamp posts, planters, fountains, rocks, ruins, plank walkways and stone embankments |
| `cloth`, `groundtex` | cloth sheets for the engine's soft bodies (awnings, valances); the ground painted block by block from the ways, buildings and noise |
| `roofs` | roofs grown from an outline: a plane per edge, the lowest wins; gable, hip, half-hip and gambrel |
| `facades`, `rivers` | painted facade bays for distant houses; a river's course and width for the engine's water ribbon |
| `roofline`, `lived` | gutters, downpipes, cornices and quoins; colonnades, outdoor kitchens, trade workshops, washing lines and ladders |
| `landmarks`, `fortifications`, `waterworks`, `alleys`, `interior` | market, walls, wharves and bridges, covered lanes, rooms |
| `plants`, `trees` | the engine's baked shrubs, flowers and maples as mesh geometry |
| `tiles`, `streaming`, `viewer`, `overlay`, `planmap`, `views` | the town as geometry, as streamed tiles, the window, the plan overlay, the plan map, saved cameras |

Every building, yard and prop draws its random numbers from a stream keyed by its place in the
plan, so changing one plot changes only that plot.

Shrubs and flowers are the engine's baked cover species, read from `$OPENGLCONTEXT_TOWNS_PLANTS` or
`~/.cache/openglcontext_towns/plants` (one folder per group, each holding the `cover.json` and card pictures that
`oglc-bake-plants` writes). Trees are the four maples of the forest demo, read from `$OPENGLCONTEXT_TOWNS_TREES` or
the installed `openglcontext_forest_demo` assets. A town built with neither folder uses lumps of foliage.

Textures are Poly Haven CC0 sets, fetched by `oglc-towns-textures all`.

See `plans/2026-11-06-medieval-city-generator.md` in the OpenGL-dev workspace for the design.
