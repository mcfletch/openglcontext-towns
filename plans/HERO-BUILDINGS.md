# Hero buildings

Single buildings made to be walked into and used as stages: public and commercial first. Each has a history that every
part of it carries, wear and build-up throughout, an exterior in three levels of detail, an interior in three more,
furnishings modelled once and placed many times, and zones that show the interior only to a camera that can see it.
The code is `opengl_towns.heroes`; `heroes.tavern` is the first building.

## The Wyvern's Nest (tavern)

### History

A border keep of the old marcher lords: a round drum tower with walls 2.5 m thick at the foot, built of fieldstone
gathered from the river meadows. Wyverns broke the top of the tower in a siege a generation back and then nested in
the stump; the town let it stand empty. Torvald Hask, a sellsword who had come home with a bad knee, cleared the nest
with his wife Mirelle, a thief by her first trade, and bought the ruin for the price of the work. They roofed the stump,
made the old great hearth the tavern's hearth, the fallen beams its ceiling timbers and the fallen stone its
chimney, and rebuilt the upper tower in timber with large windows where the broken wall let the weather in. Their
son Pip was born in the tower. The inn is named for what they found in it: a wyvern on a nest of sticks is on the sign,
a wyvern's skull hangs over the door, and the glyphs cut into the door are the wards the wyverns' last survivor
is said to have been afraid of. The family's room upstairs and the dormitory in the stable's loft each have a way out that the guests do not know about: the thick old wall
still holds the stair the keep's garrison used, and a shaft in the stable's corner leads from under the eaves of the loft to a low door in its rear wall.

What carries the story:

- the lower tower is original fieldstone, with no windows at the bar level and an arrow slit through the back of each alcove; the
  mezzanine has six windows cut through the wall with a beast of the siege in stained glass in each (dragon, wyvern, serpent, wolf,
  basilisk, griffin: `glass_*`); the break is visible
  at the second storey, where stone gives way to timber and plaster, and a scorched streak runs up the outside from the
  break;
- the doors are a pair of oak leaves, iron-banded, with a ward glyph cut into each, under a carved tympanum in the porch arch (`door_glyphs`);
- the ceiling timbers are the fallen beams of the keep, relief carved and runed (`relief_*`, `relief_band`);
- the hearth is the keep's great hearth; its lintel is a single stone with the lord's arms worn nearly smooth;
- the floor is worn to a trough along the route from the bar to the door and round the hearth;
- the stair treads are dished, the bar top is polished along its front edge and ring-stained, the settles' arms
  are darkened by hands, the door's lower rail is scuffed by boots.

### Site plan

Metres. Origin at the centre of the tower on the ground, +y up, +z toward the street, the front door on +z, +x to the
right of someone facing the door from the street.

| Part | Where |
| --- | --- |
| Street | along z = +27; cobbled forecourt from z = 13 |
| Tower | centre (0, 0); inner radius 9.5, outer radius 12.0 at the foot (the face leans in 0.25 m over the first storey) |
| Front door | at +z, through the wall; doorway 2.2 m wide and 2.7 m high with two leaves of 1.09 m, set 0.75 m back from the face under a 3 m porch arch |
| Annex (two private rooms, a corridor, store above) | x 10 to 22, z -5 to 5, against the east flank; passage through the tower wall at +x |
| Stable (two stalls, tack nook, hayloft) | centre (-16.5, -11.5), 10 by 5.5 m, rear west; stall doors face +z |
| Curtain wall | fieldstone, 2.8 m to the coping, 0.8 m thick, centre lines x -21.8 and 22.4, z 23 (street front) and -51.5; piers 1.3 m square every 8 m and at every corner; the east side starts and ends on the annex's corners (z 5.4 and -5.4), the west side on the stable's (z -7.85 and -14.6), so the annex and the stable are part of it where they stand |
| Gates | street gate at (0, 23): ashlar piers and a round arch, 4.4 m clear, iron-bound leaves standing open, a lantern on each pier; rear gate at (0, -51.5) where the garden's board path ends, 2.8 m clear; a postern at (22.4, -20) |
| Forecourt | cobbles x -11.5 to 11.5 from the tower to the gate, carts' ruts and puddles from the gate; hitching rails at (+-9, 16.2) and (+-10.5, 21.7), mounting blocks at (-6.2, 16.9) and (6.4, 20.6), a stone trough and pump at (-15, 17.5), hay at (-14.8, 21.2); the signpost stands in the street at (-5.3, 24.4) |
| Before the stable | a rail at (-18.8, -4.8), a plank trough, feed sacks and a hay rack on the west wall; the strips 2 m deep along the stable's front (z -8.3 to -6.2) and behind its rear wall (z -16.4 to -14.2) are kept clear |
| Woodyard | woodpile against the stable's east gable (-10.1, -11.3), chopping block (-6.6, -12.8), drying stack (-8.6, -17), round logs (-4.2, -17.8), barrow (-5.2, -15.3); hen coop (-15, -18.8) |
| Rear court | z -9 to -23 between the stable, the woodyard and the garden gate; a kennel at (8.4, -14.8) and a washing line at (12.5, -19.5); the 3 m square at the tower's foot at -110 degrees stays clear |
| Vegetable garden | x -17 to 17, z -22 to -48, fenced, gate at (0, -22); its board path runs on to the rear gate |
| Signs | the hanging sign on the porch's right pier (arm at 3.9 m), the wyvern skull on a corbel in the arch above the door, the signpost outside the gate |

### The common room

- Floor at y = 0, ceiling at y = 5.2 (the underside of the timbers).
- Centre: a double-sided hearth of heavy stone, 3.4 m (x) by 2.2 m (z), a fire opening on +z and one on -z, a
  common flue rising through the upper floor and the roof. The stew pot hangs on a crane inside the front opening.
- Around it a gap 1.5 m wide where the cooking pots, the stew crane, the spits and the bread oven stand.
- Round that, a walking lane 1.2 m wide where the bartender and the cooks go, and the bar counter at its outer edge, with
  a hinged flap at each end. Kegs on cradles stand on the counter with taps toward the customers. A jobs board stands at
  the counter's end by the door.
- Between the bar and the wall: ten trestle tables with a bench each side, a ring of sixteen timber columns 1.5 m from the wall
  (radius 8.0), and in the wall, alcoves 1.75 m deep with velvet curtains, a settle and a small table.
- Radial timbers, from the hearth's stone to slots in the wall, carry the upper floor. They rest on the column
  ring and on a ring beam.
- A gallery 3 m wide at y = 2.9 on the column ring and corbels, rail 1.0 m, reached by a wide stair along the
  wall just inside the door; a stair in the thickness of the wall leads from it to the upper floor.

- The keeper's harness and axe over the bar and Mirelle's leathers on the far side of the stack were built (boards on the stack's two
  ridges, lit by a candle each) and taken out: the stands read as a game of twenty years ago. A replacement needs figures and
  armour modelled with smooth shading and real garment shapes, which `MeshBuilder` does not give; the commit that held them is `8befda1`.

### Above the ceiling

- Upper floor at y = 5.35 round the chimney stack, five rooms in wedges between radial partitions at -105, -35, 40, 112 and 176 degrees, each with a door near the
  stack so that the rooms can be walked through in a ring. Stone wall to a ragged top (8.45 to 9.6 m) in the five surviving arcs; timber and plaster infill with large
  casements between them, to the eaves at y = 10.8; a conical roof over a ring of rafters. The surviving arcs have arrow slits through the wall 7.0 to 8.2 m up, 0.22 m
  wide outside and splayed to 0.9 m inside (`TavernPlan.upper_slits()`, one or two to an arc, kept 8 degrees from partitions and doors).
- The rooms by role, in the order of the partitions: the family's quarters (-105 to -35), two guest rooms (-35 to 40 and 40 to 112), a third guest room (112 to 176) and the landing of the stair in the wall with
  the staff's room (176 to -105). The furniture is data in `heroes.tavern.rooms`; the tests check that every piece is inside its room, that none overlaps another and that a walker 0.6 m wide reaches the doors, the
  beds and the hidden door.
- The family's room holds Torvald's, Mirelle's and Pip's things, crowded and lived in: a carved double bed with a patchwork quilt in the bay with its footlocker, the boy's
  trundle bed and toys on layered rugs, Mirelle's pegboard of daggers, lockpicks and a hooded cloak with boots below, a dressing table and mirror, a map table with a hand-drawn map, a weapon stand with a worn shield (a wyvern's scale nailed
  to it) and a spare bow, a bookcase of ledgers with a wyvern's claw and fang, a dresser, a small iron stove against the stack with its pipe, an armchair, a cat's basket, herbs and a line of laundry. The room holds 20 pieces.
- The hidden way from the family's room (`heroes.tavern.secret`): the door is a carved oak bookcase in the stone arc at -99.5 degrees, a twin of the bookcase in the bay; the carved wyvern's eye in its frieze is the latch, its free edge is
  rubbed pale and the boards in front of it are scuffed in arcs. Behind it a passage 0.7 m through the wall, a landing and a corridor 0.9 m wide lead to a round shaft 1.9 m across at -110 degrees (axis at radius 10.65) with a newel, 32 steps of 0.167 m
  winding two and a quarter turns (head room 2.17 m, 0.24 m going on the walking line, 0.77 m of tread) and a low postern 0.8 by 1.85 m in the outer face, faced in fieldstone with a seam round it and one polished stone to push. Each door and each postern is a pair of nodes, `secret-family-door-closed` and `-open`,
  `secret-family-postern-closed` and `-open`; `DoorControl.named` and `secret_doors` find them in a loaded scene.

### Annex, stable, yard

- Annex: ground floor of fieldstone, upper floor timber and plaster. Two private rooms, each with a table, a settle, and
  a hatch to the corridor for service; a store above with a hoist door.
- Stable: fieldstone to 1.3 m, timber above, thatch; two stalls with half doors, a tack nook, and the common sleeping loft: five beds and a straw pallet under the thatch with a 0.8 m aisle (the thatch leaves 0.74 m clear at the edge of a bed and 1.8 m over the aisle), a trestle table and bench
  in the dormer, a footlocker, two peg boards with cloaks and packs on the west gable and boots under the beds; a washing trough below. Casements of clear leaded glass in the middle of each gable; the way up is the ladder to the hatch in the tack nook.
  The hidden way down (`heroes.stable_loft`): a trapdoor in the loft's boards at the rear corner, camouflaged with hay, over a plaster-walled shaft 0.8 m square with a ladder of ten rungs; at its foot a low stone-faced door 0.7 by 1.15 m through the rear wall, 3.9 m
  from the stable's middle, so at world (-12.6, -14.0) facing -z, with 2 m of ground kept clear behind it. The nodes are `secret-dormitory-door-closed` and `-open` (the trapdoor) and `secret-dormitory-postern-closed` and `-open` (the rear door).
- Woodyard: a stack 4 m long and 1.8 m high under a lean-to against the stable's east end, bundles of kindling, a chopping block with an axe in it, a saw horse, a crosswise drying stack, fifteen unsplit rounds on skids and a barrow of split logs.
- Court: the curtain wall (`heroes.court`, `court_wall`, `court_gate`), the places to tie and water a horse (`court_tack`), the signs (`court_signs`, `artwork_signs`) and the ground (`court_ground`).
- Garden: raised beds in rows, cabbages, leeks, onions, carrots, bean teepees, a pumpkin patch, a herb bed, cold
  frames, a scarecrow, a compost heap, a rain barrel, bee skeps, a wattle fence and a gate.

## Levels of detail and visibility

| Part | Levels | Chosen by |
| --- | --- | --- |
| Exterior (tower, roof, annex, stable, yard) | L0 near, L1 medium, L2 far (walls and roofs) | `MSFT_lod` with screen coverage |
| Interior shell | L0 full, L1 without small relief, L2 | `MSFT_lod` |
| Furnishings | 3 levels each, one mesh shared by every placement | `MSFT_lod` per placement |
| Room stand-in | one lit box per room, a back wall with a glowing hearth | zones |

Zones (`OGLC_zone` with `KHR_node_visibility`) decide what is drawn:

- the interior (shell, furnishings, lights) is drawn for a camera inside the building and for no other;
- with the door open, a zone in front of it shows the interior within 14 m and a zone beyond it, to 70 m, shows the
  room stand-in instead; both zones are children of the `door-open` node, which starts hidden, so a closed door shows
  neither;
- the closed door and the open door are two nodes; the application shows one and hides the other.

## Status

Built on branch `hero-buildings` (this repository) and `hero-writer` (openglcontext, merged first: the document uses
`SceneNode.visible`, `.light`, `.zone`, `.lod`, `ZoneNode.shows`, `.hides` and `.lights`, and `PunctualLight`).

| Module | What it holds |
| --- | --- |
| `heroes.masonry` | round walls with gaps, reveals, stairs, niches, surfaces of revolution |
| `heroes.tavern.plan` | the dimensions and the angle of every opening, column, alcove, arrow slit, upper slit, hidden route and table |
| `heroes.tavern.tower`, `annex`, `upstairs`, `inside`, `hearth`, `door`, `standin` | the architecture |
| `heroes.trim`, `tavern.inside_trim`, `hearth_trim`, `framing`, `exterior_trim` | mouldings swept along paths, the finish of every wall, opening and join; timber-framed faces with plaster panels |
| `heroes.furnishings_iron` | torches, fire baskets, firebacks, firedogs, hooks, door furniture and other forged pieces |
| `heroes.tavern.layout` | every furnishing and lamp as data |
| `heroes.tavern.build` | the document: levels, zones, door, lights |
| `heroes.furnishings`, `grounds`, `stable` | 49 furnishings, the stable, woodyard, garden and yard pieces, each in three levels |
| `heroes.court`, `court_models`, `court_wall`, `court_gate`, `court_tack`, `court_signs`, `court_ground` | the court as data (wall pieces, spots, keep-clear patches), the models of the wall, gates, horse furniture and signs, and the ground |
| `heroes.artwork` | the pictures drawn in code: fieldstone, floor, bar top, carved reliefs, tapestries, velvet, the wyvern sign and the gate board, notices |
| `heroes.doorcontrol` | opens and shuts the front door and the hidden doors of a loaded scene |
| `heroes.tavern.secret`, `secret_nodes`, `heroes.stable_loft` | the hidden stair of the family's room (shaft, steps, corridor, doorway, postern, the bookcase and the stone leaf) and the stable's loft (gable windows, shaft, trapdoor, rear door, beds); the nodes and zones of every hidden door |
| `heroes.tavern.rooms`, `furnishings_family`, `furnishings_dormitory`, `artwork_rooms` | where the upper rooms' furniture stands; the family's pieces and the loft's; the quilt, rugs and map |
| `heroes.artwork_leather` | stitched and studded leather in three dyes |

Triangles (finest to coarsest): exterior 56,400 / 21,600 / 3,500; interior shell 63,300 / 32,200; stand-in room 680; stable 10,400 / 4,900 / 78; garden
116,800 / 18,700 / 270; trestle table 2,000 / 570 / 32. The GLB is 132 MB, about 78 MB of it embedded pictures.

Known limits and open items:

- The engine builds collision from every node, shown or not, so the leaf of the door that is hidden at write time does not collide and the
  state a building is written in is the one walked; the door animates visually and in its zones when toggled at run time, and its leaf collider does not follow.
- Upstairs rooms and the common room share one mesh at two levels; a room's detail does not change from room to room.
- The hidden doors follow the front door's rule: the leaf shown when the file is written is the one that collides, and a door toggled at run time changes its picture and its zones, not its collider. The postern is stone-faced and set 8 cm behind the
  outer face; the tower's plinth is cut at each postern and the shut leaf carries the plinth's stone across, so a shut door leaves no notch. The loft's trapdoor stands up about its south hinge and its leaf is 0.8 m, which the thatch over the corner allows (1.0 m clear).
- Stair steps wind inside a round shaft: the walker's collision against 32 wedges is the engine's step logic (0.167 m rises), and the tread is 0.77 m clear for a walker 0.6 m wide.
- The garden's wattle fence reads as rails from a distance; the pots and bellows are plain.
- The pictures are embedded in the file; a version with the pictures beside it, or compressed (`KHR_texture_basisu`), is a smaller file.
- Interior walls upstairs wear the plaster picture at one scale.
- Other hero buildings (a smithy, a chapel, a market hall, a guildhall) reuse `masonry`, the artwork module and the furnishing registry.

## The magic shop

A narrow street building opening straight on the pavement: no grounds, a strip of paving 2 m deep in front, party walls left and right. Branch
`hero-magic-shop`. The building's frame has its origin on the frontage's centre line at ground level, +z toward the street, +x to the right of
someone facing the door, y up; the ground floor's front wall stands on `z = 0` and the building runs back to `z = -11.5`.

### Site plan

`heroes.shop.plan.ShopPlan` is the data: footprint 7.0 by 11.5 m, party walls 0.5 m, front stone 0.6 m, rear wall 0.5 m.

| Level | What | Heights (from the ground) |
| --- | --- | --- |
| 0 | Shop 6.0 by 4.7 m at the front, partition 0.3 m, storeroom 6.0 by 5.4 m behind it | beams at 2.9 |
| 1 | The workshop and living quarters, one room 6.0 by 11.2 m; the front overhangs 0.45 m | floor 3.3, beams at 6.1 |
| 2 | Attic in the roof, reached by a hatch and a folding ladder; its front gable overhangs a further 0.4 m | floor 6.3, plate 6.5, ridge 10.4 at 48 degrees |

- Ground floor: dressed ashlar. The front door (1.3 by 2.35 m, centre x = 1.2, runed) and the shop window (centre x = -1.55) stand in it.
- The shop: the chimney breast on the left wall (fire centre z = -3.85, firebox 1.0 m across, hearth apron 0.95 m out from the breast), the counter across the room from the breast to 1.9, a 1.1 m gap at the right wall for the keeper with a hinged flap, the storeroom door at the left end of the partition (centre x = -1.9, beside the breast), three bays of shelves from the right wall to x = -0.675.
- The storeroom: shelving along the left wall and the rear wall, two double-sided islands, the chest in the rear-left corner, the cellar hatch in the floor, a barred light-slit in the rear wall. The stair along the right party wall: 17 risers of 0.194 m, treads 0.24 m, foot at z = -6.4, rising toward the rear; at the top a landing 0.76 m deep before the rear wall and the opening in the workshop floor, 2.64 m long, over the treads that would leave less than 2 m under the joists.
- The workshop: windows in the front wall (three) and the rear (one); bookcases on all four outer walls, tall beside and between windows, low under them; the bed corner at the rear left (2.3 by 2.8 m); the summoning circle at (-0.3, -5.6), radius 1.5; the lanes that stay clear (stair exit to the circle, the fire, the bed, the windows and the attic hatch); drapes on a pole over each window; six lanterns hung from the beams.

The plan holds the hints of the shopkeeper's other work, each with what and where (`heroes.shop.plan.HINTS`).

### History

- Plan first: `ShopPlan` as data with tests for clearances, the stair (17 risers of 0.194 m, 0.24 m treads, 2 m headroom over every tread, the opening in the workshop floor
  where the joists would cut it), walking routes (a 0.6 m walker reaches the counter, both doors, the stair, every window), and no opening in a party wall.
- Then the exterior, the ground floor, the workshop shell, 40 kinds of items and their layout, the document with its zones and doors, the CLI and the demo.
- The workshop's furnishing starts from the plan's bed corner, circle, bookcases, drapes, lanes and hanging lanterns; it is described under "The workshop's furnishing".

### What is drawn from where

The ground floor is `interior-shop` and `interior-storeroom` (`heroes.shop.sight`). With the storeroom's door shut each is drawn for a camera in it, and the
shop also from the street and the window; the zones that look through the door are children of `store-door-open`. The shut door has a seal,
`store-door-closed-seal`, which closes the gap round the leaf out to the weathered lining. The workshop draws the storeroom under its stair; the cellar is
drawn from the storeroom while the trapdoor is open.

### The shop room, the storeroom and the stock

- Lighting: the viewer's automatic exposure brightens a dark room, so the dark is made of light that does not reach: a fire (20 cd, 3.6 m) and three lanterns (4.5 cd, 2.4 to 2.6 m) cover
  a corner of the shop room and leave another outside every range. The workshop has six hung lanterns (4 cd, 3.2 m), a fire and a glow at the circle.
- Items: `furnishings_shop` (registry `SHOP_PIECES`, apart from the tavern's `FURNISHINGS` so the tavern's counts do not change) holds the components (eye jars, a shrunken monkey head, four shimmering vials, bat guano, mandrake root, dried frogs, newts, spiders, teeth, feathers,
  bottled light, crystals, seeds, a jar with something that moves, skull candles, violet candles, a stuffed raven, hanging herbs); `furnishings_shop_store` the stock
  (wands, a staff, scrolls, potions, rings, amulets, boots, a cloak, a dagger, orbs, a crystal ball, tomes, a lamp, a mask) and the racks, crates, barrels, chest, ladder, barrow and stair gate;
  `furnishings_shop_pieces` the counter, shelves, cabinet, till, scales, bell, ledger, case, fire, lanterns, rug and stool.
- Hints, each in `heroes.shop.plan.HINTS` with what and where: the sigil among the leaves of the door's lintel and again over the storeroom door; the stained drain; the blackened workshop windows with a violet seep (bars inside);
  the scorched pot with a green glow; the scraped cellar hatch in the paving; crows and bones; the odd ashlar; the worn step; the eye knocker; violet and green candles; the jar labelled in another hand
  (`jar_odd`); the tome bound in pale hide (`tome_skin`); the rug over a scorched ring; the stained stair; the iron chest with a second lock; the cellar hatch's new padlock; the ledger with two columns.

### The workshop's furnishing

The shopkeeper is a dark mage and the workshop is where he works at it. The room reads from the stair as a wizard's cluttered workshop; the signs of the other work are small and
each has an object of its own. The look is dark: a wall of books, tables of apparatus and dishes, cages, a circle on the floor, and light only from lanterns.

- Layout: `heroes.shop.workshop_layout.workshop_layout(plan)` returns the pieces as `Placement` records (`name`, `x`, `y`, `z`, `yaw`, `node`, `solid`, `support`, `shown`, `window`, `state`; `extras()` gives
  `{'prop': {name, kind, tags}}` and `OGLC_collides: false` for what is walked through) and `workshop_lamps(plan)` the lights of the plan's workshop lanterns, the fire and the circle's glow. Footprints are read from
  `furnishings_workshop_bounds.BOUNDS`, the measured extent of every model, so the layout needs no mesh; `tests/heroes/test_workshop_models.py` checks the table against the built models.
- Counts: 102 nodes (98 shown; each window has its drawn and its open drape and one is hidden) of 80 models. Sixteen bookcase bays (13 models), five tables, a bed, a dresser, a washstand, two mirrors, a rug, a chair, ten apparatus
  (a still, a rack of flasks, an armillary sphere, an orrery, a crystal, a mortar with smoke, an hourglass, a balance, a bound skull with candles and a coil), six open books and ledgers, two kinds of paper, an inkwell, eight dishes, twelve candles,
  nine cages, jars and tanks of creatures (two of the cages hang), the circle with its bowl, knife, jar and eleven candles, four drapes and six lanterns, and about sixty small props on the tables, the shelves and the floor.
- Triangles: 162,000 at the finest level for everything shown (the bookcases are 85,000 of them, 5,000 a bay), 47,000 at the second and 1,300 at the third; the 80 meshes are 138,000, 40,000 and 1,100 triangles in all. A
  model's budget is in `WORKSHOP` (`furnishings_workshop_shapes`); the second level is at most 0.72 of the first and the third at most 120 triangles. The pictures the workshop adds are 25 texture sets of 7.7 MB.
- Models: `furnishings_workshop_cases` (bookcases: a bay and its books are drawn once per width and variant), `_bed`, `_tables` (tables, books, paper, inkwell, candles, the drawing, the named jar), `_apparatus`, `_dishes`,
  `_cages` and `_creatures` (cages, jars, tanks and the ten creatures), `_hangings` (drapes, lanterns), `_circle` (the decal, bowl, knife, sealed jar, strapped chair), `_curios` (skulls, candles, webs, books), `_shapes` (smooth surfaces and the registry
  `WORKSHOP_PIECES`, apart from the tavern's `FURNISHINGS`). A creature is built from smooth ellipsoids and swept tubes (`skin`: normals averaged across a whole body) under a drawn skin (`ws_fur`, `ws_feather`,
  `ws_scales`, `ws_toad`, `ws_chitin`, `ws_imp`, `ws_eyeball`, the glowing `ws_jelly`), with glowing eyes; a creature is 0.1 to 0.3 m, stands behind bars and is judged in shadow.
- Pictures: `artwork_workshop` (specs and painters), `_skins` (wood, cloth, creature hides), `_pages` (open-book spreads of runes, anatomy, stars and a ledger; loose sheets; the street drawing; a jar label; a clouded mirror; the
  summoning circle with its glow map). Materials that are a colour and a finish are in `library_workshop`: glowing cores and flames in the plan's four light colours (`GLOW_COLOURS`), liquids, glass (a material with `alpha` below 1 is drawn
  translucent by the vertex alpha of `skin` and of a quad's `fade`), food, wax, book bindings.
- The circle: a disc of the plan's radius at the plan's centre, drawn on a picture with an emissive map (the glow is violet along the chalk and the dark lines), with five candles at the points of the star, six round the bowl at the
  centre, a knife and a sealed jar. The plan's `circle-glow` light is above the bowl.
- Drapes: floor-length velvet on a pole at the plan's height 0.46 m from the wall (the bookcases are 0.4 m deep, so the cloth hangs in front of them), wine at the three front windows and midnight blue at the rear one. Each window has
  `drape-<window>-drawn` (a pair drawn together in pleats) and `drape-<window>-open` (gathered at the sides with gilt tie-backs). `heroes.shop.drapecontrol.DrapeControl` swaps them in a loaded scene as `DoorControl` swaps a door.
- Lanterns: a hexagonal iron cage with runes round its foot round a glass globe and a glowing core, on a chain to the ceiling (the plan puts the light 0.51 m under it); violet, teal, green and amber, the plan's colours. Each has a
  real light of limited range (4 cd, 3.2 m), so the pools of light are separate and the room between them stays dark.
- Hints in the workshop (`WORKSHOP_HINTS`, each shown by a placed piece): two ledgers, one with a second column in dull red; a drawing of the shop's own street front with the windows and the door crossed in red and a line to a ringed rune;
  an armchair with leather straps on its arms and tooth marks on their ends at the circle's edge; a book chained to the bench; a jar of amber liquid with a lock of hair and a label bearing a townsman's name; pink water with a darker thread in the
  washstand's basin; candles of black wax that burn green and violet; a door-sized mirror turned to the wall with a black cloth over a corner; in the mess of the bed corner a tray of instruments laid out clean and parallel; and the cages.
- The bed corner is dark and a little too tidy in one respect: the instruments. The dresser's drawers are out with clothes hanging from them; a pillow, a pair of boots, a chamber pot, a bowl of stew, cups and a loaf lie on the floor round
  the bed.
- Clearances: a 0.6 m walker reaches the bed, the washstand, the dresser, the chair, the mirror, the circle (and its middle), every window, the attic hatch and a side of each table (both long sides of the long bench); nothing stands in the stairwell,
  on the hatch, on the chimney breast, on the plan's lanes or in front of the drapes; the cages hang with their lowest point 1.75 m or more above the floor.

### The shop room, round 2

The review of the first render said: put the door by the fireplace, because fragile components do not belong beside a fire; make the fireplace opening narrower; lay stone round it; treat the places where beams meet the stack; the bottles look like
phong-shaded plastic; the glowing things on the top shelves look like hooks built into the boards.

- Door and shelves: `storeroom-door` is at centre x = -1.9 on the partition, its left jamb 2.5 cm from the breast's face line and 0.5 m from the breast's rear end in z. It is hinged at the left jamb and swings into the storeroom. The shelves stand on the right
  (`ShopPlan.shop_shelf_run`: three bays of 1.225 m from the right wall), 0.75 m of wall between the door jamb and the first bay. `tests/heroes/test_shop_plan.py` holds the distances: the nearest shelf item is 1.5 m or more from the firebox, a walker goes from the counter gap to the door without touching
  the breast or the counter. The breast keeps its 1.9 m width so the workshop's bookcases are unchanged.
- Fireplace (`heroes.shop.fireplace`, one function for the shop and the workshop): the firebox is 1.0 m across (`plan.firebox`), the stone lintel stands 0.17 m on each jamb; the soot stain over the opening narrows in three courses; the mantel is an oak beam whose ends enter a stone block each,
  charred on its underside and front edge; the apron (`plan.hearth`) is flagstone (`hearth_flag`) with a kerb of 0.07 m dressed stones, 6 mm apart on a dark bed, 1.5 cm over the flags (`kerb_stones` is data). The breast has a plinth, quoins up both outer corners and an oak scribe batten where it meets each plaster wall; the left wall is
  panelled in two lengths so no wall crosses the firebox.
- Where wood meets stone (`heroes.shop.timbers`, data): at the ceiling the stack has a three-course collar and an iron band; the boards are cut round the collar with a charred margin; the joists beside the stack are doubled trimmers touching the collar and a header across its front, the joists between them bear on the header; each party wall carries an
  oak wall plate under the joist ends on stone corbels, the left plate stopping at the collar; the summer beam's two ends sit on stepped stone corbels. `ceiling(..., stack=plan.breast)` applies it in the shop and in the workshop.
- Bottles (`furnishings_shop_glass.vessel`): smooth lathe-turned shells (16 sides at the finest level) with a pushed-in base, a thick lip and an inner wall, in four shapes (apothecary round, tall phial, squat jar, pear flask), a liquid with a meniscus,
  a cork, a wax seal with drips or crossed iron wire, twine and a curved paper label, and a glint strip on the glass. Ordinary liquids are `murk_*` (a tinted cloud picture, no glow); the shimmering potions are `potion_<colour>`, drawn pictures with their own emissive swirls. Each vessel is 8 to 14 cm tall
  and 1,500 to 2,100 triangles at the finest level, about 500 at the second and one box at the third; `Vessel.inner_radius(y)` places what floats in a jar.
- Shelf stock: the horn cup is a drinking horn with brass rim and tip in an oak cradle; the bundle of spiders is a glass-topped oak case with spiders pinned on cork; crystals are six-sided points on a dark stone; the feather cup holds tapered quills. The bottled light is a flask with a flame inside and a halo. Every item stands on a board;
  the shelf bay has a plinth, a battened back panel and a stepped cornice with dentils, so items do not read as hung on the wall.
- Hearth fittings: `hearth_fender`, `hearth_irons` and `log_basket` (`furnishings_shop_hearth`) stand on the apron clear of the door's approach; the fire is three round logs on dogs with orange flame tongues, and the workshop's firebox holds the same fire (`workshop-fire-logs`).

Open: the apron and kerb are also built in the workshop, where no piece stands on them; the shelf stock keeps the monkey head, the mandrake root and the skull candle as the first round's faceted models.

### The cellar, the sewer and the stock: round 2

The review of the second render said: build out the cellar the trapdoor leads to; a sewer connection where clandestine visitors come in, with a heavy lock; more treasure-box containers than barrels in the storeroom, small cases with a wand, crates with sigils,
and vial racks with dozens of component bottles.

- Plan (`heroes.shop.cellar_plan.CellarPlan`, pure data, `ShopPlan.cellar`): a hall under the whole building, x -3 to 3 and z -11 to -1, floor at y = -2.5, crown of the vault at -0.45 (2.05 m clear at the crown, 1.25 m at the springing). Three by five bays of 2 m, each a groin vault: the
  ceiling is the higher of two arches of equal rise (0.8 m) crossing over the bay (`vault_height`), carried on 8 free piers, pilasters along the walls and posts in the corners. Ribs of dressed stone follow every arch.
  The crown is 0.45 m under the storeroom's boards. `tests/heroes/test_shop_cellar_plan.py` holds the arithmetic: the bays tile the hall, a walker has 1.75 m under the vault wherever no pier is,
  every cell of the route from the stair foot to the sewer door has 1.8 m, and the walker grids (`walk.floor(plan, -1)`) reach every bay.
- Stair: 12 risers of 0.208 m and 11 treads of 0.2 m, 46 degrees, under a stairwell in the storeroom's floor (`ShopPlan.hatches['cellar']`, 0.9 by 2.4 m, in the aisle left of the first island). A shorter hole leaves less than 1.8 m over the lower treads because the
  vault's crown is only 0.45 m under the boards; `stair_headroom()` is the check and the mesh agrees (`TestTheMeshIsWalkable` casts vertical lines through the built triangles). The ribs stop at the stairwell.
- The storeroom re-laid for the door at the left end of the partition: the wall shelving is three bays (z -6.9 to -9.9) so the aisle from the door runs straight to the stairwell, the ladder leans on the left wall at the front, the salt barrel is in the front-left corner, the vitrine in the rear-right.
  Routes door to stair foot, door to the stairwell's near edge and stair foot to stairwell are walker-grid tests in `test_shop_store.py`.
- Sewer: a brick barrel vault along x under the street (x -4.5 to 4.5, z -0.1 to 1.9) with a 0.8 m dry ledge on the cellar's side, a channel 0.3 m lower with water 0.15 m deep (a flat plane, `sewer_water`: black-green, glossy, a faint green glow in the scum), stepping stones, an outfall in the far wall and iron gratings at both ends.
  The street hatch (`ShopPlan.cellar_door`, unchanged and drawn by `exterior.build_ground`) is the manhole: a 0.9 by 0.8 m shaft through the vault with an iron ladder to the ledge, a cool light at its foot (`sewer-manhole`). The wall between the hall and the sewer is 0.9 m thick; the door passage is lined in ashlar.
- Doors (`heroes.shop.cellar_door`): the trapdoor is two leaves hinged on the long edges of the stairwell and stood up on their hinges when open (the `turn(yaw, pitch)` quaternion of the tavern's secret doors); the east leaf has a rusted hasp and a new bright padlock, both have two barrel bolts under them,
  the coaming and a rebate round the hole hide the seams. The sewer door is one oak leaf 0.93 by 1.78 by 0.1 m hung at the right jamb as seen from the cellar and swinging into the hall; the cellar face has the lock box (iron case, brass escutcheon, keyhole), two barrel bolts, a peephole slot with a shutter and three straps;
  the sewer face a Z of battens, a lock plate, a hasp over a staple and a blued padlock; the bar brackets are on the jambs and the oak bar (`cellar_door_bar`) stands beside them.
- Collision: the engine builds its collision mesh once from every node. Both trap leaves are written `OGLC_collides: false`, so the stairwell is open to a walker whatever picture is shown and the cellar is always reachable (a game that wants a solid lid adds its own blocker); the sewer door follows the front door's rule, the shown leaf collides.
  The cellar group and the stairwell's lining collide always, shown or not.
- Visibility: `cellar` is a node group shown by `cellar-view` (a camera in the hall or the sewer) and, as children of `cellar-trap-open`, by `cellar-trap-near` (a camera within 1.5 m of the stairwell) and `cellar-trap-below` (a camera on the stair, which also shows the interior so the storeroom is seen from below). The cellar's lights are in the same zones.
- Cellar pieces (`furnishings_cellar`, `shop.cellar_layout`, 38 nodes): the altar slab with three candle clusters, a chalk ring before it (`cellar_chalk`), a diamond-lattice wine rack with bottles, two salt barrels, three stacks of sigil crates, sacks, a post with a chain and a coil, wall shackles, a trunk with two locks,
  the loose stone (`extras.stash`: `hidden`, `contents` as item kinds and a `note`) and seven lanterns on brackets (`CellarPlan.brackets`). Every piece carries `extras.prop`; crates and the trunk carry `extras.container`. Nothing in the cellar is for sale.
- The stock (`shop.store_layout`): each board of the racks holds one group, the number of boards of each group at each height fixed in `TIERS` and the assignment drawn from the seed. Groups: chests (`furnishings_store_boxes`: five makes, `extras.container` with `locked`, `lock`, `holds`), sigil crates (`furnishings_store_crates`: four sigils, `extras.container.sigil`),
  open crates with their stock showing, glass cases (`furnishings_store_cases`: wand, ring, pendant, dagger, one item each standing on the velvet at `CASE_BED`), bottle racks (`furnishings_store_racks`: two stepped racks of 24 and 40 and a drilled block of 24, eight kinds of `comp_*` bottle drawn by `furnishings_shop_glass.vessel`, each its own node sharing one mesh),
  and mixed boards of scrolls, tomes, parcels and potions. 435 items stand in the storeroom (264 of them bottles), 604 in the building; three barrels remain, and 34 chests, 57 sigil crates, 21 open crates and 31 cases stand on the boards. A hoist hangs over the stairwell.
- Pictures (`artwork_cellar`): `cellar_brick` (old brick with rising damp and salt), `sewer_water`, `cellar_chalk` and `crate_sigil_a` to `_d` (planks with a painted or burnt sigil and a line of stencilled runes). Materials in `library_cellar` (damp flags and ashlar, rust, salt, wet stain).
- Sizes: the document is 77.7 MB (66 MB before the cellar and the stock); the cellar shell is 7,300 triangles at the finest level and 2,600 at the second; a bottle is about 1,900, 500 and one box.

Open: the sewer's ends are barred dark arches, not a network; the water is a plane without flow; the street hatch's cover is drawn by the exterior without a view down through its grate; pieces cannot lean (a pitch is not part of a placement), so crates stand at slight turns; a game that wants the closed lid solid must add a blocker.

### The workshop, round 2

The review of the workshop said: the books are very plain, so make the room read as the lair of an obsessed mad genius and not as a stable, upstanding member of the chamber of commerce. It wanted more strange and exotic machinery, bubbling liquids,
charts, stacks of old papers, scrolls and small objects.

- Books (`furnishings_workshop_books`): `book(f, spec, pose)` draws one book in its own frame (x across the thickness, y tail to head, z fore-edge to spine) in any `Pose`: standing, leaning, lying (`flat`, `lying`) or tilted. Boards of 3.5 mm
  overhang the leaves by 3 mm, the spine is a rounded back of 7 columns, the leaves show their lines on the fore-edge, the head and the tail (`ws_page_edge`, 4 cm tiles). Twelve forms (`FORMS`) are models of their own, standing and lying:
  banded calf with a ribbon, oxblood with brass corners, green with an eye, a clasped grimoire with a hasp, a book of iron plates with straps, scales with a clasp, a swollen vellum tome, a stitched pamphlet, a notebook with loose sheets, a black volume with a great gilt eye and a glass eye set in it, a worn cloth volume, pale skin with a stitched seam.
  Heights are 14 to 38 cm, thicknesses 0.8 to 9 cm. A quarter of the books on the shelves wear the spine of another form.
- Two atlases dress every book (`artwork_workshop_books`): `ws_book_spines` (16 spines of 64 by 256 pixels: raised bands as height, gilt panels and titles in runes, flaked gilt, cloth, scales, iron, pale skin, a pamphlet's thread) and `ws_book_covers` (16 covers of 128 pixels: blind tooling, sigils, eyes, plates, scales, snake, cloth, vellum, velvet).
  `spine_cell` and `cover_cell` give a binding's rectangle, and `skin(..., uv=(u_left, v_top, u_right, v_bottom))` maps a surface into it.
- Runs: a bay is a bare carcass (`furnishings_workshop_cases`; `shelf_boards(variant, low)` gives each shelf's board, surface and clear height). Each opening takes a run (`ws_shelf_<width>_<clear>_<style>`, 23 models, `SHELF_WIDTHS` by `SHELF_CLEARS` by the styles of `SHELF_STYLES`) placed on its shelf by `workshop_dressing.shelf_runs`, 71 nodes sharing 23 meshes.
  A run holds books standing close and leaning, a stack lying flat, a volume wedged crosswise over the heads of a row, one pulled half out and gaps with a jar, a candle, scrolls, a box, a crystal or a skull; one book reaches within 2 cm of the shelf above.
- Paper (`furnishings_workshop_papers`, `artwork_workshop_charts`, `artwork_workshop_ink`): three piles of old sheets (one tied and sealed under a stone), two loose scrolls, a bundle of scrolls, a pigeonhole rack, a bucket of scrolls, a stand of rolled charts, three charts held flat by weights, eleven wall charts (`ws_wall_<chart>`),
  three cords of charts pegged to a beam, a board of notes joined by red string, a slate of chalk writing, notes pinned on bookcase ends, a quill jar, candle stubs and a spilt inkwell. The eleven charts are ink on aged paper at 288 pixels: stars, anatomy, alchemy, a map with red lines between its towns, an orrery, a palm, a tree of names,
  a machine in section, the moon, twenty sigils and a plan of the town with one block ringed. Each has a fold, a blot and sometimes a burn. `ws_chalk` is 512 pixels of lettered sums, a triangle, an orbit and boxed runes with the grain and smear of chalk.
- Apparatus (`furnishings_workshop_machines`, `_engines`, `_dangling`): a copper still with a glass worm and a bubbling receiver, a coil with a Jacob's ladder, a globe of captured smoke, a gimbal gyroscope, a crystal in a brass cradle, a runestone that burns from inside,
  a pump with a manometer, flasks over spirit burners, a half-built clockwork man with his chest open, a tall clock with its works bare, a jar of a preserved hand wired to a box of dials, a brass telescope, a vice on a half-carved bone rune, bellows, a tray of strange weights, a speaking tube,
  a stuffed owl, a half skeleton on a hook, bats, herbs and fish dried on strings, a constellation of wire and glass beads, a frame of stacked cages, a work bench. Bubbles are small spheres at different heights in the vessel (`bubbles`); glass is translucent and the liquid inside glows.
  Hoses and wires (`furnishings_workshop_spans`: `ws_hose_<cm>`, `ws_wire_<cm>`) are models of fixed lengths that sag between two pieces; the layout puts each end inside a fitting.
- Layout (`workshop_layout`, `workshop_dressing`, `workshop_pieces`): 229 nodes (225 shown) of 146 models. The tables are full: the long bench has a still, a coil wired to a crystal and the crystal to a globe along its back, books, ledgers, a drawing of the street and scrolls along its front, two cages beneath;
  the middle table a pump hosed to the tank; the side tables a clockwork man with a vice and an armillary sphere, and flasks over burners with the orrery; the work bench along the right wall bellows, weights and the specimen jar. Pieces stand on the tops of the tall cases where the joists above leave room (`joist_free`);
  charts, the board, the slate and a speaking tube are on the free stretches of wall, facing into the room, and 12 pieces hang from the joists with their tops on the ceiling and their lowest point 1.75 m or more above the floor.
  Every piece has a node name, a collision flag (only furniture collides) and `extras.prop`. The 0.6 m walker still reaches the bed, the circle, every window, every table and the attic hatch.
- Lights: four of the strongest glows add a light of their own (`dressing_lamps`, 3 to 3.5 cd over 2.4 to 2.8 m: the still green, the coil violet, the jar amber, the runestone orange), so the room has more colour in it and no brighter pools than the lanterns'.
- Sizes: the 76 new models that are placed total 106,000 triangles at the finest level, 31,500 at the second and 1,400 at the third. The workshop's meshes are 180,000, 54,000 and 2,400 triangles, and the 225 shown nodes draw 291,000 at the finest level.
  The new pictures are 18 texture sets of 4.9 MB. The document is 68.0 MB without the new pieces and 84.9 MB with them: 5.8 MB of pictures and 10.4 MB of vertices, 64 bytes each, 16 of them a `COLOR_0` that is white on every furnishing vertex.

Open: the shop room's shelves keep their own stock and do not use `book` or `fill_opening`; a run's books are one mesh, so the books of two neighbouring bays that use the same run are identical; the pictures of the charts are 288 pixels and read at a metre but not at arm's length; pieces cannot lean, so a leaning book is built into its run;
the clockwork man, the clock and the gyroscope stand still; the bubbles are static spheres (the Motion section below moves them).

### Motion

"Get basic motion happening in the shop." The glTF writer in OpenGLContext writes animation (`Animation`, `AnimationChannel`, `spin`, `swing`, `bob`, `pulse`, `flicker`, `scroll`; `docs/baking.rst`, section Animation); the shop is written with one
animation of 60 seconds and `--still` writes it without. `oglc-view` plays one animation at a time, wraps its clock by the animation's length (there is no loop flag in glTF) and holds a channel that ends early at its last value, so every channel
is written to 60 seconds and every period is 60 divided by a whole number: 2, 5, 6, 7.5, 10, 12, 15, 20, 30 s. The helpers write the keys of a whole cycle at a time and each ends where it began.

- Plan: `heroes.shop.motion` is data with no mesh: `motion_plan(plan, seed)` lists a `Move` for each thing that moves (the node or light it names, the channel, the kind, axis, amount, period, phase, flicker seed and rate), a `Hang` for each piece that hangs by a point,
  and `PARTS` says what each part of each model does. Phases are multiples of the golden ratio within a group, so no two pieces of a kind start together, and the hung pieces swing about axes in different vertical planes. `heroes.shop.motion_build` makes the pivots (`hang`) and the animation.
- Parts: a model's moving part is a mesh of its own whose origin is its pivot. `Frame.split(name, pivot)` returns a frame that draws into the part with the model's own coordinates; `build_model` collects the parts into `Model.parts` and `Model.pivots`,
  `part_nodes(model, cache, name)` places them as children of the node that places the model, named `<node>-<part>`, with `OGLC_collides: false`. A part is built at the levels the builder draws it at and is empty at the others, so the coarser levels
  of a model carry no part; `Model.triangles(level)` counts the body and its parts and `Model.bounds()` holds the parts at rest. 13 models have 32 parts: the sign's board; the balance's beam and its two pans; the fire's five flames; the hoist's tackle;
  the clock's pendulum and seven wheels; the gyroscope's outer ring and inner rings with the disc; the armillary's rings; the orrery's three arms; the coil's arc; the still's bubbles; the globe's curls; the crystals of the cradle; the automaton's head and three chest wheels.
- Hanging pieces: 31 pieces (the shop's and storeroom's lanterns and the door lanterns, the herb bundles, the workshop's lanterns, cages, skeleton, dried bats, herbs and fish, the wire constellations) are under a pivot node `<node>-pivot` at the top of the model, 2 to 4 degrees each side
  in a period of 10 to 20 s; the wire constellations turn about their thread in 30 s.
- Lights: 34. Fires, the door lanterns, the coil and the cellar's lanterns flicker (depth 0.15 to 0.45, 2 to 8 changes a second, keys from a seed taken from the lamp's name); the magic lanterns pulse 20 per cent in 10 to 30 s; the circle, the still, the jar, the rune and the sewer glow pulse 20 to 35 per cent. A lamp is animated through its own `PunctualLight`
  (every lamp has a name of its own, since equal lights are one glTF light).
- Materials: the eight emissive materials of the lantern glass and the workshop glows pulse 20 to 25 per cent in 10 to 20 s, and the sewer water's three textures slide 2 widths in 60 s. A material is shared by every piece drawn with it, so these move together.
- Still: the raven, the drapes, the furniture and the doors. Nothing that carries a collider moves; the collision mesh is the rest pose and the hung solid pieces (the herb bundles) are above 1.85 m.

Numbers: 110 channels of 16,363 keys over 68 nodes, 34 lights and 9 materials; the animation is 204 KB of the 85.3 MB document (85.05 MB without it). `Player.evaluate` over all channels: 0.5 ms a frame on this machine (4.5 microseconds a channel, most of it the field set); the engine's player took 1.1 ms for the same channels before it sampled in scalar arithmetic and wrote through channels compiled once. `tests/heroes/test_shop_motion.py` holds the plan as arithmetic, the nodes it names, that every channel ends where it began, that nothing jumps where the minute wraps and the cost of a frame.

Open: the player evaluates every channel whatever the camera sees, including those of the workshop while the camera is in the street; skipping the channels of nodes a zone hides would need the player to be told the pass's hidden set. Parts are drawn at every distance their coarsest level reaches (a coarser level is empty, so a distant part is a node with nothing in it);
the candle flames, the creatures in the cages, the raven's eye and the shelves' stock do not move; the emissive materials pulse together; the hoist's chain is two straight segments that tilt as one, not a chain that bends; a flame scales evenly and does not lick.

### Status

Built on branch `hero-magic-shop`. Modules: `heroes.shop.plan`, `walk`, `exterior`, `inside`, `workshop`, `door`, `sign`, `standin`, `layout`, `build`, `cellar_plan`, `cellar`, `cellar_sewer`, `cellar_door`, `cellar_layout`, `store_layout`, `motion`, `motion_build`, `pieces`;
`heroes.furnishings_shop`, `furnishings_shop_pieces`, `furnishings_shop_store`, `furnishings_shop_glass`, `furnishings_shop_hearth`, `furnishings_cellar`, `furnishings_store_boxes`, `furnishings_store_cases`, `furnishings_store_crates`, `furnishings_store_racks`; `heroes.shop.fireplace`, `heroes.shop.timbers`; `heroes.artwork_shop`, `heroes.artwork_vessels`, `heroes.library_vessels`, `heroes.artwork_cellar`, `heroes.library_cellar`; `heroes.shop.workshop_layout`, `heroes.shop.workshop_dressing`, `heroes.shop.workshop_pieces`, `heroes.shop.drapecontrol`, `heroes.furnishings_workshop` and its `furnishings_workshop_*` modules, `heroes.artwork_workshop*`, `heroes.library_workshop`;
tests `test_shop_plan`, `test_shop_layout`, `test_shop_furnishings`, `test_shop_build`, `test_shop_cellar_plan`, `test_shop_cellar`, `test_shop_store`, `test_workshop_layout`, `test_workshop_models`, `test_workshop_drapes`, `test_shop_motion`.

Open items:

- `engine.appearance_for` passed `alphaMode=BLEND` without the material's alpha, so the kit's translucent materials (glass, stain, light pools) drew opaque; it now sets the engine material's `transparency` to `1 - alpha` (`tests/test_engine_alpha.py`). The shop's jars show their contents since.
- Cat on the counter and an animated jar are not modelled.
- Level 2 of an item is one box; a camera more than 9 m from a 0.1 m item sees the box.
- The door of the storeroom, the front door and the sewer door toggle their picture and zones at run time, not their collider; the trapdoor's leaves never collide.
- The exterior's party walls are plain plaster and ashlar for as far as the street sees them.
