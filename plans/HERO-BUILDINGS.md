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
is said to have been afraid of. Torvald's plate and battle axe hang over the bar, Mirelle's leathers hang
opposite, and both sleeping areas upstairs have a way out that the guests do not know about: the thick old wall
still holds the stair the keep's garrison used.

What carries the story:

- the lower tower is original fieldstone with arrow slits, a few of them still open to the room; the break is visible
  at the second storey, where stone gives way to timber and plaster, and a scorched streak runs up the outside from the
  break;
- the door is oak, iron-banded, with ward glyphs cut into the planks (`door_glyphs`);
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
| Front door | at +z, through the wall; arch 1.7 m wide, 2.6 m high, door set 0.6 m back from the face |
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

- Two trophies hang on the stack, 2.4 to 4.3 m up: the keeper's harness and axe on the ridge toward the door (+z), Mirelle's leathers and kit on the
  ridge toward the kitchen (-z). Each is an oak board 1.5 m wide standing 5 cm in front of its ridge, a shelf 0.8 m deep on the ledge of the hearth block's
  cornice with two struts bedded in the cornice, four iron stays (two into the stack's faces, two into the breast), two candles and a brass plaque. The
  stack's octagon (radius 1.5) overhangs the breast by 0.5 m above 3.5 m, so the lower stays are 0.6 m long. The ring beam's collar at 4.45 m limits their height; the
  gallery, the kegs, the chandeliers and the torches are all more than a metre away. A candle-coloured point light (4 cd, 3.2 m) stands in front of each.

### Above the ceiling

- Upper floor at y = 5.6 round the chimney stack, five rooms in wedges; the best two have four-post beds with
  velvet curtains. Stone wall to y = 8.9 with a ragged top on the front arc; timber and plaster infill with large
  windows above it, to the eaves at y = 11.2; a conical roof to y = 15.5 over a ring of rafters.

### Annex, stable, yard

- Annex: ground floor of fieldstone, upper floor timber and plaster. Two private rooms, each with a table, a settle, and
  a hatch to the corridor for service; a store above with a hoist door.
- Stable: fieldstone to 1.2 m, timber above, thatch; two stalls with half doors, a tack nook, a hayloft with a hatch.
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
| `heroes.tavern.plan` | the dimensions and the angle of every opening, column, alcove, arrow slit and table |
| `heroes.tavern.tower`, `annex`, `upstairs`, `inside`, `hearth`, `door`, `standin` | the architecture |
| `heroes.trim`, `tavern.inside_trim`, `hearth_trim`, `framing`, `exterior_trim` | mouldings swept along paths, the finish of every wall, opening and join; timber-framed faces with plaster panels |
| `heroes.furnishings_iron` | torches, fire baskets, firebacks, firedogs, hooks, door furniture and other forged pieces |
| `heroes.tavern.layout` | every furnishing and lamp as data |
| `heroes.tavern.build` | the document: levels, zones, door, lights |
| `heroes.furnishings`, `grounds`, `stable` | 49 furnishings, the stable, woodyard, garden and yard pieces, each in three levels |
| `heroes.court`, `court_models`, `court_wall`, `court_gate`, `court_tack`, `court_signs`, `court_ground` | the court as data (wall pieces, spots, keep-clear patches), the models of the wall, gates, horse furniture and signs, and the ground |
| `heroes.artwork` | the pictures drawn in code: fieldstone, floor, bar top, carved reliefs, tapestries, velvet, the wyvern sign and the gate board, notices |
| `heroes.doorcontrol` | opens and shuts the door of a loaded scene |
| `heroes.trophy_mount`, `furnishings_trophy`, `furnishings_rogue`, `armour_parts` | the boards, shelves and stays over the hearth; the keeper's harness and axe, Mirelle's leathers and kit; the skins, lathes, dents, plates and blades they are made of |
| `heroes.artwork_armour` | dented plate steel, stitched and studded leather, the faded tabard, the engraved brass plaque, the runed axe cheek |

Triangles (finest to coarsest): exterior 56,400 / 21,600 / 3,500; interior shell 63,300 / 32,200; stand-in room 680; stable 10,400 / 4,900 / 78; garden
116,800 / 18,700 / 270; trestle table 2,000 / 570 / 32. The GLB is 132 MB, about 78 MB of it embedded pictures.

Known limits and open items:

- The engine builds collision from every node, shown or not, so the leaf of the door that is hidden at write time does not collide and the
  state a building is written in is the one walked; the door animates visually and in its zones when toggled at run time, and its leaf collider does not follow.
- Upstairs rooms and the common room share one mesh at two levels; a room's detail does not change from room to room.
- The garden's wattle fence reads as rails from a distance; the pots and bellows are plain.
- The pictures are embedded in the file; a version with the pictures beside it, or compressed (`KHR_texture_basisu`), is a smaller file.
- Interior walls upstairs wear the plaster picture at one scale.
- Other hero buildings (a smithy, a chapel, a market hall, a guildhall) reuse `masonry`, the artwork module and the furnishing registry.
