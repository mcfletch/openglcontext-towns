# Town house interiors

The question: can each of a town's buildings (1,194 in the fantasy sample town) have an inside close in quality to the
hand-built tavern of `openglcontext_towns.heroes`? `openglcontext_towns.townhouse` answers it with one rule-built house to walk
through, and a survey of how many buildings the rules plan. Usage is in the README.

## Design

Each step but the last is plain data, tested without GL.

| module | what it holds |
|---|---|
| `shell` | the exterior read back: storeys, inner faces of the walls, openings, chimney side, the cross wing as a shell of its own (`Wing`) |
| `floorplan` | hearth, stair, partitions, room kinds, the rooms of a cross wing; a plan is returned only if every room can be walked to |
| `inns` | the plan of a house with a carriage arch: passage, taproom, kitchen or landlord's room, gallery and guest rooms |
| `stairs` | a half-turn stair as treads and a landing, and the headroom over every step |
| `newel` | a spiral stair round a post in a square well: treads, the walker's way up and the headroom over every step |
| `walkgrid` | the floor as cells a 0.7 m body fits in |
| `furnish` | rules per room kind over the furnishing library; lamps; hands the ground floor of a trade shop or tavern to `traderooms` |
| `furnisher` | the placing moves (`at`, `against`, `open`, `beside`, `top`, `hung`, `take_hearth`) over the floor grid; each piece keeps the ways open |
| `traderooms`, `taverns` | recipes for the ground floor of a trade shop and of a tavern, and for the rooms of an inn (below) |
| `footprints`, `tradesizes` | the floor each furnishing covers; `tools/townhouse/sizes.py` writes `tradesizes` from the models |
| `joinery`, `stairwork` | floors, ceilings, framed walls, windows, doors, fireplace, stair and rails |
| `carve` | cuts front gables, turrets and the walls of a cross wing out of the rooms |
| `assemble` | the glTF document: exterior, rooms, shared furnishing meshes with LODs, lights and zones, cameras |
| `walkcheck` | walks the written file with the engine's character controller |
| `survey` | planner and furnisher over every building |

The exterior is the town's own build (`compose.build_volumes`: `build_house` and the cross wing) with `Frame.hollow` set: clear glass, no dark backing quads, a front door a walker fits
through. `shell.interior_house` raises every storey under 2.5 m to 2.5 m, shortens eaves that would cross a doorway at head
height, removes the wall recess and, where `floorplan.plan_house` asks, leaves out the back door or the doorway to the cross wing.

### Exterior of a house in a town tile and with its inside

The two builds share `compose.build_volumes`. They differ in:

- Storey heights. A storey under 2.5 m is built at 2.5 m with an inside. 5,617 of the 7,040 buildings of the six sample towns (80%) have at
  least one such storey; the building is 0.16 m taller on average and 0.61 m at most, and storeys of 2.2 to 2.4 m are the ones raised.
  The wall height, the eave line, the ridge and the chimney tops move up by the total raise, and the roof's width, depth and pitch stay.
  Window sills and heights are functions of the storey height (timber facades: sill 0.38 h on the ground storey and 0.36 h above, height
  the lesser of 1.05 m and 0.42 h; plaster and stone facades: ground sill 0.85 m, upper sill 0.3 h, height the lesser of 1.35 m and 0.52 h),
  so a window row rises by about 0.08 m and grows by up to 0.04 m for each 0.2 m of raise. The number and the places of the windows along a
  wall do not change. A jetty's height moves with the storey above it.
- Eaves. Where an eave would cross a doorway at head height, `interior_house` shortens it: 28 of the 7,040 houses (ridge along x).
- Doors and windows. The front door is open by 1.15 rad where the tile has `door_ajar` (usually closed), casements are shut where the tile may
  show open sashes, the wall recess is 0, and a house the planner builds without its back door has none.
- Carriage passage. The passage is built without its side walls, because the rooms beside it have walls of their own.
- Cross wing. The main block's front wall has a doorway without a leaf on every storey, with the windows within 0.3 m of it removed, and the
  wing is built hollow with see-through glass. A house with a carriage arch or an arcade has no wing doorway.
- `Frame.hollow`. Glass and door leaves are see-through, the dark backing of shop fronts and of windows is left out, and trade goods that
  would cross the door or the arch are not placed.
- Random streams. The inside draws from `Stream(seed, 'townhouse', id)` at detail 0 on level ground, with weathering of the building's own
  wear (at most 0.55), no irregularity and the default squalor and soot. The tile draws from `Stream(seed, 'build', fingerprint)` with the
  town's weathering and a random texture offset. Stud spacing, braces, shutters, greenery, door hoods and texture offsets differ for that
  reason; window counts and places do not.
- Cut away inside. Front gables, turrets and the walls of a cross wing that reach into a room are cut out of that room; the street side is
  unchanged.

Each room is one mesh and its lights are named by a zone round it. The stair is one mesh that reaches every room's zone,
so the underside of an upper flight is lit from the room below.

## Trade shops and taverns

A house or shop whose `HouseSpec.trade` is smithy, bakery, butcher, chandler, potter or draper gets a recipe from `traderooms.RECIPES`;
`trade == 'tavern'` gets `taverns.TAVERN` and `taverns.LODGING`. A recipe is a table of `Want`s placed in order by a plain object
(`_Fill`) over the furnisher: no GL and no case in `furnish.py` for any trade.

A `Want` names the alternative pieces, how they are placed, the part of the floor they go in and what they carry:

| place | meaning |
|---|---|
| `window` | the counter: against the front wall, turned to face in, centred on the widest `shop` hatch, or against a wall where the front has none |
| `hearth` | the trade's forge or oven in the fireplace's place, against the chimney wall; the plan's fireplace is not built |
| `wall` | flush to a wall chosen from `sides` (`chimney`, `back`, `front`, `side`, `bar`), `where` along it, `gaps` off it |
| `beside`, `top` | at offsets in the frame of a tagged piece; `top` sets a thing on it |
| `open` | in the room with `around` metres of floor kept about it, for a table or a wheel |
| `hung`, `above` | on a wall at a height, or a lantern from the ceiling over a tagged piece |

A zone is the strip of the entry room along the street wall (`front`, 0.42 of the depth, 1.5 m to 2.1 m), the rest or a second room
(`work`), or `any`. `stock` lays the trade's goods (`scatter_goods`) on every top of the piece, `glow` puts a fire's light in the piece,
`clear` keeps floor open before it, and a piece that does not fit is tried at smaller `scales`.

The rules the furnisher holds every placement to also hold here: the piece lies in its room, off the door zones, the stair, the
hearth front and the doors' leaves, tall pieces clear of windows, and every target stays reachable. A counter and a bar add a target
for the floor a customer stands on, so tables and stools set round them cannot cut it off. Other pieces may not cut off a pocket of
floor larger than 12 cells (`keeping_floor_whole`); a forge or an oven may.

Each trade, with the piece the walk and the `workshop` camera go to:

| trade | counter and till | at the chimney | along the walls | open floor | floor |
|---|---|---|---|---|---|
| smithy | counter, till | forge; anvil in front, bellows on the chimney wall | trough, coal bin, tool rack, bench, grindstone, bar rack, nail barrel, hung goods | | beaten earth |
| bakery | counter, till | oven; woodstack beside | trough, flour bins, shelves, rack, boards, sacks | table | house flags |
| butcher | slab counter, scales | | hook rail, knife and joint racks, salting trough, tub, bench | chopping block | house flags |
| chandler | counter, till | | shelves, tallow vat, candle rack, wax blocks, wall rack, stock | dipping frame | worn boards |
| potter | counter | | kiln, shelves, clay bin, glaze tub, drying rack and boards | kick wheel, wedging table | house flags |
| draper | counter, till, stool | | shelving, rail, cabinet | cutting table with scales, display | worn boards |
| tavern | bar with tankards and dice | fireplace and its gear | back shelves, bottle or cask rack, kegs, settle, barrels, chest | up to four tables with benches, stools, tankards and a lantern each; stools at the bar | house flags |

The work piece is the forge, oven, hook rail, tallow vat, kiln, cutting table or first table. Where a house has no room for it the next
tagged piece stands in (the bakery's trough, the butcher's chopping block, the potter's wheel, the draper's display).

The upper storeys of a shop stay an ordinary dwelling. A tavern's bedchambers and garrets are furnished from `LODGING`, beds with chests,
a washstand, a footlocker and pegs, as rooms to let; the solar and the landing stay the landlord's.

`assemble.trade_views` adds the cameras `shopfront` (from inside the door toward the counter or bar), `workshop` (from the nearest clear
place in the work piece's room, 2.2 m to 4.2 m off) and `upper` (the first upper room). The `street` camera stands back by the
building's height. `walkcheck` walks to the customer's place at the counter or bar and to the work piece after the rooms.

## Stairs and doors

A half-turn stair is 1.8 m wide (`STANDARD`) or, where that finds no place, 1.6 m (`COMPACT`). A half-turn stair 1.5 m wide stalls the
engine's character controller (a 0.6 m capsule) in about half of the houses it is put in.

- `Stair.spread` deepens the treads of a short flight toward the full run, so that the floor above a lower storey's flight
  does not start over the steps of the flight below it. The planner tries a spread of 0, 0.5 and 1 and takes the first that
  gives headroom.
- `stairs.headroom` walks a 0.6 m capsule with a round head along both flights of every stair in 5 cm steps, standing on
  the highest step within its radius. What is overhead is the steps of the stair above, the floor lip and the ceiling. A stair is
  used when the least reading is at least 1.78 m (`LEAST_HEADROOM`). Storeys of 2.5 m one above another read 1.8 to 1.9 m on a
  1.8 m half-turn stair and 1.7 to 1.8 m on a 1.6 m one; storeys of 2.3 m read 1.5 to 1.7 m, which is why `interior_house` raises
  a storey to 2.5 m.
- Rails along an open side and across the far end stand 5 cm outside the treads, so the whole width of a flight is the walker's.
  `Stair.railed` is the floor the stair and those rails take; the walk grid, the furnisher and the partitions keep off it. On an
  upper floor the posts at the near end of the stairwell are in the walker's way too, and `Stair.near_rails` gives the floor they
  take: the corner beside the flight that arrives and, on the top floor, the rail across the half beside the flight that climbs.
  The walk grid keeps off those as well.
- Every door of an outside wall has a landing 0.6 m inside it, `door_landing`, that a walker reaches on the unfurnished floor
  and on the furnished one. The stair keeps off each door's zone at two depths in turn (1.15 m front and 0.85 m back, then 0.6 m
  with no margin); the floor swept by the open front door's leaf is kept clear at both.

### Newel stair

A plan with no place for the half-turn stair, a ground floor of 3.0 to 4.2 m by 3.5 to 4 m with a door at the middle of the front and
the back, is given a spiral stair (`newel.Newel`) when the half-turn stair finds nothing. `plan_floors` tries the half-turn stair
with the fireplace and with the doors' full zones first, then without each, and only then the newel stair, so a plan that had a
half-turn stair keeps it.

- The well is a square 1.6 m on a side (`NEWEL_SIZE`), standing against a wall with at least one side on it, clear of
  the door zones, the open door's leaf and the hearth. A square of floor 0.8 m deep on one of the four sides is the approach, and the
  stair winds either way round the post.
- Each storey is one turn of treads from the post to the square's boundary, 0.2 m or less a step and at least 8 steps, with open
  risers. The last step is a board level with the floor above. Above the ground floor the whole well is the hole in the floor, with
  rails round the sides no wall closes, a post cap on the top floor and a post of 14 cm through every storey.
- A walker's middle goes round at 0.385 m inside the edge of the well (`newel.CLEAR`): the body's 0.3 m and 0.085 m between the
  body and the trimmers round the hole, which the head passes on its way up through the floor. A line 0.05 m nearer the edge stalls
  the controller on the trimmer. `Newel.headroom` walks the same line round every flight and reads the steps of the flight above
  and the floor lip as the half-turn stair does. Stacked on a stair above it, the well reads 1.75 to 1.82 m under storeys of 2.5 to
  2.6 m and 1.79 m under a ground floor of 3 m and an upper storey of 2.5 m; a single flight reads 2.4 m. A well 1.5 m square leaves
  no line between the post and the trimmers that the controller walks, and adds no building to the survey, so it is not used.
- `walkcheck` holds the corner at the end of a newel stair's way to its height and its place and passes the corners between: a
  capsule 0.6 m across rests on the nosings of treads 0.2 m deep, a step or two off the tread under its middle.

### Back doors and fireplaces

`plan_house(spec, seed, library)` plans the house and, where `plan_floors` raises `TooTight` (no place for a stair, or a floor that
cannot be walked round its stair) and the ground floor has a door in the back wall, builds the shell again without that door and plans
that. The exterior of the townhouse is built without the door too. 43 of the 1,194 buildings of the fantasy town are built so.

A house of one storey keeps its fireplace for as long as its front door can be reached round it. Where the hearth stands against the
wall the front door is in, the leaf of the open door and the mantel close the way in, and the plan has no fireplace; the chimney
stack stays on the outside.

### Walls set back behind an arcade

The ground storey of a building with an arcade stands 2.4 m behind the upper storeys. The front door's leaf, the walker's first
position and the walk's way from the street are placed from `Storey.front` of the ground storey, not from the upper storeys' front
wall.

## Cross wings

A house with a cross wing is planned as its main block, which stands behind the wing, and the wing is a room of its own on each storey.
`compose.wing_layout` splits the spec into the main block (set back by the wing's projection, with no windows on the side and back the
wing covers), the wing and its position; the exterior of the townhouse and the shell are both built from it, so the openings the plan reads
are those the town builds. The shell's front wall is the main block's, at `z = 0`, and the wing stands in front of it.

`wing_layout` places the main block's front door in front of the main block's wall: `door_x` is moved to the nearest place where the
door is at least 0.3 m clear of the wing's span, to the bay of the arcade where the ground floor has one. A door already clear is not
moved. The plan is refused when the middle of the front door is within 0.45 m of the wing's span, which happens where neither side of the
main block has room for a door.

The wing is reached by a doorway without a leaf in the main block's front wall on every storey (`HouseSpec.wing_door`, the offset along
the wall, set by `wing_layout` when the wing is wide enough, at least 3.14 m, and the house has no arch or arcade). The shell records the
doorway as a `wing_door` aperture, and `Shell.annex` is the wing's inside, a `Wing`: a shell of its own with the wing's walls and
openings, turned half a circle to face the main block, so that its plan is made by the same code as any house's. `Wing.point` and
`Wing.rect` move a point or a rectangle between the two coordinate systems.

- `plan_annex` plans the wing as a house with no stair and one room a storey: a hall on the ground floor (a store where the house has a
  trade or is a tavern), a bedchamber on the storeys above and a store at the top of a house of three or more storeys. The room is at
  least 1.7 m by 1.45 m (`LEAST_WING`). The room's door is the doorway, with a landing 0.6 m inside it.
- `plan_house` tries the plan with the wing, then without it, then each without the back door. Where the wing's doorway takes the floor a
  trade or a tavern needs and the plan without a wing furnishes more of the trade's pieces, the plan without a wing is used
  (`_unless_the_wing_costs_the_trade`).
- `furnish` furnishes the wing's rooms by the rules for their kind and moves the placements and lights to the main block's coordinates;
  room ids are `wing-<id>`. `wing_furnished` is the inverse, which the tests and `survey` use.
- `assemble` builds each wing room as a frame at the wing's place turned half a circle, carves the wing's volume out of the exterior with
  `carve.wing_boxes`, and writes views named `wing-<room id>`. `walkcheck` walks to the landing of the doorway on each storey, into each
  wing room and back; `survey` checks the wing as a house of its own.
- The clear opening of each doorway, between its linings and under its head, is cut out of the exterior (`carve.wing_doorways`). A
  jettied wall leaves the underside of a plaster panel 0.23 m under the head of its doorway, which a 1.8 m controller meets with its head.
- A partition, the leaf of its door and the floor in front of it keep off the zone inside a wing doorway on every storey
  (`floorplan._partitions`).
- `furnish._roomy` takes the last floor pieces out of a wing room while a walker can reach less than 0.95 m2 of its floor
  (`LEAST_REACH`; the survey's own bound is 0.8 m2).
- A wing room that is 1.5 m deep holds three or fewer pieces.

## Inns

A house with a carriage arch has an arch in its front wall and one in its back wall at the same place, and the passage between them is
a corridor through the ground floor. `inns.plan_inn` plans it:

- The passage is the floor between the arches, `Rect(arch.lo, inner.z0, arch.hi, inner.z1)`. It is clear of furniture, floored in
  cobbles, and has no walls of its own; the walls of the rooms beside it are its walls.
- A room each side of the passage, each with a door into it. The room the front door opens into is the taproom; the other is the kitchen
  where the hearth is on its wall and the landlord's room where it is not. A side narrower than 1.5 m (`LEAST_SIDE`) is a blank wall and
  no room. The newel stair stands in a room beside the passage (a half-turn stair is not tried, because a side of the passage is 1.5 to
  3 m wide). A door's leaf swings into its room, or into the passage where the room has no place for it. The door is placed by `_doorway`,
  as near the middle of the wall as the stair's approach, the hearth and the outer doors allow.
- Each upper storey has a gallery along the wall the stair arrives at (`GALLERY_GAP` between the stair's approach and the wall of the rooms) and
  a row of guest rooms behind a wall with a door apiece (`GUEST_WIDTH` 2.7 m, least depth `GUEST_DEPTH` 1.75 m); the walls of the rooms are
  moved up to 1 m (`SHIFTS`) so that each meets the outer wall between two windows. The top storey of a house of three storeys is one
  dormitory.
- `_candidates` offers the places for the newel stair, nearest the door first; the first `TRIES` (40) that leave every room walkable and
  each room reachable are taken.
- Furnishing: `taverns.INN_RECIPES` gives the taproom the tavern recipe (bar, tables with benches, kegs), the kitchen `KITCHEN` (prep table,
  washing trough, dresser, barrels, wood), a guest room `LODGING` and the garret `DORMITORY` (pallets in rows, chests, a washstand).
  The landlord's room is furnished as a solar and the gallery as a landing.
- The exterior carries a lantern on a bracket 0.5 m long beside the arch (detail 0 only), on the side away from the street door.
  Trade goods, barrels and an outside stair to the first floor are not placed across the arch (`house.py`); a house whose outside stair
  would cross the arch has no outside stair.
- `walkcheck` adds a leg from the street through the passage to the yard.
- A newel stair is climbed along a line through the middle of the treads, at the radius `Newel.CLEAR` gives. The open risers catch a
  capsule on some lines of a stair and not on others 5 cm away, so `walkcheck.SPIRAL_LINES` lists three radii to try in turn, and the walk
  passes when one of them climbs and descends the whole stair.

Limits:

- A stair standing in the arcade of an arcaded inn would give the eight arcade inns a plan; the stair has no model for a flight under an
  arcade and the upper door would have to be on the outside, so those inns are not planned.
- An inn whose arch is in the back wall only is not planned, nor one where a room beside the passage has no place for its door.
- The kitchen has no spit; the hearth is the fireplace of the wall.

## Coverage

Six sample towns, 2026-12-12: fantasy, english, italian and breton at seed 4, english at seed 9 and italian at seed 11. The
engine's character controller walks every planned building (`walkcheck`): from the street into every room, up every stair and
back out. 6,984 of 7,040 buildings (99.2%) are planned and all 6,984 are walked with no stop. The first rules planned 5,324 (75.6%);
the stair and door rules planned 5,516 (78.4%); the trade shops and taverns, inns and cross wings brought it to the 6,984.

| town | buildings | first rules | stair and door rules | now |
|---|---|---|---|---|
| fantasy 4 | 1,194 | 948 (79.4%) | 957 (80.2%) | 1,185 (99.2%) |
| english 4 | 1,198 | 921 (76.9%) | 910 (76.0%) | 1,187 (99.1%) |
| english 9 | 1,138 | 885 (77.8%) | 910 (80.0%) | 1,126 (98.9%) |
| italian 11 | 1,153 | 857 (74.3%) | 921 (79.9%) | 1,149 (99.7%) |
| italian 4 | 1,152 | 822 (71.4%) | 893 (77.5%) | 1,142 (99.1%) |
| breton 4 | 1,205 | 891 (73.9%) | 925 (76.8%) | 1,195 (99.2%) |

| kind | buildings | first rules | stair and door rules | now |
|---|---|---|---|---|
| house | 3,369 | 2,774 (82%) | 2,861 (85%) | 3,362 (99.8%) |
| tenement | 1,648 | 1,191 (72%) | 1,158 (70%) | 1,637 (99.3%) |
| merchant | 920 | 652 (71%) | 737 (80%) | 913 (99.2%) |
| shop | 728 | 597 (82%) | 646 (89%) | 728 (100%) |
| hovel | 107 | 89 (83%) | 93 (87%) | 107 (100%) |
| civic | 50 | 21 (42%) | 21 (42%) | 46 (92%) |
| inn | 218 | 0 | 0 | 191 (87.6%) |

Planned of all, by kind and town:

| town | house | tenement | merchant | shop | hovel | civic | inn |
|---|---|---|---|---|---|---|---|
| fantasy 4 | 559/559 | 309/311 | 155/156 | 115/115 | 15/15 | 5/6 | 27/32 |
| english 4 | 559/559 | 313/315 | 155/156 | 115/115 | 15/15 | 5/6 | 25/32 |
| english 9 | 532/538 | 295/298 | 142/144 | 111/111 | 21/21 | 7/7 | 18/19 |
| italian 11 | 612/612 | 144/145 | 168/169 | 137/137 | 21/21 | 14/14 | 53/55 |
| italian 4 | 541/542 | 256/258 | 138/139 | 135/135 | 20/20 | 10/11 | 42/47 |
| breton 4 | 559/559 | 320/321 | 155/156 | 115/115 | 15/15 | 5/6 | 26/33 |

The 56 that remain:

| buildings | reason |
|---|---|
| 18 | no place for a stair: houses and tenements of three storeys whose ground floor is 2.9 to 3.1 m by 3.5 to 4.0 m inside |
| 7 | no place for a stair: merchants whose ground floor is 1.2 to 1.6 m deep behind a 2.4 m arcade |
| 4 | no place for a stair: civic buildings of 3 storeys behind an arcade 1.4 to 1.7 m deep inside |
| 8 | no place for a stair: inns of 2 and 3 storeys whose ground floor is 1.3 to 1.7 m deep behind an arcade |
| 8 | inns whose carriage arch is in the front wall only |
| 7 | inns with no place for the door from the passage into a room |
| 3 | inns whose front door opens into a room too narrow |
| 1 | an inn with no place for a stair beside the passage |

What changed the numbers:

- A storey under 2.5 m is raised to 2.5 m in the build with an inside. Stairs one above another under 2.3 to 2.4 m storeys read
  1.5 to 1.7 m of headroom at every spread and width, which rejected most four-storey merchants and the stairs of many
  three-storey houses. At 2.5 m the 1.8 m half-turn stair reads 1.86 m and the 1.6 m one 1.72 to 1.79 m. The town's own exterior
  keeps the heights the town gave it.
- The newel stair takes the plans with a ground floor of 3.0 to 4.2 m by 3.5 to 4 m.
- A house too narrow for a stair and two doors is built without its back door (`plan_house`).
- A cross wing's front door is placed beside the wing by `wing_layout`; the planner refuses a plan whose front door is still
  within 0.45 m of the wing.
- The ground floor of a building behind an arcade stands 2.4 m back from its upper storeys. The door's leaf and the walker's first
  position are placed from the ground storey's own front wall (`Storey.front`).
- A hovel keeps its fireplace only where the door can be reached round it.
- A house with a carriage arch is planned as an inn: 191 of 218 are planned where none were.
- A house with a cross wing has rooms in the wing: 486 of the 553 buildings with a wing 0.8 m or more deep. Of the other 67, 13 stand
  behind an arcade, which has no doorway, 53 have a wing the planner refused or one that cost a shop a piece of its trade, and one is not planned.

The merchants, inns and civic buildings behind an arcade have a ground floor 1.2 to 1.7 m deep, in which a stair 0.85 m wide with its
rails leaves less than the 0.7 m a body needs to pass. A stair standing in the arcade would give them a plan. The civic buildings
are meant to be hero buildings.

### Trade shops and taverns

The same six towns, 2026-12-12, each shop or tavern furnished by its recipe and walked by the engine's character controller from
the street into every room, to the customer's place at the counter or bar and to the work piece, up every stair and back.

| trade | buildings | planned and walked | placements on the ground floor, mean and range |
|---|---|---|---|
| bakery | 237 | 237 (100%) | 36.5 (2 to 86) |
| butcher | 168 | 168 (100%) | 20.4 (12 to 27) |
| chandler | 110 | 110 (100%) | 167.1 (56 to 232) |
| draper | 74 | 74 (100%) | 43.9 (17 to 63) |
| potter | 80 | 80 (100%) | 50.3 (13 to 126) |
| smithy | 59 | 59 (100%) | 23.2 (3 to 38) |
| tavern | 117 | 117 (100%) | 27.7 (16 to 39) |

All 845 are planned and all 845 walk with no stop. The placements include the goods on the shelves and counters.

What each recipe placed:

| piece | buildings | share |
|---|---|---|
| counter or bar, every trade | 824 of 845 | 98% |
| bakery oven in the fireplace's place | 210 of 237 | 89% |
| smithy forge | 57 of 59 | 97% |
| butcher chopping block | 161 of 168 | 96% |
| chandler tallow vat | 100 of 110 | 91% |
| draper table | 69 of 74 | 93% |
| potter kick wheel | 69 of 80 | 86% |
| tavern bar | 117 of 117 | 100% |
| tavern table | 117 of 117 | 100% |
| tavern table with benches or stools | 103 of 117 | 88% |

The ground floor of a tavern is mostly one room of 12 to 30 m2 with the stair, the hearth and two door zones in it. A bakery whose
chimney wall has the stair's approach beside it has no room for an oven, even at 0.72 scale; the fireplace stays and the kneading
trough is the work piece.

A hatch in the front wall is a `shop` opening in the shell. The planner and the furnisher treat it as a window (`OPEN_SILLS`), so no door
zone is kept before it and a counter stands against it.

## Toward a whole town

Not done:

- Build an interior only for the buildings near the camera; a house is about 90,000 triangles and 58 MB as a file with
  its textures.
- Share textures and furnishing meshes between houses.
- A switch from the exterior's dark windows to the hollow exterior when a house's interior loads.
- A cross wing used as the lobby of a house whose door it hides.
- A stair in the arcade of an arcaded inn.
- A plan for the ground floors under an arcade that are less than 1.7 m deep.
