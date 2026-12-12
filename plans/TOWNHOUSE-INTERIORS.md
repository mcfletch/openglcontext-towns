# Town house interiors

The question: can each of a town's buildings (1,194 in the fantasy sample town) have an inside close in quality to the
hand-built tavern of `opengl_towns.heroes`? `opengl_towns.townhouse` answers it with one rule-built house to walk
through, and a survey of how many buildings the rules plan. Usage is in the README.

## Design

Each step but the last is plain data, tested without GL.

| module | what it holds |
|---|---|
| `shell` | the exterior read back: storeys, inner faces of the walls, openings, chimney side, the cross wing |
| `floorplan` | hearth, stair, partition, room kinds; a plan is returned only if every room can be walked to |
| `stairs` | a half-turn stair as treads and a landing, and the headroom over every step |
| `newel` | a spiral stair round a post in a square well: treads, the walker's way up and the headroom over every step |
| `walkgrid` | the floor as cells a 0.7 m body fits in |
| `furnish` | rules per room kind over the furnishing library; lamps; hands the ground floor of a trade shop or tavern to `traderooms` |
| `furnisher` | the placing moves (`at`, `against`, `open`, `beside`, `top`, `hung`, `take_hearth`) over the floor grid; each piece keeps the ways open |
| `traderooms`, `taverns` | recipes for the ground floor of a trade shop and of a tavern (below) |
| `footprints`, `tradesizes` | the floor each furnishing covers; `tools/townhouse/sizes.py` writes `tradesizes` from the models |
| `joinery`, `stairwork` | floors, ceilings, framed walls, windows, doors, fireplace, stair and rails |
| `carve` | cuts front gables and turrets out of the rooms |
| `assemble` | the glTF document: exterior, rooms, shared furnishing meshes with LODs, lights and zones, cameras |
| `walkcheck` | walks the written file with the engine's character controller |
| `survey` | planner and furnisher over every building |

The exterior is the town's own build (`compose.build_volumes`: `build_house` and the cross wing) with `Frame.hollow` set: clear glass, no dark backing quads, a front door a walker fits
through. `shell.interior_house` raises every storey under 2.5 m to 2.5 m, shortens eaves that would cross a doorway at head
height, removes the wall recess and, where `floorplan.plan_house` asks, leaves out the back door.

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

A house with a cross wing is planned as its main block. `compose.wing_layout` splits the spec into the main block (set
back by the wing's projection, with no windows on the side and back the wing covers), the wing and its position; the
exterior of the townhouse and the shell are both built from it, so the openings the plan reads are those the town builds. The
shell's front wall is the main block's, at `z = 0`, and the wing stands in front of it. The wing has no inside and its
openings keep their dark backing.

`wing_layout` places the main block's front door in front of the main block's wall: `door_x` is moved to the nearest place where the
door is at least 0.3 m clear of the wing's span, to the bay of the arcade where the ground floor has one. A door already clear is not
moved. The town's own exterior has the door there too. The plan is refused when the middle of the front door is within 0.45 m of the
wing's span, which happens where neither side of the main block has room for a door. The wing is not used as a lobby.

## Coverage

Six sample towns, 2026-12-12: fantasy, english, italian and breton at seed 4, english at seed 9 and italian at seed 11. The
engine's character controller walks every planned building (`walkcheck`): from the street into every room, up every stair and
back out. 6,810 of 7,040 buildings (96.7%) are planned and all 6,810 are walked with no stop: 4,843 with a 1.8 m half-turn stair,
1,495 with a 1.6 m one, 413 with a newel stair and 59 of one storey. The first rules planned 5,324 (75.6%); the stair and door
rules planned 5,516 (78.4%).

| town | buildings | first rules | stair and door rules | now |
|---|---|---|---|---|
| fantasy 4 | 1,194 | 948 (79.4%) | 957 (80.2%) | 1,161 (97.2%) |
| english 4 | 1,198 | 921 (76.9%) | 910 (76.0%) | 1,165 (97.2%) |
| english 9 | 1,138 | 885 (77.8%) | 910 (80.0%) | 1,110 (97.5%) |
| italian 11 | 1,153 | 857 (74.3%) | 921 (79.9%) | 1,100 (95.4%) |
| italian 4 | 1,152 | 822 (71.4%) | 893 (77.5%) | 1,102 (95.7%) |
| breton 4 | 1,205 | 891 (73.9%) | 925 (76.8%) | 1,172 (97.3%) |

| kind | buildings | first rules | stair and door rules | now |
|---|---|---|---|---|
| house | 3,369 | 2,774 (82%) | 2,861 (85%) | 3,362 (99.8%) |
| tenement | 1,648 | 1,191 (72%) | 1,158 (70%) | 1,637 (99.3%) |
| merchant | 920 | 652 (71%) | 737 (80%) | 913 (99.2%) |
| shop | 728 | 597 (82%) | 646 (89%) | 728 (100%) |
| hovel | 107 | 89 (83%) | 93 (87%) | 107 (100%) |
| civic | 50 | 21 (42%) | 21 (42%) | 46 (92%) |
| inn | 218 | 0 | 0 | 17 (8%) |

Houses, tenements, merchants, shops and hovels by town, planned of all:

| town | house | tenement | merchant | shop | hovel |
|---|---|---|---|---|---|
| fantasy 4 | 559/559 | 309/311 | 155/156 | 115/115 | 15/15 |
| english 4 | 559/559 | 313/315 | 155/156 | 115/115 | 15/15 |
| english 9 | 532/538 | 295/298 | 142/144 | 111/111 | 21/21 |
| italian 11 | 612/612 | 144/145 | 168/169 | 137/137 | 21/21 |
| italian 4 | 541/542 | 256/258 | 138/139 | 135/135 | 20/20 |
| breton 4 | 559/559 | 320/321 | 155/156 | 115/115 | 15/15 |

The 230 that remain:

| buildings | reason |
|---|---|
| 193 | a carriage arch runs through the ground floor (inns) |
| 18 | no place for a stair: houses and tenements of three storeys whose ground floor is 2.9 to 3.1 m by 3.5 to 4.0 m inside |
| 7 | no place for a stair: merchants whose ground floor is 1.2 to 1.6 m deep behind a 2.4 m arcade |
| 8 | no place for a stair: inns of 2 and 3 storeys whose ground floor is 1.3 to 1.7 m deep behind an arcade |
| 4 | no place for a stair: civic buildings of 3 storeys behind an arcade 1.4 to 1.7 m deep inside |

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

The merchants, inns and civic buildings behind an arcade have a ground floor 1.2 to 1.7 m deep, in which a stair 0.85 m wide with its
rails leaves less than the 0.7 m a body needs to pass. A stair standing in the arcade would give them a plan. The civic buildings
are meant to be hero buildings.

### Trade shops and taverns

The same six towns, 2026-12-12, each planned shop or tavern furnished by its recipe and walked by the engine's character controller from
the street into every room, to the customer's place at the counter or bar and to the work piece, up every stair and back.

| trade | buildings | planned | walked | pieces on the ground floor | goods |
|---|---|---|---|---|---|
| bakery | 237 | 205 (86%) | 205 | 9 to 12 | 24 to 38 |
| butcher | 168 | 160 (95%) | 160 | 11 to 13 | 8 |
| chandler | 110 | 98 (89%) | 98 | 11 to 13 | 153 to 169 |
| draper | 74 | 71 (96%) | 71 | 11 to 14 | 28 to 38 |
| potter | 80 | 61 (76%) | 61 | 9 to 12 | 32 to 49 |
| smithy | 59 | 51 (86%) | 51 | 9 to 14 | 13 to 15 |
| tavern | 107 | 89 (83%) | 89 | 16 to 28 | none |

735 of 835 (88%) are planned and all 735 walk with no stop. The pieces column is the range of the six towns' means.

| town | bakery | butcher | chandler | draper | potter | smithy | tavern |
|---|---|---|---|---|---|---|---|
| fantasy 4 | 30 of 35 | 26 of 27 | 18 of 20 | 13 of 13 | 10 of 12 | 8 of 8 | 13 of 18 |
| english 4 | 31 of 35 | 26 of 27 | 19 of 20 | 12 of 13 | 9 of 12 | 8 of 8 | 14 of 18 |
| english 9 | 33 of 39 | 21 of 22 | 10 of 15 | 11 of 11 | 11 of 15 | 7 of 9 | 20 of 25 |
| italian 4 | 38 of 43 | 32 of 35 | 14 of 14 | 14 of 15 | 13 of 17 | 10 of 11 | 14 of 14 |
| italian 11 | 42 of 50 | 29 of 30 | 19 of 21 | 8 of 9 | 9 of 12 | 10 of 15 | 13 of 14 |
| breton 4 | 31 of 35 | 26 of 27 | 18 of 20 | 13 of 13 | 9 of 12 | 8 of 8 | 15 of 18 |

Shops fail to plan for the reasons of the table above; the 100 that do not plan here are among its 1,524. Taverns are houses and
tenements; the 218 inns have a carriage arch and no plan.

What each recipe placed in the 735 planned houses:

| piece | houses | share |
|---|---|---|
| counter, every shop | 646 of 646 | 100% |
| work piece (forge, oven, hooks, vat, kiln, cutting table, trough, block, wheel, display) | 603 of 646 | 93% |
| smithy forge in the fireplace's place | 47 of 51 | 92% |
| bakery oven in the fireplace's place | 159 of 205 | 78% |
| tavern bar | 79 of 89 | 89% |
| tavern table | 82 of 89 | 92% |
| tavern table with benches or stools | 25 of 89 | 28% |

The ground floor of a tavern is mostly one room of 12 to 30 m2 with the stair, the hearth and two door zones in it, which holds a bar
or tables and seldom both with seats. A bakery whose chimney wall has the stair's approach beside it has no room for an oven, even at
0.72 scale; the fireplace stays and the kneading trough is the work piece.

A hatch in the front wall is a `shop` opening in the shell. The planner keeps a door zone before it and counts it as a door landing, which
takes the floor a counter wants; the furnisher treats it as a window (`OPEN_SILLS`), and the planner could do the same.


## Toward a whole town

Not done:

- Build an interior only for the buildings near the camera; a house is about 90,000 triangles and 58 MB as a file with
  its textures.
- Share textures and furnishing meshes between houses.
- A switch from the exterior's dark windows to the hollow exterior when a house's interior loads.
- Plans for inns, and a cross wing used as the lobby of a house whose door it hides.
- An inside for the cross wing.
- A plan for the ground floors under an arcade that are less than 1.7 m deep.
