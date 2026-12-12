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
through. `shell.interior_house` raises a ground storey under 2.5 m, shortens eaves that would cross a doorway at head
height, and removes the wall recess.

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

A stair is 1.8 m wide (`STANDARD`) or, where that finds no place, 1.6 m (`COMPACT`). A 1.5 m stair was tried and dropped: the
engine's character controller (a 0.6 m capsule) stalls on one in about half of the houses it is put in.

- `Stair.spread` deepens the treads of a short flight toward the full run, so that the floor above a lower storey's flight
  does not start over the steps of the flight below it. The planner tries a spread of 0, 0.5 and 1 and takes the first that
  gives headroom.
- `stairs.headroom` walks a 0.6 m capsule with a round head along both flights of every stair in 5 cm steps, standing on
  the highest step within its radius. What is overhead is the steps of the stair above, the floor lip and the ceiling. A stair is
  used when the least reading is at least 1.78 m. Readings from 1.75 to 1.76 include two stairs of four storeys that the
  controller does not walk, and the stairs that read 1.762 or more are all walked.
- Rails along an open side and across the far end stand 5 cm outside the treads, so the whole width of a flight is the walker's.
  `Stair.railed` is the floor the stair and those rails take; the walk grid, the furnisher and the partitions keep off it. On an
  upper floor the posts at the near end of the stairwell are in the walker's way too, and `Stair.near_rails` gives the floor they
  take: the corner beside the flight that arrives and, on the top floor, the rail across the half beside the flight that climbs.
  The walk grid keeps off those as well.
- Every door of an outside wall has a landing 0.6 m inside it, `door_landing`, that a walker reaches on the unfurnished floor
  and on the furnished one. The stair keeps off each door's zone at two depths in turn (1.15 m front and 0.85 m back, then 0.6 m
  with no margin); the floor swept by the open front door's leaf is kept clear at both.

## Cross wings

A house with a cross wing is planned as its main block. `compose.wing_layout` splits the spec into the main block (set
back by the wing's projection, with no windows on the side and back the wing covers), the wing and its position; the
exterior of the townhouse and the shell are both built from it, so the openings the plan reads are those the town builds. The
shell's front wall is the main block's, at `z = 0`, and the wing stands in front of it. The wing has no inside and its
openings keep their dark backing.

The plan is refused when the middle of the front door is within 0.45 m of the wing's span, since the door is then behind the
wing, as it is in the town's own exterior. The wing is not used as a lobby.

## Coverage

Six sample towns, 2026-12-12: fantasy, english, italian and breton at seed 4, english at seed 9 and italian at seed 11. The
engine's character controller walks every planned house (`walkcheck`): from the street into every room, up every stair and
back. 5,516 of 7,040 buildings (78.4%) are planned; the first rules planned 5,324 (75.6%).

| town | buildings | first rules | now |
|---|---|---|---|
| fantasy 4 | 1,194 | 948 (79.4%) | 957 (80.2%) |
| english 4 | 1,198 | 921 (76.9%) | 910 (76.0%) |
| english 9 | 1,138 | 885 (77.8%) | 910 (80.0%) |
| italian 11 | 1,153 | 857 (74.3%) | 921 (79.9%) |
| italian 4 | 1,152 | 822 (71.4%) | 893 (77.5%) |
| breton 4 | 1,205 | 891 (73.9%) | 925 (76.8%) |

| kind | buildings | first rules | now |
|---|---|---|---|
| house | 3,369 | 2,774 (82%) | 2,861 (85%) |
| tenement | 1,648 | 1,191 (72%) | 1,158 (70%) |
| merchant | 920 | 652 (71%) | 737 (80%) |
| shop | 728 | 597 (82%) | 646 (89%) |
| hovel | 107 | 89 (83%) | 93 (87%) |
| civic | 50 | 21 (42%) | 21 (42%) |
| inn | 218 | 0 | 0 |

The 1,524 that remain:

| buildings | reason |
|---|---|
| 463 | no place for a stair |
| 471 | the ground floor cannot be walked round its stair |
| 89 | an upper floor cannot be walked round its stair |
| 308 | the front door stands behind the cross wing |
| 193 | a carriage arch runs through the ground floor |

Where the rest fail:

- No place for a stair, and a ground floor that cannot be walked round its stair: mostly tenements and houses 3 to 4 m
  inside, with a door at the middle of the front and the back. The two door zones, the hearth and a 1.6 m by 2.6 m stair leave no
  position from which both doors and every room can be reached. Four-storey merchants whose upper storeys are 2.3 m or lower read
  under 1.78 m of headroom at every spread.
- Stairs and doors ask for more than the first rules did: a landing inside every outside door, rails and posts outside the
  treads, and headroom of 1.78 m. 207 buildings of the sample towns that the first rules planned
  have no plan under them. The engine controller walks all 5,516 that are planned.
- A cross wing hides the front door of more than half the buildings that have one (308 of 553).
- Inns have a carriage arch through the ground floor.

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

## Limits

- No floor plan for the buildings of the table above, for ruins, and for a storey under 1.98 m. No inn of the sample
  towns gets one.
- One stair type (half turn), at most one partition per storey, no cellars or lofts under the roof.
- Rooms are boxes: no sloped attic ceilings, no inglenooks, oriels are not open from inside.
- A front gable, a turret or a cross wing has no inside.
- A window of the main block that looks into the space under a cross wing shows the wing's wall.
- A shop's ground floor is one entry room, or the entry room and one more; a tavern has no kitchen apart from its common room, and a baker's or smith's fire is the fireplace's place.
- The furnishing library's beds, food and pots are low in polygons, and read so from close by.
- Each building is alone on a flat piece of ground.

## Toward a whole town

Not done:

- Build an interior only for the buildings near the camera; a house is about 90,000 triangles and 58 MB as a file with
  its textures.
- Share textures and furnishing meshes between houses.
- A switch from the exterior's dark windows to the hollow exterior when a house's interior loads.
- Plans for inns, and a cross wing used as the lobby of a house whose door it hides.
