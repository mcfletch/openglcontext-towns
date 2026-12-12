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
| `furnish` | rules per room kind over the furnishing library; lamps; every piece keeps the ways open |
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

## Limits

- No floor plan for the buildings of the table above, for ruins, and for a storey under 1.98 m. No inn of the sample
  towns gets one.
- One stair type (half turn), at most one partition per storey, no cellars or lofts under the roof.
- Rooms are boxes: no sloped attic ceilings, no inglenooks, oriels are not open from inside.
- A front gable, a turret or a cross wing has no inside.
- A window of the main block that looks into the space under a cross wing shows the wing's wall.
- The furnishing library's beds, food and pots are low in polygons, and read so from close by.
- Each building is alone on a flat piece of ground.

## Toward a whole town

Not done:

- Build an interior only for the buildings near the camera; a house is about 90,000 triangles and 58 MB as a file with
  its textures.
- Share textures and furnishing meshes between houses.
- A switch from the exterior's dark windows to the hollow exterior when a house's interior loads.
- Plans for inns, and a cross wing used as the lobby of a house whose door it hides.
