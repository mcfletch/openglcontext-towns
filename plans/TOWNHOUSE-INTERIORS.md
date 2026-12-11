# Town house interiors

The question: can each of a town's buildings (1,194 in the fantasy sample town) have an inside close in quality to the
hand-built tavern of `opengl_towns.heroes`? `opengl_towns.townhouse` answers it with one rule-built house to walk
through, and a survey of how many buildings the rules plan. Usage is in the README.

## Design

Each step but the last is plain data, tested without GL.

| module | what it holds |
|---|---|
| `shell` | the exterior read back: storeys, inner faces of the walls, openings, chimney side |
| `floorplan` | hearth, stair, partition, room kinds; a plan is returned only if every room can be walked to |
| `stairs` | a half-turn stair as treads and a landing, and the headroom over every step |
| `walkgrid` | the floor as cells a 0.7 m body fits in |
| `furnish` | rules per room kind over the furnishing library; lamps; every piece keeps the ways open |
| `joinery`, `stairwork` | floors, ceilings, framed walls, windows, doors, fireplace, stair and rails |
| `carve` | cuts front gables and turrets out of the rooms |
| `assemble` | the glTF document: exterior, rooms, shared furnishing meshes with LODs, lights and zones, cameras |
| `walkcheck` | walks the written file with the engine's character controller |
| `survey` | planner and furnisher over every building |

The exterior is `build_house` with `Frame.hollow` set: clear glass, no dark backing quads, a front door a walker fits
through. `shell.interior_house` raises a ground storey under 2.5 m, shortens eaves that would cross a doorway at head
height, and removes the wall recess.

Each room is one mesh and its lights are named by a zone round it. The stair is one mesh that reaches every room's zone,
so the underside of an upper flight is lit from the room below.

## Coverage

The fantasy sample town, 2026-12-11. 948 of 1,194 buildings (79%) get a floor plan, and the engine's character
controller walks all 948 from the street into every room and back. The other 246:

| buildings | reason |
|---|---|
| 118 | no place for a stair |
| 57 | the main block is set back behind a cross wing |
| 42 | the ground floor cannot be walked round its stair |
| 29 | a carriage arch runs through the ground floor |

| kind | planned |
|---|---|
| house | 482 of 559 |
| tenement | 233 of 311 |
| merchant | 119 of 156 |
| shop | 99 of 115 |
| hovel | 12 of 15 |
| civic | 3 of 6 |
| inn | 0 of 32 |

## Limits

- No floor plan for cross wings, carriage arches, ruins, and buildings with no place for a stair. No inn of the sample
  town gets one.
- One stair type (half turn), at most one partition per storey, no cellars or lofts under the roof.
- Rooms are boxes: no sloped attic ceilings, no inglenooks, oriels are not open from inside.
- A front gable or turret has no inside.
- The furnishing library's beds, food and pots are low in polygons, and read so from close by.
- Each building is alone on a flat piece of ground.

## Toward a whole town

Not done:

- Build an interior only for the buildings near the camera; a house is about 90,000 triangles and 58 MB as a file with
  its textures.
- Share textures and furnishing meshes between houses.
- A switch from the exterior's dark windows to the hollow exterior when a house's interior loads.
- Plans for cross wings and inns.
