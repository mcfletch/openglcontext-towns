# The hero town

A hand-composed village of about forty generated buildings round the Wyvern's Nest, in farmland and tree clumps on rolling hills, delivered as a
3D Tiles set. `oglc-herotown build OUT` writes it; `oglc-herotown view OUT --camera gate-approach` opens it.

The layout is custom code (`openglcontext_towns.herotown`). Every ordinary building comes from the generator: a layout slot becomes a `Plot`
and `derive_building` makes the `BuildingSpec`, so a new generator changes every building and the layout does not change. The style is
`fantasy`: steep tiled and thatched roofs, timber and plaster, as the tavern's own style. Axes: x east, z south, y up, metres.

## Story

The tavern began as an imperial watchtower of the old empire, a drum tower built to watch the road. The garrison left when the empire
withdrew and wyverns nested in the broken top. A sellsword, Torvald Hask, cleared them out with his wife Mirelle and made the tower his home;
he then made the home a tavern (the history is in `plans/HERO-BUILDINGS.md`). Farmers came to live under the protection of a retired
adventurer and of the tavern, and built a palisade. The farmers live in the village and work the fields round it.

The rear gate and the postern are the tower's old garrison doors. On this hill three sides are cliff, so neither opens onto a path:

- the rear gate at world (0, -46.5) opens onto the platform's north rim, a ledge 8.5 m deep above a sheer drop of 6.8 m. It was the
  hauling door; stores came up from the track behind the hill on a rope, and no hoist is built;
- the postern at world (22.4, -15) opens onto the east rim, a ledge 5.6 m deep above a drop of 7.7 m. It is the family's way out
  by rope in a siege.

Neither door leads anywhere a walker can go; the walker's way up and down is the causeway.

## Land

The land is a disc of radius 540 m centred on (0, 28), the middle of the palisade. `terrain.RollingTerrain(seed, relief=10, scale=170)` makes the
hills: over windows of 200 m outside the village the ground spans 3.9 to 12.3 m from lowest to highest, 8.8 m on average (the test holds the mean between 5 and 10 m). `terrain.Calmed`
holds the ground within 150 m of the village to 28 % of that relief and blends out by 260 m, so the village sits on gentle ground (1.8 m from lowest to highest across it). There is no river, stream or water anywhere; `water()` answers False over the whole land.

### The hill

`cliffs.CliffHill` is one height function: the platform, its faces, and the causeway. The platform is 56 m east to west and 88 m north to south
with corners rounded at 14 m, centred on (0, -11), at a height 8.0 m above the surrounding ground (absolute 10.02 m). Its faces are chosen by
the direction of the outward normal:

| face | bearing | kind | drop | steepest |
| --- | --- | --- | --- | --- |
| west | 270 | cliff | 7.7 m | 85 degrees |
| north | 180 | cliff | 6.8 m | 84 degrees |
| east | 90 | cliff | 7.7 m | 85 degrees |
| south | 0 | scarp (masonry), the causeway leaves it | 1.3 m at the road | 9 degrees on the road |

Between the faces the corners are scree gullies whose slope peaks at 1.45 (55 degrees), steeper than the walker's 50 degree limit. The causeway is a graded
road on fill, 68.3 m long, 4.6 m wide, falling from 10.02 m at the platform to 2.76 m at its foot, a grade of 10.6 % (6.1 degrees), with a
revetment wall of dressed stone on each side where the fill is taller than 0.25 m. It starts at (0, 33) and ends at the plaza at (-2, 99.5).

Tests (`tests/test_herotown_site.py`, `tests/test_herotown_walk.py`):

- the platform is level to 1e-6 m at the tavern's height;
- on the gradient of the height function at 1 m and 0.5 m, with a cell walkable below 50 degrees, the village and the platform are connected,
  and with the causeway's cells removed they are not: exactly one way up;
- walking the engine's character controller (`herotown.walkcheck`) from the road outside the gate through the gate, round the well, up
  the causeway to the tavern's gate arrives; walked at the west, north and east cliffs from the ground below it stops at each foot
  (x = -29.5, z = -57.8, x = 29.8 against feet of -28, -55, 28);
- three faces drop more than 5 m inside 3 m.

### Tavern placement

The tavern's tile (`tiles/tavern.glb`, 171 MB, built by `heroes.tavern.build.build_tavern(ground=False)`) is placed with the tower's centre at
(0, 5) and its ground at the platform's height. Its street gate falls at (0, 28), five metres inside the platform's front edge, so the gate
faces the causeway, which is the only way down. Its curtain wall spans x -21.8 to 22.4 and z -46.5 to 28 on a platform that spans x -28 to 28 and
z -55 to 33.

## The palisade

`fortifications.palisade_run`, `palisade_tower`, `palisade_gate` and `palisade_pieces` draw a palisade round a closed ring. The ring is a
superellipse of exponent 2.3 with half axes 110 m east to west and 128 m north to south, centred on (0, 28): 768 m round, enclosing 4.6 ha,
from z -100 to 156. It is made of 115 runs of at most 8 m of peeled stakes with a wall-walk and 20 watch towers, and has one gate-house,
11.2 m between its tower faces, at the middle of the south edge (0, 155.8). The gate leaves stand open. No tower stands within
11.6 m of the gate. `tests/test_herotown_layout.py` checks that the runs join end to end with exactly one gap, of the gate's width.

## The village

`herotown.village` lays 12 lanes (the gate lane 3.7 m half width, the ring and the two south streets 2.4 m, the back and link lanes 1.3 m)
and `place_slots` puts plots along them in 16 rows. A plot is at least 14.5 m from the platform's edge (`HILL_CLEAR`: the cliffs' talus ends
about 14 m out), clear of the plaza, the causeway, every lane and every other plot, and inside the palisade by at least 4.5 m. The well stands at
(0, 108) in a paved plaza of 8.5 m radius, the only well. No house stands directly north of the hill, where the palisade comes within 45 m of the platform.

Buildings: 39 and 4 animal pens.

| kind | count | where |
| --- | --- | --- |
| house | 34 | all rings |
| smithy | 1 | west side of the gate lane |
| bakery | 1 | east side of the gate lane |
| barn | 3 | the poorest back and south plots |
| pen (pigs, sheep, cattle or hens; fence, trough, haystack) | 4 | back and south lanes |

Wealth falls with distance from the hill, `wealth = clip(0.94 - 0.0095 (d - 14), 0.06, 0.94)` for `d` metres from the platform's edge, so it is
monotone by construction and each plot carries it to the generator: near 8 buildings (wealth 0.62 and over), middle 21, edge 10. The generator
turns wealth into the building: a merchant's house on the richest ground, a plain house, a hovel on the poorest. The smithy and the bakery are
the only shops; no market, no other trade. The count of 39 is the number of plots of 5 to 10 m frontage that fit along the lanes between 14.5 m off the hill and the wall inside
the enclosure of 4.6 ha, within the brief's 25 to 40.

## The road and the fields

The road runs east and west across the land at about 13 m beyond the gate (z = ROAD_Z), winding 11 m over the hills, 6.4 m wide and gravelled, and a
short stub joins it to the gate. Two cart tracks leave it for the north, one at x = -240 and one at x = 255, so the road has crossings.

`farmland.allocate_parcels` makes 35 field parcels, 25.5 ha, in the ring from 150 m of the middle out to 528 m, which is 400 m beyond the
palisade where it is farthest from the middle, over ground below a slope of 0.28 and at least 70 m from the hill, away from the road,
the tracks and the tree clumps. The crops are pasture 9, meadow 6, ploughed 4, barley 4, wheat 3, flax 3, beans 2, oats 2, fallow 1 and
stubble 1, each a picture with strips of a colour variant, a headland, hedges, walls or fences by slope, and gates (`farmland`). Two
field paths run from the road outward along parcel boundaries.

## Tree clumps

`herotown.clumps.clump_centres` throws darts over the allowed ground (outside the village, 90 m from the hill, 18 m from the road,
slope below 0.3) with a minimum distance of `0.85 * 96 = 82 m`, then adds a clump wherever ground remains more than 130 m from every clump.
`make_clumps` puts 5 to 10 trees in each, no two closer than 2.6 m, mostly two species, with the tallest at the middle. 92 clumps hold
696 trees (323 maple, 280 fir, 93 oak); the species are maple (4 forest-demo models), fir and oak from the forest demo's assets.

Coverage is measured as the share of 36 ten-degree sectors round a viewpoint that hold a clump between 20 and 400 m away (a clump
covers the sectors its radius subtends). From the village centre it is 0.97, from the hilltop 0.94, from the gate 0.97, from the east
field (250, 120) 0.89 and from the west field (-250, 200) 0.86.

Each tree is the model at its height near a walker (detail 0, 3 to 15 thousand triangles) and a stand-in of crossed leaf cards beyond
70 m (detail 1 and 2, 12 triangles). Grass is two crossed cards, a picture from the forest demo's grass, 34 tufts for each clump near and 12 at
walking distance.

## Small features

Thirty-one wayside pieces (`openglcontext_towns.wayside`, a registry of `Wayside(name, build, radius, reason, siting, triangles)`), 39
placements by siting:

| siting | pieces |
| --- | --- |
| hilltop story | wyvern_bones (3,020 triangles, a generated model), grave_markers |
| crossroads | signpost, wayside_cross, gibbet_empty |
| roadside | imperial_milestone (2), shrine_niche, paved_road_fragment |
| gate | gatepost_eagle (a generated eagle model), rut_puddles |
| field | scarecrow (2), hay_wagon, hay_rick (2), well_head_field, plough, harrow, shepherds_hut, boundary_hedgerow_gap, leaning_barn_ruin, standing_stone |
| yard | beehive_row (2), washing_line (2), wood_stack (2), dung_heap (2) |
| village | dovecote, trough_and_pump, swing |
| edge of wood | charcoal_clamp, fox_den, hunters_hide |
| cliff foot | stone_cairn (2) |

`herotown.layout._feature_sites` chooses the places from the plan and the siting of each piece.

## Performance

Tiles are 80 m cells in three bands (`TownTiles`: full within 70 m, walking within 200 m, far beyond), written as 3D Tiles with the
tavern's tile drawn with them. Buildings, stakes, trees, fields and ground are built per tile at the band's detail; the ground is 2, 4 and 8 m
cells by band and a field's ground is one surface per crop and parcel. The counts are in the table below and come from
`oglc-herotown stats`.

### Counts

From `oglc-herotown stats` over the built tile set (seed 7, extent 590 m, 337 tiles in 256 cells, 982 MB of tiles, 124 s to build):

| tiles | count | draw calls (min to max, median) | triangles (min to max, median) |
|---|---|---|---|
| full, 80 m cells | 256 | 2 to 47, 11 | 6,400 to 218,430, 13,676 |
| walking groups | 64 | 2 to 36, 16 | 6,400 to 95,852, 6,746 |
| far groups | 16 | 7 to 13, 13 | 3,230 to 20,849, 3,955 |
| apron | 1 | 1 | 27,360 |
| tavern | 1 | 1,202 | 1,352,414 over three levels, 823 instances |

The tavern tile carries `MSFT_lod` chains: 984,978 triangles at the first level, 198,311 at the second and 12,379 at the third, in 382 chains. A
viewer draws one level of each chain, so the tavern costs about 1.1 million triangles from the forecourt and about 0.4 million from the village.

From the hilltop, at (0, -20), counting every level of the tavern: full tiles 60 draw calls and 131,242 triangles, walking groups 64 and 45,520, far
groups 238 and 105,672, apron and tavern 1,203 and 1,379,774; 1,565 draw calls and 1,662,208 triangles. Without the tavern the view is 362 draw calls
and 282,434 triangles. These counts are upper bounds; no frame time was measured on a GPU.

## Tests

- `tests/test_herotown_site.py`: platform level, one walkable way up at 1 and 0.5 m, causeway grade, three cliffs, relief 5 to 10 m, no water,
  the palisade ring, the well.
- `tests/test_herotown_village.py`: 25 to 40 buildings, exactly two trades, pens and barns, no overlap, everything inside the palisade and
  off the hill and the causeway, wealth falling with distance, the wealth function monotone, determinism.
- `tests/test_herotown_clumps.py`: 5 to 10 trees, mixed species and sizes, spacing, gap, direction coverage.
- `tests/test_herotown_layout.py`: the palisade closed but for one gate, one well, generated buildings and two trades, nicer homes nearer the hill,
  the road past the gate, fields to 400 m and off steep ground, clump and feature rules, no water, and the contract that a changed styling seed or
  style changes the buildings' looks and no building's origin, yaw, kind, trade or plot.
- `tests/test_herotown_walk.py`: the engine's character walks the causeway and stops at each cliff.
