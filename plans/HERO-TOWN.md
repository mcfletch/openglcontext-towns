# The hero town

A hand-composed village of about forty generated buildings round the Wyvern's Nest, in farmland and tree clumps on rolling hills, delivered as a
3D Tiles set. `oglc-herotown build OUT` writes it; `oglc-herotown view OUT --camera gate-approach` opens it.

The layout is custom code (`openglcontext_towns.herotown`). Every ordinary building comes from the generator: a layout slot becomes a `Plot`
and `derive_building` makes the `BuildingSpec`, so a new generator changes every building and the layout does not change. The style is
`fantasy`: steep tiled and thatched roofs, timber and plaster, as the tavern's own style. Axes: x east, z south, y up, metres.

## Story

The empire raised the stronghold on the hill: the fortified walls and the tower, a round drum tower built to watch the road, massive
dressed and fieldstone work that stands over everything round it. The empire's resources went no further than the stronghold. The garrison
left when the empire withdrew, and wyverns nested in the broken top of the tower.

A sellsword, Torvald Hask, cleared them out with his wife Mirelle and retired there, because it was a solid stronghold to put to his own
use. Years later, long out of adventuring and with his fortune squandered, he made the ground floor a tavern, which earns him a modest
income. The floors above are kept up modestly, and a few trophies are what is left of the fortune (the history is in
`plans/HERO-BUILDINGS.md`).

Torvald is old now. His knee will not take him up a ladder to the palisade, and he can no longer hold off what he once cleared out of
this country. The things in the wood know it. They have been at the palisade by night, the farthest shed has been given up to them,
and they are about to come in force. The village patches its stakes, keeps fires burning outside the gate and waits.

The village and its palisade are the work of common folk, refugees among them, who came to be safe near the adventurer's home. They work
the fields round it. Their houses are cheap timber, wattle and daub, thatch and shingle, with reused and salvaged material, patched,
added to as more people arrived, and built in whatever gaps were left. The palisade is their own timber work. None of it is imperial: what
the empire left below the hill is the old paved road, and now and then a fallen dressed block reused in a footing or a step. The houses
nearer the hill are the better ones and those by the palisade the poorer; all their owners are ordinary people.

The rear gate and the postern are the tower's old garrison doors. On this hill three sides are cliff, so neither opens onto a path:

- the rear gate at world (0, -46.5) opens onto the platform's north rim, a ledge 8.5 m deep above a drop of 4.5 m to the foot. It was the
  hauling door; stores came up from the track behind the hill on a rope, and no hoist is built;
- the postern at world (22.4, -15) opens onto the east rim, a ledge 5.6 m deep above a drop of 5.4 m. It is the family's way out
  by rope in a siege.

Neither door leads anywhere a walker can go; the walker's way up and down is the causeway.

## Land

The land is a disc of radius 540 m centred on (0, 28), the middle of the palisade. `terrain.RollingTerrain(seed, relief=10, scale=170)` makes the
hills: over windows of 200 m outside the village the ground spans 3.9 to 12.3 m from lowest to highest, 8.8 m on average (the test holds the mean between 5 and 10 m). `terrain.Calmed`
holds the ground within 150 m of the village to 28 % of that relief and blends out by 260 m, so the village sits on gentle ground (1.8 m from lowest to highest across it). There is no river, stream or water anywhere; `water()` answers False over the whole land.

### The hill

`cliffs.CliffHill` is one height function: the platform, its faces, the flank under them, and the causeway. The platform is a rounded rectangle 56 m
east to west and 88 m north to south with corners rounded at 14 m, centred on (0, -11), at a height of `site.TOP_RISE` (15 m) above the surrounding
ground (absolute 17.02 m); the faces, the way up and the tower as the village sees it follow that one number. `Outline` moves its edge in and out by a field of its own on each side, from 0.6 m inside the rectangle to 6.7 m outside it (7.2 m across
the platform's whole edge); the standard deviation of the edge's offset is 0.2 m on the south, 1.1 m on the north, 1.4 m on the east and 2.5 m on
the west, so no side is straight. The tavern's curtain wall and forecourt stand at least 2 m inside the edge. The edge is 284 m long.

Each face is `STEPS` (4) ledges: a riser, a tread under it, and the next riser, with a turf lip at the top. The widths and heights of the
ledges, the vertical joints that cut a face back by up to 0.4 m, and the recesses that cut it back by up to 0.6 m on a noise of about 9 m all vary
along the edge. The faces blend by the direction of the outward normal:

| face | bearing | kind | drop to the foot | run out to the foot | rock |
| --- | --- | --- | --- | --- | --- |
| west | 270 | cliff | 11.9 m | 3.6 m | strata (`cliff_side`) |
| north | 180 | cliff | 11.5 m | 2.4 m | cracked limestone (`marble_cliff_02`) |
| east | 90 | cliff | 13.3 m | 2.1 m | strata |
| south | 0 | bank, the causeway leaves it | 0.82 of the rise | | cracked limestone |

At the foot of a face the ground eases out as a talus of 31 degrees at its steepest, falling as `(1 - e) ** 1.6` to the base terrain; no part of the flank
is steeper than 35 degrees (31.6 measured, mean 14.6) and its toe is at most 13.9 m from the edge, inside `network.hill_clearance`'s 14.5 m floor, so
`HILL_CLEAR` is unchanged. The faces and the first 3.5 m of talus are strips of `cliffs.rock_face`, a grid whose rows lie at the breaks of the ledges and
every vertex of which is on the height function; some risers are undercut in the mesh by up to 0.55 m. The flank beyond is `hillrock.draw_flank`, on the
ground's own lattice (2, 4 and 8 m a cell by level of detail) cut into four, scree where it is steep and turf tinted toward soil near the rock, so the
ground, the flank and the strips cover the plane without a gap. `CliffHill.tuck` sinks the flank under the strips where the lattice would pass above
the ledges.

`hillrock.HillRock` places 32 boulders and 612 pieces of scree along the foot, once for the whole hill from the seed, from the engine's lumped stone
(20, 80 or 320 triangles by size and level of detail), and grass tufts and shrubs on the lip, the ledges and the flank. A near tile of the hill is
about 19,000 triangles, 10,500 of them stones; the walking level is 9,000 and the far level 1,100.

The causeway is a graded road on fill, 73.3 m long, falling from 17.02 m at the platform's edge to 2.76 m at its foot, a grade of 19.5 %, along a line that
bends 10 m sideways (through (0, 33.7), (5, 55.7), (10, 67.7), (8, 79.7), (0, 88.7) to (-2, 99.5)), 4.0 to 5.6 m wide, with a flagstone surface level across,
a stone revetment on each side where the fill is taller than 0.25 m, a spur of earth at 24 degrees beside it and flat stones along its edges.
`terrain_height` is the ground with the spur and `height` the higher of that and the road on it.

Tests (`tests/test_herotown_site.py`, `tests/test_herotown_walk.py`):

- the platform is level to 1e-6 m at the tavern's height;
- on the gradient of the height function at 1 m and 0.5 m, with a cell walkable below 50 degrees, the village and the platform are connected,
  and with the causeway's cells removed they are not: exactly one way up;
- walking the engine's character controller (`herotown.walkcheck`) from the road outside the gate through the gate, round the well, up
  the causeway to the tavern's gate arrives; walked at the west, north and east cliffs from the ground below it stops at each foot;
- three faces drop more than 4 m inside 3 m.

### Tavern placement

The tavern's tile (`tiles/tavern.glb`, 171 MB, built by `heroes.tavern.build.build_tavern(ground=False)`) is placed with the tower's centre at
(0, 5) and its ground at the platform's height. Its street gate falls at (0, 28), five metres inside the platform's front edge, so the gate
faces the causeway, which is the only way down. Its curtain wall spans x -21.8 to 22.4 and z -46.5 to 28 on a platform whose rectangle spans x -28 to 28 and
z -55 to 33.

### The kitchen garden

The garden behind the tavern (`heroes.grounds.build_garden`) has fourteen raised beds, a pumpkin patch and a scarecrow. Its heads and
fruit are generated models (cabbages, lettuces, pumpkins, squashes, onions, the scarecrow and its ravens), and its leaves and small
plants are cards of a generated leaf atlas bent along a curve (`heroes.garden_plants`, `heroes.garden_atlas`); `tools/organics/README.md`
says how both are made. It draws under 260,000 triangles near and under 35,000 at the middle level.

## The palisade

`fortifications.palisade_run`, `palisade_tower`, `palisade_gate` and `palisade_pieces` draw a palisade round a closed ring. The ring is
made in two steps, both by `enclosure.grown_outline`. `site.make_site` draws an envelope round the lanes (each lane's reach plus 4.5 m), the room
the plots are packed into; the envelope is 3.9 ha. Once `place_slots` and `place_yards` have placed the plots and yards, `Site.fitted` draws the
palisade again round what was placed: 6.5 m beyond each plot, 3.5 m beyond each yard, 5 m beyond each lane, and `HILL_WALL` (13 m) beyond the
hill's clearance. `make_site(seed).ring` is the envelope and `build_layout(seed).site.ring` is the palisade.

`grown_outline` takes the farthest reach of the places in each direction about the centre (0, 28), part way toward their convex hull, adds a low
wobble and a few bulges outward only, slides a vertex off ground steeper than 0.35, and straightens it with a tolerance of 0.9 m, so the corners are
real corners. The palisade has 40 vertices, encloses 3.37 ha (33,665 m2) and is 709 m round. Its distance from its own centroid runs from 71 to
126 m. The gate edge is straight, 18 m long and faces south, with the wall falling back from it where the ground is steep.

The palisade is made of 103 runs of at most 8 m of peeled stakes with a wall-walk, and 18 watch towers: one at each sharp corner and one at
least every 48 m (`PALISADE_TOWER_EVERY`) between. It has one gate-house, 11.2 m between its tower faces, at the middle of the south edge
(0, 155.8). The gate leaves stand open. `tests/test_herotown_layout.py` checks that the runs join end to end with exactly one gap, of the gate's
width, that the ring is not an oval, and that towers stand at the corners and at most 60 m apart.

## The village

`herotown.network.lane_network` lays nine lanes from `rim_point` contours about the hill, bent by noise and smoothed, so none is a ring. A branch
starts on its parent's centre line, so every junction is a point both lanes pass through.

| lane | kind | half width | length |
| --- | --- | --- | --- |
| gate | main | 3.2 m | 39.6 m, from the gate to the plaza |
| west | street | 2.3 m | 174.8 m, from the plaza round the hill foot |
| east | street | 2.3 m | 127.2 m |
| south-west | lane | 1.4 m | 104.5 m, from the gate lane |
| south-east | lane | 1.4 m | 100.7 m, from the gate lane |
| link-west | lane | 1.4 m | 57.5 m, between south-west and west |
| spur-north-west | lane | 1.4 m | 46.3 m, off west |
| spur-east | lane | 1.4 m | 31.1 m, off east |
| back-south-east | lane | 1.4 m | 28.9 m, off south-east |

There are 10 junctions: the gate, west and east lanes meet at the plaza, south-west and south-east leave the gate lane, link-west joins
south-west to west, and each spur leaves its parent. The plaza has an irregular edge of 7.2 to 8.5 m about the well, reaching its full radius
where a way enters (`network.plaza_radius`).

`place_slots` walks each `Run` (a lane, a side, a stretch of it and a role) and puts a plot beside it. A plot's width and depth come from its
wealth (width about 4 to 11 m, depth `8.5 + 5.5 w`, for wealth `w`), it stands 0.8 to 2.6 m back from the lane edge, faces the lane normal within 12 degrees, and
keeps a gap of 1.8 to 3.6 m (`GAP`) to the plot before it. A plot is at least 14.5 m from the platform's edge (`HILL_CLEAR`, more where the
hill's band reaches farther), clear of the plaza, the causeway, every lane and every other plot, and inside the palisade by at least 4.5 m. The
well stands at (0, 108), the only well. No house stands directly north of the hill.

`place_yards` puts one or two small structures behind each house or barn, 32 in all: lean-tos, wood sheds, hen houses, garden beds, privies
(at most three), bee rows, wash lines, wood stacks and dung heaps, taking the kind used least so far on that ring.

Buildings: 38 and 3 animal pens.

| kind | count | where |
| --- | --- | --- |
| house | 33 | all rings |
| smithy | 1 | west side of the gate lane |
| bakery | 1 | east side of the gate lane |
| barn | 3 | the poorest plots at the ends of the south lanes |
| pen (sheep, cattle or pigs; fence, trough, haystack) | 3 | the outer ends of the south-east, spur-east and spur-north-west lanes |

Wealth falls with distance from the hill, `wealth = clip(0.94 - 0.0095 (d - 14), 0.06, 0.94)` for `d` metres from the platform's edge, so it is
monotone by construction and each plot carries it to the generator: near 13 buildings, middle 12, edge 13. The generator
turns wealth into the building: a merchant's house on the richest ground, a plain house, a hovel on the poorest. The smithy and the bakery are
the only shops; no market, no other trade.

The gap between a building and its nearest neighbour has a median of 2.8 m, a minimum of 1.8 m and a maximum of 9.2 m; four buildings (the
end of a lane) stand more than 8 m from the next.

## The gate lane

`herotown.gatelane` is the town at night: a crowded quarter from the gate, along the lane, through the well yard and up the causeway to
the stronghold, and a ring of crowded houses round the hill's foot. It is built as a tile set of its own, apart from the daytime town's.

    oglc-herotown slice OUT                    # the tile set, and what each tile costs
    oglc-herotown slice-view OUT --camera lane # gate, lane, yard, well, back, tavern, hearth, outside, ring, round, fields, road, wood
    oglc-herotown slice-walk OUT               # the character controller: the main road, the road into the forest, side streets and openings

`slice-view` sets the Vulkan renderer's fog, weather, bloom, ray occlusion, screen-space reflections, temporal upscaling
from half size and the quality ladder
(`herotown.cli.SLICE_SETTINGS`); a variable already set is kept. The sky, fog and wet ground come from the tile set's
`asset.extras.environment`, so the engine needs a 3D Tiles loader that reads its `fog`, `weather` and `dusk` records.

### Layout

`gatelane.layout` is data with no GL: house fronts, what stands against them and the ways.

- The lane is 2.5 to 4.8 m between fronts, broken along each side only where an opening passes through. Upper floors jetty 0.3 to 0.95 m over it, leaving 0.9 to 3.2 m
  of sky.
- Houses are two to four storeys, one row on the street and more behind, until the ground inside the wall takes no more.
- The palisade closes round the town and the hill, with the one gate. Watch towers stand at `TOWERS`.
- A lane 3.4 m wide (`RING_WAY`, `RING_HALF`) goes round the hill from beside the causeway on one side to the other. One row of houses
  stands against the rock, its backs 1 m into the rise; another faces it across the lane; more fill the ground out to the palisade.
- The way up follows the causeway, its fronts 3.2 m from the road's middle, their ground floors beside the causeway wall.
- The tower's finial is seen from the lane and from the well yard (`YARD_VIEW`); a house in the yard's line of sight is two storeys.
- All ground inside the wall is paved or trodden: cobbles, flags, stone gutters and mud at the edges.

### Ways

`Gatelane.ways` (`gatelane.ways`, `gatelane.layout.road`) are reserved before anything is placed. No house behind the fronts comes
within a way's `reach` of its middle, and nothing drawn stands within its `half` of it between 0.35 and 1.8 m above its floor.

| way | course | clear width |
|---|---|---|
| main road | from outside the gate (its leaves stand open), up the lane, past the well, up the causeway, through the tavern's gate to its porch | 2.5 m |
| side streets (`SIDE_STREETS`) | behind the fronts on each side, from an end of the ring lane down to the lane quarter | 2 m |
| openings (`OPENINGS`) | three a side, in the lane, at the well yard and on the climb: a 3 m break in the fronts with a room built over it, and a stair where the side street is lower | 1.2 m |
| ring lane (`RING_WAY`) | round the hill's foot, between the side streets' upper ends | 1.6 m |

`tests/test_herotown_road.py` holds the baked tiles' triangles clear of every way, and walks them with the engine's character
controller.

### The imperial road

The gate road is the empire's paved road, the one whose slabs show through the lane (`gatelane.imperial`). Outside the gate it runs
dead straight due south, through the fields and on into the forest, to z=468.

- A raised bed, cambered 8 cm: 5 m of large fitted stones, a kerb, a shoulder, a ditch each side and a bank out to 12 m from the
  middle. Its grade is the land's smoothed over 24 m, so it cuts through rises and banks over hollows.
- Stones are solid, each with a worn edge and its own settle and tilt; some are cracked in two. Some have been taken, more of them
  near the town and in patches, and the gravel bed shows. Prised-up slabs lie beside it, and two milestones lean on the shoulder.
- From the forest's edge, earth and leaf litter lie over the paving from both sides (`outland.Outland.overgrowth`): 5 m bare at the
  edge, 2.8 m at 30 m in, 1.5 m at 90 m. Grass grows in the joints and ditches, and roots run across the shoulders.
- Fields keep 13 m from its middle and trees 7.5 m.

### The land outside

`gatelane.outland` draws the ground on one grid whose lines run to the horizon, about 940 m out: every 4 m over the fields, then
8 to 64 m, so that its tiles meet corner for corner. Under the forest it is forest floor (leaf litter, mud and leaves), and within
22 m of the road there is undergrowth, bushes, stones and fallen boughs, with the trees within 17 m of the road drawn as tree meshes.
The `horizon` tile is left out of the set's root box, by which a viewer sets its speeds and opening view.

### Fields

`gatelane.fields` lays fields of 32 by 26 m on a crooked grid from 7 m outside the palisade to the forest, with a
fence, hedge or open edge between neighbours. Within 60 m of the wall a crop stands as tufts of blades in rows (`NEAR`), ploughed land is
ridged, and scarecrows, tools, sheds and carts stand about. The fields are four tiles (`QUARTERS`) that cast no shadows.

Some cells of the grid are never cleared (`plan_copses`, 14 at seed 7): each holds a copse of oaks, maples, firs and bushes with rank
grass under them, tall in the middle. A copse within 60 m of the wall is drawn as tree meshes, one further out as cards.

### The forest

`gatelane.wood` puts the forest's edge 140 to 250 m from the middle of the town, moving in and out with the bearing (`wood_edge`), and
grows 135 m of trees behind it (`plan_wood`, about 4,300 at seed 7): stands of firs and stands of oaks and maples, young trees and
bushes along the edge, an occasional tree of 19 to 24 m, and stragglers on the rough ground in front. Trees are crossed cards, but for
those beside the road. A
field whose middle lies 8 m or more short of the edge keeps its ground, so the fields bite into the forest.

### Signs of the attack

`gatelane.omens` (`plan_omens`, `draw_defences`, `draw_ruin`) places new pale stakes lashed over three damaged stretches of the
palisade, sets of three claw gashes on the gate's leaves and on the old stakes beside each patch, watch fires outside the gate and two
of the patches, and an abandoned shed east of the road by the forest: boards gone, half the roof fallen, its door and fence on the
ground and rank grass round it.

### Buildings

Each house is `compose.build_building` on a `HouseSpec` made from the plan's storeys, jetties, roof and colours, so a change to the
generator changes every house and moves none. `gatelane.scene` adds what is fixed to the ground floor (bars across doors, a painted ward,
closed shutters, a lamp) and what stands about (barrels, water butts, crates, woodpiles, benches, sacks, ladders, brooms, herbs, washing,
a shrine with candles, a cart, strings of flags, the gate bell). The tavern is `build_tavern` with its front door open: the rooms and their furnishings are in its tile, and the `OGLC_zone` regions of
the tavern show each to a camera that can see it.

### Light

The tavern's lamps give 0.45 of their daytime candela in this set (`bake.TAVERN_LIGHT`). Lit windows are leaded panes with a glow picture and an emissive strength of 3; lanterns and flames are emissive too. `gatelane.lights`
puts a point light where each lit material was drawn. The stronghold's watch keeps fires on its curtain wall, under the tower and on the
tower's finial. Chimneys carry the engine's `smoke` hook.

Every brazier, torch and watch fire, the tavern's among them, is a low core of static cards with a plume of particles over it
(`heroes.flames`): upright sprites from a sheet of four tongues, rising, reddening and fading, sparks over the larger fires. The
engine steps them as they are drawn, a fire out of view not at all and a far one every third frame. A fire's light stands at its
spot, its intensity by the fire's height (`bake.FIRE_SCALE`).

### Cost

Seed 7:

| tile | draw calls | triangles | lights |
|---|---|---|---|
| lane (street houses, clutter, paving) | 77 | 530,632 | 481 |
| behind (the rows behind) | 38 | 379,161 | 0 |
| wall | 8 | 75,660 | 36 |
| watch | 3 | 558 | 20 |
| land (hill, painted ground) | 68 | 95,770 | 0 |
| forest (forest floor, trees as cards) | 11 | 88,218 | 0 |
| horizon | 1 | 19,712 | 0 |
| road (in the fields) | 12 | 38,477 | 0 |
| deep-road (in the forest, with its floor and near trees) | 27 | 248,067 | 0 |
| ring-east, ring-north, ring-west (each) | 61 | 382,000 to 409,000 | 141 to 161 |
| tavern (whole, all levels) | 3,114 | 1,352,414 | 36 |

Every tile is one level of detail. The quarters of the ring are separate tiles, so those outside the view are not drawn. The ring's
windows are gathered into lamps 5.5 m apart (`RING_GLOWS`) where the gate lane's are 2.6 m apart.

Frame times at 3840x2160, offscreen Vulkan on a Radeon 8060S, `slice-view`'s settings (half-size render scale, ray occlusion,
screen-space reflections): `lane` 17 ms, `yard` 17 ms, `hearth` 18 ms, `ring` 16 ms, `outside` 13 ms. The frame is bound by the CPU, at
540 to 840 shapes. What bounds it, and what is left off:

- traced shadows are off: the sampled shadows of this many lamps draw as dotted patches;
- traced reflections at full size take 60 ms of GPU time, and are left off;
- a zone that scopes lights or an environment turns off the renderer's store of standing shapes for the whole scene (10 ms a frame), so
  the tavern keeps only the zones that show and hide;
- particle emitters are stepped and drawn one by one.

The Vulkan C dispatch (`OpenGL_accelerate.vkdispatch`, built for the PyOpenGL in use) is worth about 2 ms.

## The road and the fields

The road runs east and west across the land at about 13 m beyond the gate (z = ROAD_Z), winding 11 m over the hills, 6.4 m wide and gravelled, and a
short stub joins it to the gate. Two cart tracks leave it for the north, one at x = -240 and one at x = 255, so the road has crossings.

`farmland.allocate_parcels` makes 35 field parcels, 24.7 ha, in the ring from 150 m of the middle out to 528 m, which is 400 m beyond the
palisade where it is farthest from the middle, over ground below a slope of 0.28 and at least 70 m from the hill, away from the road,
the tracks and the tree clumps. The crops are pasture 13, meadow 5, beans 4, flax 3, ploughed 2, fallow 2, wheat 2, barley 2, oats 1 and
stubble 1, each a picture with strips of a colour variant (`VARIANTS`: three tints, and drill passes of three bands across the picture), a
headland and gates (`farmland`). Two field paths run from the road outward along parcel boundaries.

Each parcel is a convex polygon of 3 to 7 sides with an area from `MIN_AREA` to 60 000 m2. Every edge has a style of its own:
`farmland_alloc.EDGE_STYLES` weights hedge, wall, fence and open by the parcel's style (a stony, high or steep parcel is walled, grass is
fenced, long thin parcels and one in five of those far out are open). Over the 35 parcels the built edges are wall 65 (3.9 km), hedge 48 (3.4 km), open 56 (3.8 km) and
fence 7 (0.4 km). A hedge or wall run drops a piece now and then (`GAP_CHANCE`: 5 % and 3 %), and its gate stands on the edge nearest the village or a road. The hedge is a picture of leaves with gaps and blossom (`crop_hedge`), not a flat green.

Where a parcel's mean slope is at least `CONTOUR_SLOPE` (0.05, about 3 degrees) its rows run along the contours, at right angles to the fall
line (`farmland_alloc.fall_line`); 11 of the 35 parcels are such, with slopes to 0.084. On flatter ground the rows run along the longest side.

### The field's surface

A field's ground is its own mesh, drawn over the cells it fills, and its edge is the parcel's outline, not a staircase of ground cells. The
outline is displaced by `FieldMap.warp`, a smooth noise of up to `WOBBLE` (2 m) over 36 m, applied to the surface, the hedges, the walls,
the fences, the gates and the boundary trees alike, so that they bend together and meet. `farmland_surface.parcel_pieces` cuts a parcel into
a headland ring and strips of one crop variant each, all convex. `cover_cells` finds, for a piece and the ground lattice, the cells inside
it (drawn as a grid of the ground's own cells) and the polygons the piece's border cuts out of the cells it crosses (drawn as triangles
by `MeshBuilder.triangles`). `FieldMap.whole_cells` names the cells wholly inside one parcel and more than `WOBBLE` from its outline; the
village's ground leaves exactly those out, and a cell the outline cuts stays under the field's edge. The surface lies `FIELD_LIFT` above
the terrain (0.03, 0.08 and 0.2 m by band) with the ground under it 0.03 m below, so the two never share a depth.

### Relief

The ground's own geometry carries the whole relief in every band: its vertices lie on the terrain, and between them the drawn surface is
within 0.03, 0.05 and 0.12 m of it (bands 0, 1, 2, ground cells 2, 4 and 8 m; vertex spacing about 1.6, 2.9 and 4.9 m beside a field). The
drawn range of height over an 80 m tile matches the terrain's within 0.06, 0.12 and 0.3 m in bands 0, 1 and 2. The 20 m cells of the apron keep
the relief to within 0.34 m. The hills are 4 m over an 80 m tile and a 3 degree slope changes the sun's light by 6 %, so light alone does
not show them. `reliefshade.relief_tint` makes a vertex colour from the terrain: the height against its surroundings at 36 m and 12 m
(hollows darker, crests lighter) and the slope (steeper darker), with a slight warm shift on crests; the ground, the fields' surfaces and
the apron wear it (`TownGeometry.apron_tint`, applied once per material through `MeshBuilder.defer_colors`). The normals come from the
terrain's gradient (`terrain_normals`), so the shading follows the hills between vertices.

## Tree clumps

`herotown.clumps.clump_centres` throws darts over the allowed ground (outside the village, 90 m from the hill, 18 m from the road,
slope below 0.3) with a minimum distance of `0.85 * 96 = 82 m`, then adds a clump wherever ground remains more than 130 m from every clump.
`make_clumps` puts 5 to 10 trees in each, no two closer than 2.6 m, mostly two species, with the tallest at the middle. 95 clumps hold
721 trees (338 maple, 289 fir, 94 oak). The species are maple (four trees: two sugar maples and two red maples), fir (two spruces) and
oak (two), each grown by `openglcontext-trees` and shipped as data (`herotown/data/trees/`, regenerated by `tools/hero_trees.py`, whose `TREES`
list records the species and seed of each).

Coverage is measured as the share of 36 ten-degree sectors round a viewpoint that hold a clump between 20 and 400 m away (a clump
covers the sectors its radius subtends). From (0, 60) in the village it is 0.94, from the hilltop 1.00, from the gate 0.97, from the east
field (250, 120) 0.89, from the west field (-250, 200) 0.89 and from the north (0, -300) 0.89.

A tree has three levels of detail. Within 70 m it is a mesh of 5 770 to 6 940 triangles (bark in 5-sided tubes, leaf cards each a twig of
leaves). From 70 to 200 m it is a mesh of 1 150 to 1 500 triangles (4-sided tubes, wood kept to the thickest branches and the highest tip
and the widest in each of two compass sectors, the leaf cards merged into larger ones). Beyond that it is three crossed cards of two sides, twelve
triangles, each the picture of the whole tree (cropped to its outline, as wide as the picture is for the tree's height). The models are
one unit tall and are scaled to each tree's height. `herotown.treeaudit` measures each model and level: the wood is one piece (vertices
within 0.015 of the height of each other, the shipped models need 0.005 to 0.0125), every leaf card is within 0.40 (near) or 0.55
(walking) of the height of the wood, the foot is on the ground and no wood within 0.03 of the ground reaches more than 0.09 of the
height from the trunk. `tools/hero_trees.py` refuses a seed that fails them, and `tests/test_herotown_trees.py` checks every shipped
model; the forest demo's maples (3 to 10 pieces) and fir (root arms to 0.24) fail it. A tree is set 0.06 m below the lowest ground
under its foot and four points round it at the foot's radius.
The trees of the village's yards and squares (`HeroTrees.catalogue`) and of the hedgerows (`HeroTrees.boundary`, set as `FieldMap.tree_planter`)
are the broadleaf models of the same set, 6 to 11 m tall, under their own materials.

Grass is two crossed cards of a picture from the forest demo's grass (`herotown.meadow`, `HeroTrees.tufts`), chosen on a jittered grid
numbered over the land, so any tile that asks for a region gets the tufts the whole land has there. Density is tufts per square metre:
0.35 across the open meadow and 0.9 under a clump's trees falling to the meadow's over 12 m (near tiles), 0.10 and 0.32 at walking
distance with tufts 2.4 to 4 times the picture's height, none beyond. Tufts keep 4 m from a field's edge, 6 m from the road, 4 m from a
track, 3 m from a field path, 14 m from the palisade ring and 22 m from the hill. Eight triangles a tuft (the cards are wound both ways).

## Small features

Thirty-six wayside pieces (`openglcontext_towns.wayside`, a registry of `Wayside(name, build, radius, reason, siting, triangles)`), 63
placements by siting:

| siting | pieces |
| --- | --- |
| hilltop story | wyvern_bones (3,020 triangles, a generated model), grave_markers |
| crossroads | signpost, wayside_cross, gibbet_empty |
| roadside | imperial_milestone (2), shrine_niche, paved_road_fragment |
| gate | gatepost_eagle (a generated eagle model), rut_puddles |
| field | scarecrow (2), hay_wagon, hay_rick (2), well_head_field, plough, harrow, shepherds_hut, boundary_hedgerow_gap, leaning_barn_ruin, standing_stone |
| yard | beehive_row (4), washing_line (4), wood_stack (4), dung_heap (3), lean_to (3), woodshed (3), privy (3), hen_house (4), garden_bed (4) |
| village | dovecote, trough_and_pump, swing |
| edge of wood | charcoal_clamp, fox_den, hunters_hide |
| cliff foot | stone_cairn (2) |

`herotown.layout._feature_sites` chooses the places from the plan and the siting of each piece; the yard pieces come from `place_yards`, and the
village pieces stand on ground `village.open_ground` finds free of buildings, lanes and yards. The yard pieces of the second kind
(`lean_to`, `woodshed`, `privy`, `hen_house`, `garden_bed`) are in `wayside_yard`.

## Livestock

The pens and farmyards hold living animals. Four generated models (`heroes/organics`, described in `tools/organics/README.md`) stand on
their feet facing +z: `sheep` (1,200 triangles at the finest level), `pig` (1,200), `hen` (450) and `cow` (2,000), each with a
quarter-size level and a level of at most 41 triangles. `herotown.animals` is the placement and holds no GL: `stock(pen, seed, ground)`
returns the animals of a pen and `yard_stock(features, seed, ground)` the loose ones; `HeroGeometry` turns each `Placed` into a
`place_organic` call, which draws the level that the tile's detail names.

`village.pens_of` gives the kinds by size: the largest pen is cattle, then sheep, pigs and hens, and round again. The number of animals
follows the pen's area (per head: sheep 22 m2, pigs 35, cattle 60, hens 9), within 3 to 6 sheep, 2 to 4 pigs, 1 to 2 cows and 4 to 8 hens.
Each stands at a random place inside the fence, at least 0.35 m plus its own radius from the fence, clear of the trough, the hay, the cart
and a disc of 1.3 m radius just inside the gate, and clear of the others, with a random heading and a height within 8 % of the breed's (sheep 0.7 m, pig 0.8,
cow 1.4, hen 0.35). A pigs' pen has a wallow of mud and water, 1.1 m in radius, with one pig lying in it. Their feet stand 0.04 m below the
terrain, on the painted ground. Hens are left out at the farthest detail.

Loose animals gather at the farmyards' dung heaps (2 to 4 hens, and a pig half the time) and wood stacks (1 to 3 hens), 0.4 to 2.2 m
outside the piece's radius (1.5 m for a heap, 1.7 m for a stack). They come from the placements `layout.features` already holds, so the layout does not change.

Tests: `tests/test_herotown_animals.py`.

## Performance

Tiles are 80 m cells in three bands (`TownTiles`: full within 70 m, walking within 200 m, far beyond), written as 3D Tiles with the
tavern's tile drawn with them. Buildings, stakes, trees, fields and ground are built per tile at the band's detail; the ground is 2, 4 and 8 m
cells by band and a field's ground is one surface per crop and parcel. The counts are in the table below and come from
`oglc-herotown stats`.

### Counts

From `oglc-herotown stats` over the built tile set (seed 7, extent 590 m, 337 tiles in 256 cells, 1,539 MB of tiles):

| tiles | count | draw calls (min to max, median) | triangles (min to max, median) |
|---|---|---|---|
| full, 80 m cells | 256 | 6 to 49, 12 | 8,996 to 293,522, 34,504 |
| walking groups | 64 | 6 to 59, 20 | 26,312 to 164,808, 53,252 |
| far groups | 16 | 4 to 20, 13 | 3,236 to 24,884, 5,252 |
| apron | 1 | 1 | 27,360 |
| tavern | 1 | 1,202 | 1,352,414 over three levels, 823 instances |

The tavern tile carries `MSFT_lod` chains: 984,978 triangles at the first level, 198,311 at the second and 12,379 at the third, in 382 chains. A
viewer draws one level of each chain, so the tavern costs about 1.1 million triangles from the forecourt and about 0.4 million from the village.

From the hilltop, at (0, -20), counting every level of the tavern: full tiles 71 draw calls and 321,488 triangles, walking groups 80 and 220,048, far
groups 238 and 120,428, apron and tavern 1,203 and 1,379,774; 1,592 draw calls and 2,041,738 triangles. Without the tavern the view is 389 draw calls
and 661,964 triangles. These counts are upper bounds; no frame time was measured on a GPU.

## Tests

- `tests/test_herotown_gatelane.py`: lane and yard widths, frontage without gaps, storeys, jetties and the slot of sky, no house in
  another or outside the wall, houses along the causeway, the wall into the hill, clutter clear of the walk, the tower seen from the lane
  and the yard, paving, the walking route.
- `tests/test_herotown_gatelane_bake.py`: the tile set, its environment and cameras, the walk with the character controller, the view
  command's settings.
- `tests/test_herotown_road.py`: the ways and the imperial road clear and walked, the paving's gaps, the forest closing over it,
  ground under every tree and to the horizon.
- `tests/test_herotown_gatelane_lights.py`, `tests/test_herotown_gatelane_scene.py`: the point lights and the lit windows.
- `tests/test_herotown_site.py`: platform level, one walkable way up at 1 and 0.5 m, causeway grade, three cliffs, relief 5 to 10 m, no water,
  the envelope ring (its size, the hill and every lane inside it, the gate on it, determinism, `fitted`), the well.
- `tests/test_enclosure.py`: `grown_outline` and `offset_outline`: every place inside by its margin, counter-clockwise and simple, the straight
  gate edge, not an oval, determinism, roughness and hull weight, sliding off steep ground.
- `tests/test_herotown_village.py`: 25 to 40 buildings, exactly two trades, pens and barns, no overlap, everything inside the palisade and
  off the hill and the causeway, median gap 1.5 to 4 m and few over 8 m, facing within 15 degrees of the lane normal and varied, lanes that
  are not rings with at least three junctions, wealth falling with distance, the wealth function monotone, yards and features on free ground,
  the irregular plaza, the walkers' cameras in the open, determinism.
- `tests/test_farmland_surface.py`: pieces convex, inside the parcel and covering it, the headland ring and strip counts, cells inside a
  piece and the cut polygons, fan triangles facing up.
- `tests/test_herotown_ground.py`: ground vertices on the terrain and the surface within its error between them in each band, the relief
  of a tile within 20 % in each band, no hole in a tile, a field's surface ending on its warped outline in each band.
- `tests/test_farmland.py`: the field's footprint, edge and uvs, the warp and the hedges and walls following it, `whole_cells`, per-edge
  styles and gaps, rows along the contours on a slope, the hedge picture, drill passes, the picture cache's stamp.
- `tests/test_herotown_clumps.py`: 5 to 10 trees, mixed species and sizes, spacing, gap, direction coverage.
- `tests/test_herotown_layout.py`: the palisade closed but for one gate, irregular and with towers at its corners, one well, generated buildings and two trades, nicer homes nearer the hill,
  the road past the gate, fields to 400 m and off steep ground, parcels simple and of a sensible area, rows along contours on sloping parcels,
  a mix of edge styles with open fields, clump and feature rules, no water, and the contract that a changed styling seed or
  style changes the buildings' looks and no building's origin, yaw, kind, trade or plot.
- `tests/test_herotown_walk.py`: the engine's character walks the causeway and stops at each cliff.
- `tests/test_herotown_trees.py`: every shipped tree model and level is one piece of wood with its leaves near it and no root off the ground, the
  forest-demo models fail that audit, triangle budgets, leaf and grass pictures as bright as the fir's, hedgerow trees grown.
- `tests/test_herotown_meadow.py`: tufts agree across tile seams, are deterministic, keep off fields, roads, the village and the hill, and stay
  under the band 0 triangle budget.
- `tests/test_herotown_animals.py`: each stored animal has three levels and the size of its kind, animals stand inside their pen, off the trough,
  hay and gate, on the ground, deterministic.
- `tests/test_herotown_hill.py`: the platform's edge irregular and different on each side with the tavern's margin kept, each cliff's own height, lean and run
  out along its length, each face a stack of near vertical risers and shallow treads, the flank no steeper than 35 degrees and ending inside the village's
  clearance, the causeway's own line and width, `height` against `terrain_height` and the road, the strips on or under the height function and facing
  out, boulders and scree at the foot and clear of the causeway, and no gap in the ground, flank, strips or road at any level of detail.
