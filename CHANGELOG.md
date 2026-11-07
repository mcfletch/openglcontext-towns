# Changelog

## Unreleased

- Plan pipeline: fields, streets, blocks, lanes, plots, buildings.
- Building kit: timber, plaster and stone facades, roofs, windows, doors, balconies, yards, outbuildings.
- Landmarks: parish church, market square and stalls, walls, gatehouses, keep, town hall, bridges, wharves, covered lanes.
- Styles: english, fantasy, german, breton, italian.
- `oglc-town export`, `plan` and `save`; plan overlay mesh; interiors for single buildings.
- The church is centred on its footprint, and yard props stand on the ground under them.
- `oglc-town view` streams the town through `GeneratedTiles`; `export --interiors` builds rooms; `export --overlay` draws the plan.
- Shrubs, flowers and maples come from the engine's baked species; grass ground, an apron to the horizon, terraces with retaining walls and steps.
- Wet cobbles, windows on distant houses, maples at walking detail, `view --camera/--eye/--look/--tour`.
- Houses along long bridges; `--parishes N`; churches sized by their footprint; `export --shot`.
- Lived-in detail: gutters, downpipes, water butts, cornices, quoins, rear wings, back doors; colonnaded courts, outdoor kitchens, trade workshops, garden walls with gates, washing lines, ladders.
- Ground continuous across a river; roads and litter keep off the water; barges and boats on wide rivers; `--river-width`.
- Distant houses painted with timber-framed facade bays, windows, doors and chimneys; courtyard houses with a wing at each end; more hipped roofs.
- Rivers drawn with the engine's `water_ribbon`; features that stand in water are moved to dry ground; bridges carrying houses are wide enough to hold them; grass colour varies more and flowers grow on open grass.
- Gable ends closed on far houses, church porches and town halls.
- Street furniture: lamp posts with light pools at dusk along main streets, planters, barrels and crates beside doors; ruins and rock clusters on unbuilt plots; stone embankments with steps along rivers through the town; plank walkways across lanes.
- Pocket squares may have a fountain; boulders are jittered domes; ruins carry ivy patches; `spikes/scenery.py` renders each piece.
- Trees stand in the verge of streets; unbuilt plots grow brambles; `spikes/cloth_check.py` and `spikes/cloth_town.py` report how many awnings the engine simulates (all 574 in a streamed market district).
- Repeated parts: ordinary houses share designs (`World.designs`); buildings, stalls, barrels, leaf clumps, lamp posts and planters are built once and placed (`ComponentCache`), kept on disk between runs; `building_at` uses a grid. A market tile builds in 1.6 s warm and 5 s cold where it took 15 s.
- Roads: crowned, with stone gutters and kerbs, graded to a level along each way with retaining walls on the upper side (`RoadGrading`); the ground is sunk under the road surface; walls, hedges and fences along open verges; streets are wet at dusk and night and dry by day; buildings over a way, or inside another, are not built; gable bays stand clear of the main eaves; lane bridges and plank walks end on walls.
- `oglc-town bake`: the town as a 3D Tiles dataset with shared textures; `view` walks on the ground, stopped by buildings, with the forest demo's grass over open ground; window boxes, planters and ivy are foliage cards, not spheres; roofs rise at most 4.2 m.
- Building variety: cross wings, arcades, civic halls with a clock cupola, porches, and bakery, butcher, chandler, potter, draper, smithy and tavern fronts and signs; plots are wider and wider still near the market.
- Frame time: materials that differ only in tint are one primitive; foliage cards share an atlas; the bake is a quadtree of coarser detail per group; landmarks were built at full detail in every band and are not; stall goods are full detail only; awnings are still unless `--simulate-cloth`.
- Awnings are written with the tile's other triangles, one primitive per fabric, instead of a node each: a street view into the market draws 148 shapes where it drew 917, 45 fps with shadows and 61 without at 1920x1080 on a Radeon 8060S. `--near` and `--mid` default to 25 m and 60 m.
- `--mood dusk|night`: lit windows, and a light, sky and fog for the streamed viewer; crookedness by style; steeper fantasy roofs.
- `roofs`: roofs grown from an outline; half-hip and gambrel houses.
- Awnings are cloth sheets pinned where tied, written with the `cloth` hook and made `Cloth` nodes in streamed tiles; the engine simulates them.
- Ground painted as one image per block (earth worn along ways and under buildings, gravel, grass, dry grass, leaf litter) instead of a material per cell; the country round it is one painted image.
- Cross-gable bays and corner turrets; light pools under lit windows; more moss and ivy.
- Houses past the near level are painted massing; the distant levels draw everything but painted walls and roofs as one vertex-coloured shape (`flatten_far`), the farthest level as one shape; each full and walking tile writes one shadow-only node (`shadow_proxy`) and its other shapes cast nothing, except cut-out foliage.
- Arcades are closed at the ends by piers running back to the wall, with a door or window in the middle of each bay; roofs are capped at 3.9 m above the walls by roof kind, gambrel included; squares are never over water.
- Boats are closed hulls planked inside and out; treadwheel cranes have a planked tread and a load on the hook; well posts stand on the ground; bridge parapets and the houses on a bridge leave the stretches where a road crosses its sides.
- Bunting is tied to the walls of the buildings either side of the way, and a ladder leans only where the building has a wall.
- `roadnet.build_surface`: road surfaces from offset centrelines, trimmed at junctions to one border, not yet used by `ways`.
