# Hero town: open work

The work is on branch `hero-night` (worktree `/workspaces/OpenGL-dev/.worktrees/hero-night`), with the engine on
`hero-vk` (`openglcontext/.claude/worktrees/hero-vk`: `vk-spike` plus `hero-lights`) and the PyOpenGL worktree
`pyopengl/.claude/worktrees/hero-vk`. Neither branch is merged.

## Review of the night slice

In the user's words:

> So the feel is generally good inside the town. The fields are too monotonous, they just look like a bunch of puddles
> on a flat floor. The forest is too uniformly set up in the distance, looks more like a set than a real forest. There
> should be small copses of trees that didn't get cleared in the middle of the fields. The fields should look like
> fields, with fences and scarecrows and some cheap tools here and there, maybe a shed or two. The town should
> *surround* the hill on which the tower is built, again, we want the feel of crowding up *to the tower* for security
> because the "lord" (adventurer) is going to protect them. The hook for the story is that the adventurer is now too old
> to protect them and the monsters in the wood know it now and are going to invade.
>
> The hill for the tower is *far* too short. The idea was a hill that is an actual advantage to the fortification, think
> 5m high with steep sides on a rock base, something that would make an empire decide to put a garison/fortification
> there for their army to use.
>
> Tavern has a weird split in the roof, half looks like cedar shades, half of it has a weird almost brushed steel look:
> /home/mcfletch/Pictures/oglc-view-0099.png
>
> The mechanisms for loading the furnishings in the tavern don't work in the viewer. I thought we were using a zone to
> enable visibility for them?
>
> Frame rate is horrible, 15fps in the city, 20fps in the fields. The rising street leaves houses adjacent to it with
> their front door 30cm from the edge of a road that is 1m above the level of the door, meaning folks would have to
> clamber through the top half of their front doors.

## Work list, in order

Commit after each item and mark it here.

1. [x] Doors and the rising road: every front door opens onto ground at its sill. The street up the hill is laid level at the
   road, houses take their floor from the ground at their door and have a doorstep (`slice-view ... --camera yard`, then
   walk north up the way; `tests/test_herotown_gatelane_doors.py`).
2. [x] Tavern roof: one material over the whole roof. The streaks were sheared UVs (arc length measured from angle 0 on a
   cone); `masonry.revolve` lays each 15 degree bay about its own middle (`tests/test_masonry_revolve.py`; look at the tower's
   roof from all sides once the tavern tile is rebuilt, item 3).
3. [x] Tavern interior: its furnishings show in the viewer through the zones. The tile is the whole tavern with its door open
   (`slice-view ... --camera hearth`, or walk in). `--camera` was being passed on to the viewer and ignored, which is fixed, so
   every named camera now opens where it says.
4. [x] Frame rate: measure where the time goes, then fix it; 60 fps is the target. At 4K offscreen, lane and yard went from
   about 100 ms (GPU) to 19 ms, outside to 18 ms: 52 to 56 fps, now bound by the CPU (numbers and causes in HERO-TOWN.md,
   Cost). `slice-view` as before. Left to reach 60: the engine's static store does not work with light or environment zones, and
   each particle emitter is stepped and drawn on its own.
5. [x] Hill: much taller, steep rock sides. 15 m above the village, the one number `site.TOP_RISE`; bare rock for 11.5 to 13 m of
   it on the three cliffs, the way up now one in five (`slice-view ... --camera outside`, or fly round the tower).
6. [x] The town surrounds the hill, crowding up to the stronghold. A lane round the rock with houses on both sides of it and out
   to a closed palisade (`slice-view ... --camera round` from above, `--camera ring` in the lane). Frame times now 15 to 22 ms at 4K.
7. [x] Fields: fences, scarecrows, cheap tools, a shed or two, crops that read as fields, no flat floor with puddles. Small fenced
   fields with crops and furrows that stand up, four tiles (`slice-view ... --camera fields`, `--camera round`).
8. [x] Copses left uncleared among the fields: fifteen stands of oak, maple, fir and bushes with rank grass, tree meshes near
   the wall and cards further out; tree leaves no longer shine at night (`slice-view ... --camera round` from above, or
   `--camera fields --eye=58,9,132 --look-at=82,4,76`).
9. [x] Forest: an edge that comes in and draws back, 135 m of depth, stands of firs and of broadleaves, young trees and
   stragglers in front, heights 2 to 24 m (`slice-view ... --camera fields --eye=90,14,60 --look-at=200,6,80`).
10. [x] Story: in HERO-TOWN.md and HERO-BUILDINGS.md; in the scene new stakes over damaged palisade, claw gashes on the gate and
    stakes, watch fires outside the wall and an abandoned shed by the forest (`slice-view ... --camera gate
    --eye=3.5,3.2,167 --look-at=-0.5,2,156` for the gate, `--eye=-29.5,5.4,-89.3 --look-at=-25,3.6,-82` for a patch,
    `--eye=1,4.2,232 --look-at=12,1.8,225` for the shed).

## Question for the user

The hill's height: the review says 5 m, and the cliffs were 3.7 to 5.4 m while reading as far too short. The hill is 15 m
(`site.TOP_RISE`).

## Defects from the second review

Fixed before the remaining items. The user's words:

> Trees are all upside down in the forest /home/mcfletch/Pictures/oglc-view-0100.png
> Inside the tavern only the furniture visible from outside the door is visible when you walk inside.  /home/mcfletch/Pictures/oglc-view-0103.png
> The lights outside the tavern blow out to near-white on everything.
> There's a weird glow around the whole wall of the tavern: /home/mcfletch/Pictures/oglc-view-0101.png it pops a lot when you move around
> There's an extremely noisy shimmer to everything /home/mcfletch/Pictures/oglc-view-0102.png which shows up as dotted surfaces that look like shadow shimmers?
> Standing outside the wing looking in you see the courtyard in front of the building through the windows because the walls are all outward facing and the window is transparent: /home/mcfletch/Pictures/oglc-view-0104.png

D1. [x] Forest trees upside down: the card pictures' v was inverted (far trees, grass, hill shrubs). `slice-view ... --camera fields`.
D2. [x] Walking into the tavern shows only the furniture seen from the door. The engine's static store drew a mesh that several
    nodes share at one of them only; fixed on hero-vk. Walk in at the front door; the tables, benches and tapestries are there.
D3. [x] Lights outside the tavern blow out to near-white: the tavern's lamps at 0.45 of their candela, the watch fires 10 from 130.
D4. [x] Glow round the tavern's wall that pops with movement: the bloom of those fires and lamps on the wall beside them; steady
    over a moving sequence now.
D5. [x] Noisy shimmer, dotted surfaces: the sampled traced shadows of many lamps; `slice-view` no longer traces shadows.
D6. [x] The wing's walls have no inner faces behind its windows: a dark unlit face stands behind every casement. Look into the
    wing's windows from the court east of it.

## Defects from the third review

> I can't walk up the back stairs in the tavern. Looks like the roof right over the first step hits the top of the capsule.
> The near clipping plane is inside the diameter of the capsule, so when I run into a wall I'm seeing through to the other side of it.
> Can't walk under the palisade's walkway because of the cross-bracing. Number of places where we can't walk outside it either making it difficult to navigate.
> Navigation inside buildings should use slower pace than when outside. It's extremely hard to precisely navigate inside the tavern with outside speeds.
> Torch is just floating in the air: /home/mcfletch/Pictures/oglc-view-0106.png
> Penants don't look appropriate in a "dark dangerous" setting.
> The fire's light is not shadowed on the stones in front of the bar: /home/mcfletch/Pictures/oglc-view-0105.png

E1. [x] Hearth fire light unshadowed: point lights carry no `castShadows` in glTF, so none cast. The writer's `PunctualLight.cast_shadows`
    writes it; the two hearth fires cast (cube maps, 1.7 m up, clear of the bar top and the stone). Frame times unchanged.
E2. [~] Back stairs of the tavern: the stair in the wall (back, -165 to -125 degrees) has a 52 degree pitch line, and a vertical capsule
    needs 2r/cos(slope) + H - 2r over it, more than its roof gave: `MURAL_HEADROOM` 2.15 to 2.5. The controller now climbs it, and the
    stair along the wall, in `tests/heroes/test_tavern_stairs_walk.py`.
    The hidden winding stairs (a secret way behind the family room's bookcase and the postern, still not climbed by the controller):
    the capsule stops on the first treads. Measured: the treads stand 2.07 m apart a turn above each other and the lowest clear height
    over a tread is 1.81 m against a 1.8 m capsule, so the turn height (7.25 m over three turns) is the limit. A trial with a shaft of
    1.15 m radius and two turns of 38 steps (clear height 3 m) takes the capsule from the third tread to 6.26 m of the 7.25 m; a 1.5 m
    capsule reaches the top. What stops the full capsule there is a set of bars 0.2 m deep at 8.11 to 8.31 m across the shaft above the
    last half turn, in the `interior-staff-shell` model near -100 to -120 degrees; their maker is not found. The trial is not
    committed (it moves the shaft in the wall and changes `STEP_COUNT`, `test_secret.py` and the outlook cuts). The tower stairs, the
    stable's and the houses' are not walked yet.
E3. [x] Walk mode's near plane inside the capsule: `walk_near_plane` puts the plane's corners at half the radius from the eye (about
    0.085 m for the default capsule at 60 degrees, sized for 21:9); free-fly restores its own. No z-fighting difference in the far view
    (0.02 percent of pixels differ between near 0.3 and 0.085 from the outside camera; the engine has no reverse-Z).
E4. [x] Palisade wall-walk bracing under the walk blocks the capsule: the diagonal under the bearer ran from 1.3 to 2.1 m across the
    strip under the walk; it is now a knee above `WALK_CLEARANCE` (2.0 m). `tests/test_palisade_walk_clearance.py` holds everything in the strip
    between the rails and the posts above it. The watchtowers' leg braces and the gate towers are not walked under and are unchanged.
E5. [~] Outdoor walkability audit by walking: the controller walks the whole ring lane and from the street to the front of each of the 28
    doors of the gate lane (`gatelane.walk.walk_ways`, held by `test_the_ring_lane_and_every_door_in_the_street_can_be_walked_to`):
    all arrive, the door of west-14 within 0.55 m. Open: the field paths, the copses' and the forest's edges, the yard's corners and the
    cliff lip are not walked, and the tiles of the town beyond the slice are not loaded.
E6. [x] Indoor pace: `ZoneWalkPace` (`OGLC_zone` `walkPace`) scales the walking avatar's walk and run speeds, eased over 0.35 s; free-fly
    is not scaled. `INDOOR_PACE` 0.55 (`openglcontext_towns/pace.py`) is on the tavern (its own `inside-pace` zone, kept in the slice), the
    townhouse rooms and the shop's rooms. The church and nunnery zones are not yet given one.
E7. [x] A floating torch (oglc-view-0106.png): the lane's torches were hung at fixed x, 0.6 to 2 m off the house fronts, and one on a jettied
    floor's line. `gatelane.layout.lane_torches` fixes each on the ground-floor front of the nearest house (`wall_mount`); the gate's two on
    the face of its towers. `tests/test_herotown_gatelane_torches.py` holds each to a front within 5 cm. Braziers stand on the ground.
E8. [x] No pennants or bunting in the hero town: `warding_line` (landmarks) hangs a rope with iron bells, herb bundles, garlic, bone wards and
    rags; `TownGeometry.string_across` is the hook, `HeroGeometry` and the slice's yard use it. `bunting` stays in the kit for other towns.
    Shuttered lanterns across the lane are not made.

