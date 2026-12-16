# Organic models

Creatures, specimens, bones, plants and food in the magic shop, the carcasses, hams, fowl, hares and fish of the butcher's and
fishmonger's, and the sheep, pigs, hens and cows of the hero town's pens, and the cabbages, pumpkins, onions and scarecrow of the tavern's kitchen
garden, are meshes generated from pictures, not geometry written in code. Each is stored in `src/openglcontext_towns/heroes/organics/`
as `<name>.glb`, and placed with `openglcontext_towns.heroes.organics.place_organic`. A model file is a standard glTF binary: one root node
whose mesh is the finest level, the two coarser levels as its `MSFT_lod` alternatives, and the skin of the finest level embedded as a JPEG
base-colour texture. The coarser levels carry their colour in `COLOR_0` and share one plain material. `oglc-view` opens a model
file as it is. `openglcontext_towns.glbmodel` reads (`read_model`, which needs numpy only) and writes (`write_model`) the format.

## Making a model

    python tools/organics/make.py ham imp --work /tmp/organics --service http://172.17.0.1:8000

`subjects.py` describes each model: the prompt and seed of its picture, the triangles of its finest level, the size of its skin, the
seed of its mesh, and what turns the generated mesh to stand on y = 0, centred on x and z, facing +z, its largest dimension 1:
`lay`, `hung`, `pitch`, `roll` and `turn`. The mesher chooses the pose of a thing from what it takes the thing to be and not from
the way up of the picture, so each entry's turns are set by looking at the mesh. `wrap` gives the side the picture does not show the
colours of the near side's rim, and `plate` drops a floor or shadow the mesher built under the subject.

1. The picture is drawn by FLUX.2 [klein] 4B (Apache-2.0) and kept in `pictures/<name>.jpg`. It is drawn again with
   `--new-pictures` or `--seed`; `--pictures-only` stops after this step.
2. TRELLIS (MIT) builds a textured mesh from the picture. The GLB is kept in `--work` and reused while it is there; `--mesh-seed`
   builds it again from another seed.
3. The mesh is welded, reduced with `opengl_decimate`, unwrapped with `xatlas` and its skin baked from the generated surface.
   The two coarser levels carry their colour in the vertices and share one material. `glbmodel.write_model` writes the three levels and
   the skin as one `.glb`.

The levels hold about `triangles`, a quarter of that, and at most 60. The service is a local server with
`POST /v1/images/generations` and `POST /v1/3d/generations`; it takes one request at a time. The script needs `opengl_decimate`,
`xatlas`, `pygltflib`, `scipy`, `Pillow` and OpenGLContext.

`--seed` and `--mesh-seed` try another seed without editing `subjects.py`; the seeds that made the stored model are the ones
`subjects.py` holds.

Look at every model from several sides before keeping it: a furnishing that calls `place_organic` drawn with
`python -m openglcontext_towns.heroes.trades.review` for the trades' models. A poor one wants another seed, `mesh_seed` or prompt.

## The magic shop's models

Stored: `imp`, `rat`, `rat_up`, `raven`. The `rat` mesh has a stub for a tail; a picture with the tail lying against the body is
the thing to try for it.

Every other entry of `subjects.py` has its picture in `pictures/` and no mesh yet. The furnishings that would hold them are drawn
in code until then, and `wiring.patch` holds the changes that put the models into them:

1. Make the meshes: `python tools/organics/make.py` with the names, or with none for all of them.
2. `git apply tools/organics/wiring.patch`, which also removes `furnishings_workshop_creatures.py` and the skins and materials only
   it used. Delete the patch.
3. In `tests/heroes/test_organics.py`, add each furnishing to `WORN_BY`. In `tests/heroes/test_workshop_models.py`, add
   `org_jellyfish` to `GLOWING`. In `tests/heroes/test_shop_cli.py`, the material `bone` becomes `org_bone`, and in
   `tests/heroes/test_artwork.py`, drop `ws_feather` from `FLOOR`.
4. Run `tests/heroes`. A furnishing's declared size, triangle budget and entry in `furnishings_workshop_bounds.py` follow the mesh
   it holds, so expect to set them from what the tests measure.

## The trades' models

All eleven are stored. The pictures that made them are in `pictures/`; the seeds are the ones `subjects.py` holds.

| name | pose | levels (triangles) | skin |
| --- | --- | --- | --- |
| `pig_carcass` | a side of pork hung from a hook ring at the top, cut face toward +z, pale skin on the far side | 5000, 1250, 60 | 1024 |
| `sheep_carcass` | a split lamb carcass standing on its shank, cut faces to front and back | 4500, 1124, 57 | 1024 |
| `beef_side` | a side of beef hung from a hook stub, cut face toward +z | 5000, 1250, 60 | 1024 |
| `ham` | a cured ham leg standing on its broad end, hock up | 1500, 374, 30 | 512 |
| `fowl` | a plucked trussed chicken lying breast up, legs toward +z | 1500, 374, 25 | 512 |
| `hare` | a hare hung head down by its hind legs, furred back toward +z | 1500, 374, 28 | 512 |
| `fish_herring`, `fish_trout`, `fish_pike` | a whole fish lying on its side, flank up, head toward +z | 1200, 300, 22 to 24 | 512 |
| `wyvern_skeleton` | the bones of a wyvern lying on its side, neck and skull toward +z, for the hero town's hilltop (`wayside_memorials`) | 3020 at the finest | 1024 |
| `eagle_finial` | a weathered stone imperial eagle on a square block, wings half open, for the gate posts (`wayside_kit`) | 2588 at the finest | 1024 |

The far side of `pig_carcass` is the colour of its rim, which is a single pale skin tone with a little banding. A model that hangs
is hung from its top: `place_organic(..., anchor='top')`.

## The farm animals

Four living animals are stored for the hero town's pens and farmyards (`openglcontext_towns.herotown.animals` chooses where they stand).
Each stands on its feet facing +z, its head up as the picture shows it.

| name | pose | levels (triangles) | skin | height placed |
| --- | --- | --- | --- | --- |
| `sheep` | a woolly cream sheep with a dark grey face and legs, standing | 1200, 300, 24 | 512 | 0.7 m |
| `pig` | a pink pig with black spots, standing, flopped ears and a curled tail | 1200, 300, 23 | 512 | 0.8 m |
| `hen` | a rust-brown hen with a red comb, standing on both feet | 450, 112, 15 | 512 | 0.35 m |
| `cow` | a brown and white cow with short horns and an udder, standing | 2000, 500, 41 | 1024 | 1.4 m |

The meshes of `pig` and `cow` come out of the mesher lying at an angle to +z, so their entries carry `turn=-43` and `turn=90`. The pig's
ears and tail are single thin shells whose back faces show the colour of their rims.

## The kitchen garden

The tavern's garden (`openglcontext_towns.heroes.garden_plants`) places seven stored models and draws its leaves and small plants from
one picture, the leaf atlas.

| name | what it is | levels (triangles) | skin | size placed |
| --- | --- | --- | --- | --- |
| `cabbage` | a savoy cabbage in its open outer leaves | 600, 150, 20 | 512 | 0.32 to 0.54 m across |
| `cabbage_white` | a white cabbage with flat loose leaves, the bed of late cabbages | 550, 137, 20 | 512 | 0.32 to 0.54 m across |
| `lettuce` | an open rosette; `org_lettuce_bronze` tints it for one plant in four | 500, 125, 20 | 512 | 0.3 to 0.5 m across |
| `pumpkin`, `squash` | an orange field pumpkin and a grey-green squash | 900 and 800, a quarter, 20 | 512 | 0.24 to 0.62 m across |
| `onion_bulb` | an onion, set half into the soil | 220, 100, 20 | 256 | 0.08 to 0.12 m tall |
| `scarecrow` | the whole figure on its post, arms out; ravens perch on the arm and beside it | 3000, 750, 60 | 1024 | 1.85 m tall |

The counts are the targets of `subjects.py`; a reduced level comes out near them.

### The leaf atlas

    python tools/organics/leaves.py --service http://172.17.0.1:8000

draws each picture of `leaves.PROMPTS` with FLUX.2 [klein] (kept as `pictures/leaf_<name>.jpg`), cuts it from its white background,
stretches it to fill a 384 pixel cell and writes the sixteen cells to `src/openglcontext_towns/heroes/data/garden_leaves_diff.png`.
`--new <name>` draws a picture again. `garden_atlas.CELLS` names the cells; a card's own width and height set its proportions.
