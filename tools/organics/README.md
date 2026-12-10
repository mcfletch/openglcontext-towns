# The magic shop's organic models

Creatures, specimens, bones, plants and food in the magic shop are meshes generated from pictures, not geometry written in code.
Each is stored in `src/opengl_towns/heroes/organics/` as `<name>.npz` (three levels of detail) and `<name>.jpg` (the skin of the
finest), and placed with `opengl_towns.heroes.organics.place_organic`.

## Making a model

    python tools/organics/make.py imp rat --work /tmp/organics --service http://127.0.0.1:8000

`subjects.py` describes each model: the prompt and seed of its picture, the triangles of its finest level, the size of its skin, and
`turn` or `lay` for a mesh that comes out facing the wrong way or standing when it should lie flat. A stored model faces +z.

1. The picture is drawn by FLUX.2 [klein] 4B (Apache-2.0) and kept in `pictures/<name>.jpg`. It is drawn again only with
   `--new-pictures`; `--pictures-only` stops after this step.
2. TRELLIS (MIT) builds a textured mesh from the picture. The GLB is kept in `--work` and reused while it is there.
3. The mesh is welded, reduced with `opengl_decimate`, unwrapped with `xatlas` and its skin baked from the generated surface.
   The two coarser levels carry their colour in the vertices and share one material.

The service is a local server with `POST /v1/images/generations` and `POST /v1/3d/generations`; it takes one request at a time.
The script needs `opengl_decimate`, `xatlas`, `pygltflib`, `scipy` and OpenGLContext.

Look at every model from several sides before keeping it. A poor one wants another seed, `mesh_seed` or prompt.

## What is stored and what is waiting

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
