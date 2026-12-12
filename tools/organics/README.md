# The trades' organic models

Carcasses, hams, fowl, hares and fish in the butcher's and fishmonger's are meshes generated from pictures, not geometry written in
code. Each is stored in `src/opengl_towns/heroes/trades/organics/` as `<name>.npz` (three levels of detail) and `<name>.jpg` (the
skin of the finest), and placed with `opengl_towns.heroes.trades.organics.place_organic`.

## Making a model

    python tools/organics/make.py ham fowl --work /tmp/organics --service http://172.17.0.1:8000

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
   The two coarser levels carry their colour in the vertices and share one material.

The levels hold about `triangles`, a quarter of that, and at most 60. The service is a local server with
`POST /v1/images/generations` and `POST /v1/3d/generations`; it takes one request at a time. The script needs `opengl_decimate`,
`xatlas`, `pygltflib`, `scipy`, `Pillow` and OpenGLContext.

`--seed` and `--mesh-seed` try another seed without editing `subjects.py`; the seeds that made the stored model are the ones
`subjects.py` holds.

Look at every model from several sides before keeping it: a furnishing that calls `place_organic` drawn with
`python -m opengl_towns.heroes.trades.review`. A poor one wants another seed, `mesh_seed` or prompt.

## What is stored and what is waiting

All nine are stored. The pictures that made them are in `pictures/`; the seeds are the ones `subjects.py` holds.

| name | pose | levels (triangles) | skin |
| --- | --- | --- | --- |
| `pig_carcass` | a side of pork hung from a hook ring at the top, cut face toward +z, pale skin on the far side | 5000, 1250, 60 | 1024 |
| `sheep_carcass` | a split lamb carcass standing on its shank, cut faces to front and back | 4500, 1124, 57 | 1024 |
| `beef_side` | a side of beef hung from a hook stub, cut face toward +z | 5000, 1250, 60 | 1024 |
| `ham` | a cured ham leg standing on its broad end, hock up | 1500, 374, 30 | 512 |
| `fowl` | a plucked trussed chicken lying breast up, legs toward +z | 1500, 374, 25 | 512 |
| `hare` | a hare hung head down by its hind legs, furred back toward +z | 1500, 374, 28 | 512 |
| `fish_herring`, `fish_trout`, `fish_pike` | a whole fish lying on its side, flank up, head toward +z | 1200, 300, 22 to 24 | 512 |

The far side of `pig_carcass` is the colour of its rim, which is a single pale skin tone with a little banding. A model that hangs
is hung from its top: `place_organic(..., anchor='top')`.
