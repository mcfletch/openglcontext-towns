# Making the elvish cathedral's statues

`make.py` turns a picture of a figure into the mesh asset the cathedral places, in
`src/openglcontext_towns/heroes/cathedral/statuary/<name>.glb`. The statues are `goddess`,
`priestess`, `acolyte` and `stag`. Each file is a standard glTF binary with the finest level as the mesh of its root node, the
coarser levels as `MSFT_lod` alternatives and the vertex normals; `oglc-view` opens it as it is.

```bash
python tools/statues/make.py goddess priestess acolyte stag --work ~/statue-work --service http://127.0.0.1:8000
```

From a development container, the host's server is at `http://172.17.0.1:8000`.

## What it needs

- the workspace's `flux-server`, running: its `/v1/3d/geometry` (TripoSG) builds the geometry, and its image endpoints draw new pictures;
- `numpy`, `scipy`, `scikit-image`, `pygltflib`, `pillow`, `opengl_decimate` and `OpenGLContext` in the interpreter.

## The steps

1. The picture: `pictures/<name>.jpg`, or with `--new-pictures` one drawn from the prompt and seed in `make.py`.
2. Geometry from the picture: depth 9, 20 steps. About 40 s.
3. The face: a figure's whole-body mesh has no facial detail, so a close-up of the head (`pictures/<name>_head.jpg`) is
   modelled on its own, fitted to the body by its nearest points starting from the tips of the ears, and joined to it as a
   blend of the two distance fields. The goddess takes the whole head, joined at the neck; the attendants take the face
   only, inside an ellipsoid, and keep their own veil and hood.
4. Levels of detail with `opengl_decimate`. The coarsest levels are the unjoined body mesh.

Each step's result is kept in the `--work` directory and reused; delete a file to make it again.

## A new statue

Add an entry to `STATUES` in `make.py`, run it with `--new-pictures`, and copy the pictures it drew into `pictures/`.
The ear positions and the face's ellipsoid are in the work mesh's units: the figure is 4.2 high and stands on y = 0.
Render the result before using it: the fit prints its scale, turn and median distance (0.01 or less for the four here).
Then register a piece for it in `src/openglcontext_towns/heroes/cathedral/furnishings_statuary.py`.

The pictures were drawn by FLUX.2 [klein] 4B (Apache-2.0) and the geometry by TripoSG (MIT).
