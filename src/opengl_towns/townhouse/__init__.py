"""The inside of a town house, made by rules from its :class:`~opengl_towns.biography.BuildingSpec`.

The steps, each plain data until the last:

- :mod:`~opengl_towns.townhouse.shell` reads the exterior: its storeys, walls and openings;
- :mod:`~opengl_towns.townhouse.floorplan` places the chimney breast, the stair and the partitions, and names the rooms;
- :mod:`~opengl_towns.townhouse.furnish` furnishes each room by the rules for its kind and places the lamps;
- :mod:`~opengl_towns.townhouse.assemble` draws it all and writes a glTF document.

:mod:`~opengl_towns.townhouse.walkcheck` walks the written file with the engine's character controller, and
:mod:`~opengl_towns.townhouse.survey` runs the planner and furnisher over every house of a town.
"""
