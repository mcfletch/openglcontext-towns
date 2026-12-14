"""The inside of a town house, made by rules from its :class:`~openglcontext_towns.biography.BuildingSpec`.

The steps, each plain data until the last:

- :mod:`~openglcontext_towns.townhouse.shell` reads the exterior: its storeys, walls and openings;
- :mod:`~openglcontext_towns.townhouse.floorplan` places the chimney breast, the stair and the partitions, and names the rooms;
- :mod:`~openglcontext_towns.townhouse.furnish` furnishes each room by the rules for its kind and places the lamps;
- :mod:`~openglcontext_towns.townhouse.assemble` draws it all and writes a glTF document.

:mod:`~openglcontext_towns.townhouse.walkcheck` walks the written file with the engine's character controller, and
:mod:`~openglcontext_towns.townhouse.survey` runs the planner and furnisher over every house of a town.
"""
