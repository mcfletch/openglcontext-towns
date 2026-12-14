"""Hero buildings: single buildings made to be explored and used as stages, each with a history in its parts.

A town's own buildings (:mod:`openglcontext_towns.house`) are one of many and are built for the street. A hero
building is built once, to be walked into: an exterior in three levels of detail, an interior in three
more, furnishings modelled once and placed many times, and zones that show the interior only to a camera
that can see it. :mod:`openglcontext_towns.heroes.tavern` is the first.

The pieces common to every hero building are here:

- :mod:`openglcontext_towns.heroes.library` - the kit's materials and the artwork of the hero buildings;
- :mod:`openglcontext_towns.heroes.artwork` - the pictures drawn in code (stained glass, carved panels, tapestries);
- :mod:`openglcontext_towns.heroes.model` - a reusable model built at several levels of detail;
- :mod:`openglcontext_towns.heroes.review` - a model or a building drawn from several sides to PNG files.
"""
