"""The furnishings of the magic shop's workshop: the bookcases, bed corner, tables and what is on them, cages, drapes and lanterns.

Importing this module registers every workshop model in :data:`WORKSHOP_PIECES` (:data:`WORKSHOP` records each one's kind and triangle budget) and
:func:`workshop_model` builds one at three levels of detail. The models themselves are in the ``furnishings_workshop_*`` modules.
"""
from __future__ import annotations

from openglcontext_towns.heroes import (
    furnishings_workshop_apparatus,
    furnishings_workshop_bed,
    furnishings_workshop_books,
    furnishings_workshop_cages,
    furnishings_workshop_cases,
    furnishings_workshop_circle,
    furnishings_workshop_dangling,
    furnishings_workshop_dishes,
    furnishings_workshop_engines,
    furnishings_workshop_hangings,
    furnishings_workshop_machines,
    furnishings_workshop_papers,
    furnishings_workshop_spans,
    furnishings_workshop_tables,
)
from openglcontext_towns.heroes.furnishings_workshop_shapes import WORKSHOP, WORKSHOP_PIECES, workshop_model

__all__ = ['WORKSHOP', 'WORKSHOP_PIECES', 'workshop_model', 'furnishings_workshop_apparatus', 'furnishings_workshop_bed', 'furnishings_workshop_books', 'furnishings_workshop_cages', 'furnishings_workshop_cases', 'furnishings_workshop_circle',
           'furnishings_workshop_dangling', 'furnishings_workshop_dishes', 'furnishings_workshop_engines', 'furnishings_workshop_hangings', 'furnishings_workshop_machines', 'furnishings_workshop_papers', 'furnishings_workshop_spans', 'furnishings_workshop_tables']
