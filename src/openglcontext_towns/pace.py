"""The walking pace of the places a walker goes."""
from __future__ import annotations

__all__ = ['INDOOR_PACE']

#: A walker indoors keeps this share of its outdoor walk and run speed (``OGLC_zone`` ``walkPace``): rooms are small and doors narrow, so
#: the outdoor speed overshoots a doorway or a table before the walker can stop.
INDOOR_PACE = 0.55
