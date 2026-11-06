"""A counter-based hash random source: a value depends on its address, not on draw order.

Every random decision in a town is a function of ``(seed, address...)`` where an
address is the structural name of the thing being decided, such as a plot id and
a stage name. Editing one plot cannot change a draw made for another, because no
draw consumes state another draw reads. The mixing function is SplitMix64's
finalizer, written in plain integer arithmetic so the values are the same on
every platform and NumPy release.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TypeVar

import numpy as np

__all__ = ['hash_u64', 'unit', 'Stream', 'unit_array']

_MASK = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_T = TypeVar('_T')


def _mix(value: int) -> int:
    value = (value + _GOLDEN) & _MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK
    return value ^ (value >> 31)


def _word(item: int | float | str | bytes) -> int:
    if isinstance(item, int):
        return item & _MASK
    if isinstance(item, float):
        return int(round(item * 1000.0)) & _MASK  # millimetres: an address by position is stable to a millimetre
    data = item.encode('utf-8') if isinstance(item, str) else item
    word = 0xCBF29CE484222325
    for byte in data:
        word = ((word ^ byte) * 0x100000001B3) & _MASK
    return word


def hash_u64(*address: int | float | str | bytes) -> int:
    """A 64-bit hash of the address, the same on every platform."""
    state = 0
    for item in address:
        state = _mix(state ^ _word(item))
    return state


def unit(*address: int | float | str | bytes) -> float:
    """A float in [0, 1) at the address."""
    return (hash_u64(*address) >> 11) * (1.0 / (1 << 53))


def unit_array(seed: int, counters: np.ndarray) -> np.ndarray:
    """Floats in [0, 1) for each integer in ``counters``, the vector form of ``unit(seed, k)``."""
    value = (counters.astype(np.uint64) ^ np.uint64(_mix(seed & _MASK))) + np.uint64(_GOLDEN)
    value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    value = value ^ (value >> np.uint64(31))
    return (value >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


class Stream:
    """The values at one address: ``Stream(seed, 'plot', 17)`` draws the same sequence every run."""

    def __init__(self, *address: int | float | str | bytes) -> None:
        self._base = hash_u64(*address)
        self._count = 0

    def child(self, *address: int | float | str | bytes) -> Stream:
        """The stream at a deeper address; it shares nothing with this stream's draws."""
        stream = Stream.__new__(Stream)
        stream._base = hash_u64(self._base, *address)
        stream._count = 0
        return stream

    def uniform(self, low: float = 0.0, high: float = 1.0) -> float:
        self._count += 1
        return low + (high - low) * unit(self._base, self._count)

    def integer(self, low: int, high: int) -> int:
        """An integer in [low, high], both included."""
        return low + min(int(self.uniform() * (high - low + 1)), high - low)

    def chance(self, probability: float) -> bool:
        return self.uniform() < probability

    def normal(self, mean: float = 0.0, deviation: float = 1.0) -> float:
        first = max(self.uniform(), 1e-12)
        return mean + deviation * math.sqrt(-2.0 * math.log(first)) * math.cos(
            2.0 * math.pi * self.uniform())

    def choice(self, items: Sequence[_T], weights: Sequence[float] | None = None) -> _T:
        if weights is None:
            return items[self.integer(0, len(items) - 1)]
        point = self.uniform() * sum(weights)
        for item, weight in zip(items, weights):
            point -= weight
            if point < 0.0:
                return item
        return items[-1]
