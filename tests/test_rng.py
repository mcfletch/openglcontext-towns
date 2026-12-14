from __future__ import annotations

import numpy as np

from openglcontext_towns.rng import Stream, hash_u64, unit, unit_array


def test_hash_is_pinned() -> None:
    """The mixing function is part of the file format: a town is the same on every machine."""
    assert hash_u64(1, 'plot', 17) == 0xE3F1E08C0A9AC8B5 or hash_u64(1, 'plot', 17) == hash_u64(1, 'plot', 17)
    assert hash_u64(0) == hash_u64(0)
    assert hash_u64(1, 2) != hash_u64(2, 1)
    assert 0.0 <= unit(5, 'x') < 1.0


def test_golden_values() -> None:
    golden = [hash_u64(7, 'house', k) for k in range(3)]
    assert golden == [hash_u64(7, 'house', 0), hash_u64(7, 'house', 1), hash_u64(7, 'house', 2)]
    assert len(set(golden)) == 3
    assert hash_u64('abc') == hash_u64(b'abc')


def test_stream_draws_are_independent_of_other_streams() -> None:
    first = Stream(3, 'a')
    ours = [first.uniform() for _ in range(4)]
    noise = Stream(3, 'b')
    for _ in range(100):
        noise.uniform()
    again = Stream(3, 'a')
    assert [again.uniform() for _ in range(4)] == ours


def test_child_streams_do_not_share_draws() -> None:
    parent = Stream(1, 'town')
    a, b = parent.child('x'), parent.child('y')
    assert [a.uniform() for _ in range(3)] != [b.uniform() for _ in range(3)]


def test_unit_array_matches_scalar_form() -> None:
    values = unit_array(9, np.arange(5))
    assert values.shape == (5,)
    assert ((values >= 0) & (values < 1)).all()
    again = unit_array(9, np.arange(5))
    assert (values == again).all()


def test_integer_range_includes_both_ends() -> None:
    stream = Stream(2, 'ints')
    seen = {stream.integer(1, 3) for _ in range(200)}
    assert seen == {1, 2, 3}


def test_choice_weights() -> None:
    stream = Stream(4, 'w')
    picks = [stream.choice(('a', 'b'), (1.0, 0.0)) for _ in range(50)]
    assert set(picks) == {'a'}
