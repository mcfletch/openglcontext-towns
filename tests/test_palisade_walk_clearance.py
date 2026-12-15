"""Under the palisade's wall-walk a walker passes between the stakes and the posts."""
import numpy as np
import pytest

from openglcontext_towns.fortifications import WALK_CLEARANCE, palisade_run
from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream

#: The strip under the walk that the capsule's axis may move in: from the lashed rails inside the stakes to the posts, less its 0.3 m radius.
CORRIDOR = (0.265 + 0.3, 1.12 - 0.3)


@pytest.mark.parametrize('detail', [0, 1])
def test_nothing_under_the_wall_walk_is_lower_than_a_capsule_with_margin(library, detail):
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)
    palisade_run(frame, np.array([0.0, 0.0]), np.array([24.0, 0.0]), 0.0, 0.0, height=4.4, stream=Stream(1, 'wall'))
    inside = -1.0  # the left of +x seen from above with +y up is -z
    low = []
    for primitive in mesh.mesh().primitives:
        points = primitive.positions[primitive.indices.reshape(-1, 3)].reshape(-1, 3)
        offset = points[:, 2] * inside
        under = (offset > CORRIDOR[0] - 0.3) & (offset < CORRIDOR[1] + 0.3) & (points[:, 1] < WALK_CLEARANCE - 1e-6) & (points[:, 1] > 0.1)
        low.extend(points[under].tolist())
    assert not low, low[:3]
