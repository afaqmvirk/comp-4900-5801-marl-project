import numpy as np
import pytest
from lunar.maps import make_map, reachable


@pytest.mark.parametrize("side,density", [(12,.08), (16,.15), (24,.25), (64,.15)])
def test_reachable_clear_spawns_and_reproducibility(side, density):
    one, two = (np.random.default_rng(500) for _ in range(2))
    for _ in range(8):
        a, _ = make_map(one, side, density)
        b, _ = make_map(two, side, density)
        np.testing.assert_array_equal(a, b)
        if a is None:
            continue
        y,x = np.argwhere(a == 3)[0]
        assert np.count_nonzero(a[y-1:y+2,x-1:x+2]) == 1
        assert (a == 2).sum() == round(.05 * side**2)
        np.testing.assert_array_equal(reachable(a, (y-1,x)), (a == 0) | (a == 2))
