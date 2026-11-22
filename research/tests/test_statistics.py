import numpy as np
from lunar.analyze import interval


def test_paired_seed_interval_and_map_uncertainty():
    a = np.array([.3,.5,.55,.42,.48])
    average, lower, upper = interval(a+.02 - a)
    np.testing.assert_allclose([average,lower,upper],.02)
    result = interval([0,1]*50,"map")
    assert .35 < result[1] < result[0] == .5 < result[2] < .65
