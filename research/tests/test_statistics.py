import numpy as np
from lunar.analyze import interval, sensitivity


def test_paired_seed_interval_and_map_uncertainty():
    a = np.array([.3,.5,.55,.42,.48])
    average, lower, upper = interval(a+.02 - a)
    np.testing.assert_allclose([average,lower,upper],.02)
    result = interval([0,1]*50,"map")
    assert .35 < result[1] < result[0] == .5 < result[2] < .65


def test_two_way_resampling_keeps_identical_pair_effects():
    paired = np.full((5, 100), .02)
    result = sensitivity("base", paired)
    np.testing.assert_allclose([result["mean"], result["two_way_low"], result["two_way_high"],
                                result["leave_one_seed_low"], result["leave_one_seed_high"]], .02)
    assert result["seed_wins"] == 5 and result["two_sided_sign_flip_p"] == .0625
