import numpy as np

from lunar.decision_experiment import Tables, compose, condition, pick


def test_motion_and_broadcast_can_be_restored_independently():
    p = np.array([[.15, .25, .1, .5], [0., 0., 0., 1.]])
    other = np.array([[.4, 0., .4, .2], [0., 0., 0., 1.]])
    combined = compose(p, other)
    np.testing.assert_allclose(combined, [[.25, 0., .25, .5], [0., 0., 0., 1.]])
    np.testing.assert_allclose(compose(p, p), p)
    np.testing.assert_array_equal(pick(combined, np.array([.31, .07])), [2, 3])


def test_guidance_table_preserves_distinct_support_and_time_fallback():
    local = np.zeros((1, 1, 108))
    local[..., 96:] = np.eye(4)[[0, 2, 2]].ravel()
    mask = np.array([[[1, 0, 1, 1]]], dtype=bool)
    group, _ = condition("guided", local, mask)
    sums = np.zeros((128, 8, 4))
    counts = np.zeros((128, 8))
    sums[group.item(), 2] = [3., 0., 1., 4.]
    counts[group.item(), 2] = 8
    t = Tables("guided", sums, counts)
    expected = np.array([[[.375, 0, .125, .5]]])
    np.testing.assert_allclose(t.probabilities(local, mask), expected)
    local[..., 72] = .3
    np.testing.assert_allclose(t.probabilities(local, mask), expected)
    mask[..., 3] = False
    np.testing.assert_allclose(t.probabilities(local, mask), [[[.5, 0, .5, 0]]])
