import numpy as np
import pytest

from lunar.endurance import capped_median, outcomes
from lunar.env import BatchEnv


def test_censored_median_and_deadline_events():
    assert capped_median([2, 0, 0, 0]) == ""
    assert capped_median([1, 8, 0, 0]) == 8
    assert capped_median([1, 2, 0, 0, 0]) == ""
    assert capped_median([0, 10, 11]) == 11


@pytest.mark.parametrize("name", ["uniform", "prior"])
def test_frozen_support_controls_reproduce_original_action_sampling(name):
    from lunar.env import METRICS
    from lunar.hybrid import evaluate

    grid = np.zeros((2, 12, 12), np.uint8)
    grid[:, 6, 6] = 3
    grid[1, 2:5, 2] = 1
    T = 64
    rows, _ = outcomes(grid, name, None, T, prefixes=(T,), draw_seed=102227)
    reference = evaluate(grid, horizon=T, q=32, controller=name, seed=102227)
    for a, b in zip(rows, reference):
        for k in METRICS:
            assert a[k] == pytest.approx(b[k])


def test_milestones_and_prefix_area_against_integer_deliveries():
    grid = np.zeros((2, 9, 9), np.uint8)
    grid[:, 4, 4] = 3
    grid[1, 1:4, 1] = 1
    horizon = 96
    rows, snaps = outcomes(grid, "frontier", None, horizon, prefixes=(1, 17, 96))
    with BatchEnv(2, horizon=horizon) as env:
        env.reset(grid)
        curve = []
        done = np.zeros(2, bool)
        first_finished = np.zeros(2, int)
        for t in range(1, horizon + 1):
            _, now = env.step(env.heuristic(32))
            first_finished[now & ~done] = t
            done = now
            curve.append(env.metrics()["coverage"])
        metrics = env.metrics()
    curve = np.stack(curve)
    for i, row in enumerate(rows):
        assert row["censored"] == int(not done[i])
        assert row["observed_steps"] == (first_finished[i] or horizon)
        assert row["coverage_auc"] == pytest.approx(curve[:, i].mean())
        assert row["coverage"] == metrics["coverage"][i]
        for level in (90, 95, 99, 100):
            when = np.flatnonzero(curve[:, i] >= level / 100)
            assert row[f"hit_{level}"] == (when[0] + 1 if len(when) else "")
    for snap in snaps:
        t, i = snap["tick"], snap["map"]
        assert snap["coverage_auc"] == pytest.approx(curve[:t, i].mean())
        assert snap["coverage"] == curve[t - 1, i]
