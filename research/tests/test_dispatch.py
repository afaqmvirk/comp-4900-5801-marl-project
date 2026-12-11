from pathlib import Path

import numpy as np

from lunar.dispatch import SCHEDULE, masked_random, rollout, seeds_for
from lunar.env import OBS_DIM
from lunar.hybrid import DIM, evaluate
from lunar.maps import load_pool


class MaskPolicy:
    def __init__(self, dim):
        self.dim = dim

    def act(self, local, mask, *, uniforms):
        assert local.shape[-1] == self.dim
        return masked_random(mask, uniforms)


def test_dispatch_support_and_seed_accounting():
    mask = np.array([[[False, True, False, True], [False, True, True, False]]])
    np.testing.assert_array_equal(masked_random(mask, np.array([[0., .9999]])), [[1, 2]])
    assert len(SCHEDULE) == 7
    assert sum(len(seeds_for(m)) for m in SCHEDULE) == 27
    assert seeds_for("random16_frontier") == (0,)


def test_dispatch_continuity_matches_original_policies_on_validation():
    maps = load_pool(Path(__file__).resolve().parents[1] / "data" / "val.npz")[:3]
    actors = {"full": MaskPolicy(OBS_DIM), "guided": MaskPolicy(DIM)}
    raw = {m: rollout(maps, m, actors, seed=458) for m in SCHEDULE}
    guided = evaluate(maps, horizon=128, q=12, controller="learned", policy=actors["guided"], seed=458)
    for i in range(len(maps)):
        assert raw["guided"][i]["coverage_auc"] == guided[i]["coverage_auc"]
        baseline = raw["full"][i]["coverage_t16"]
        assert all(raw[m][i]["coverage_t16"] == baseline for m in
                   ("full16_guided", "full16_frontier", "random16_frontier"))
        late = raw["frontier112_full"][i]
        assert late["coverage_t16"] == raw["frontier"][i]["coverage_t16"]
        assert late["full_ticks"] == max(0, late["steps"] - 112)
        for method in ("full16_frontier", "full16_guided"):
            r = raw[method][i]
            assert r["full_ticks"] == min(16, r["steps"])
            assert r["full_ticks"] + r["guided_ticks"] + r["frontier_ticks"] == r["steps"]
