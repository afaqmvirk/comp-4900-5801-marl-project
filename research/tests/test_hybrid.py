import numpy as np
import torch

from lunar.env import BatchEnv, OBS_DIM
from lunar.hybrid import DIM, PRIOR, GuidedActor, GuidedEnv, constraint, evaluate


def map_batch(n):
    maps = np.zeros((n, 13, 13), np.uint8)
    maps[:, 6, 6] = 3
    return maps


def test_proposals_deduplicate_without_changing_motor_actions():
    x = np.zeros((1, 2, OBS_DIM), np.float32)
    physical = np.array([[[1, 1, 1, 1], [1, 1, 1, 0]]], dtype=bool)
    feature, mask = constraint(x, physical, np.array([[[1, 1, 0], [2, 2, 2]]]))
    assert feature.shape == (1, 2, DIM)
    assert mask.tolist() == [[[True, True, False, True], [False, False, True, False]]]
    np.testing.assert_array_equal(feature[..., OBS_DIM+4:OBS_DIM+8].argmax(-1), [[1, 2]])
    actor = GuidedActor()
    for p in actor.parameters():
        torch.nn.init.zeros_(p)
    output = actor(torch.from_numpy(feature)).detach().numpy()
    np.testing.assert_array_equal(output, PRIOR * feature[..., OBS_DIM+4:OBS_DIM+8])


def test_guidance_is_private_and_preserves_mission_dynamics():
    maps = map_batch(2)
    maps[1, 0, 0] = 1  # Beyond every rover's first cone.
    with GuidedEnv(2, q=12, horizon=24) as guided, BatchEnv(2, horizon=24) as raw:
        for e in (guided, raw):
            e.reset(maps)
        obs, mask = guided.local()
        np.testing.assert_array_equal(obs[0], obs[1])
        np.testing.assert_array_equal(mask[0], mask[1])
        for _ in range(24):
            obs, mask = guided.local()
            action = obs[..., OBS_DIM+4:OBS_DIM+8].argmax(-1)
            advice = raw.heuristic(12)
            np.testing.assert_array_equal(action, advice)
            assert np.take_along_axis(mask, action[..., None], axis=-1).all()
            gr, gd = guided.step(action)
            rr, rd = raw.step(advice)
            np.testing.assert_array_equal(gr, rr)
            np.testing.assert_array_equal(gd, rd)
        for k, v in raw.metrics().items():
            np.testing.assert_array_equal(guided.metrics()[k], v)


def test_uniform_and_prior_use_reproducible_map_indexed_draws():
    maps = map_batch(3)
    for name in ("uniform", "prior"):
        a = evaluate(maps, horizon=24, q=12, controller=name, batch=3, seed=73)
        b = evaluate(maps, horizon=24, q=12, controller=name, batch=1, seed=73)
        assert a == b
        for row in a:
            assert row["rover_decisions"] == 3 * row["steps"]
            assert 0 <= row["nominal_overrides"] <= row["multiple_choices"] <= row["rover_decisions"]
