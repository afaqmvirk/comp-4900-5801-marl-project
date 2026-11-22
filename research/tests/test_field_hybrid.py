import numpy as np

from lunar import field_hybrid as hybrid
from lunar import ship_dense_hand, ship_roles
from lunar.slot_env import SlotEnv


def maps():
    data = np.zeros((2, 32, 32), np.uint8)
    data[:, 16, 16] = 3
    data[1, 19:24, 12:20] = 1
    data[1, 2:9, 20:31] = 1
    return data


def test_gate_uses_exact_counts_in_unequal_private_blocks():
    area = np.outer([21, 21, 22], [21, 21, 22]).ravel()
    known = np.array([0, 8, 17, 44, 125, 200, 36, 33, 400])
    hazards = np.array([0, 2, 0, 12, 3, 18, 7, 4, 173])
    x = np.zeros((1, 3, 96), np.float32)
    x[..., 36:72:4] = known / area
    x[..., 37:72:4] = hazards / area
    expected = (hazards.sum() + 4.8) / (known.sum() + 32.)
    np.testing.assert_allclose(hybrid.private_density(x, 64), expected, atol=0, rtol=0)


def test_pure_controls_match_every_motor_tick_including_returns_and_physical_sends():
    role = ship_roles.load_motor("learned")
    hand = ship_dense_hand.load_motor("dense")
    model = hybrid.Motor([0, 0], [1., 0.])
    with SlotEnv(2, horizon=137) as env:
        env.reset(maps())
        for tick in range(env.horizon):
            local, mask = env.local()
            args = (env, local, mask, None)
            actual = model.motor(*args)
            np.testing.assert_array_equal(actual[0], role.motor(*args)[0])
            np.testing.assert_array_equal(actual[1], hand.motor(*args)[1])
            np.testing.assert_array_equal(actual, model.motor(*args))
            env.step(actual, tick % 2)
        assert (env.metrics()["sends"] > 0).all()


def test_private_gate_and_commitment_survive_real_actions_and_lane_resets():
    data = maps()
    model = hybrid.Motor(0, .13)
    with SlotEnv(2, horizon=96) as env:
        env.reset(data)
        local, mask = env.local()
        np.testing.assert_array_equal(local[0, 0], local[1, 0])
        assert hybrid.private_density(local, 32)[1, 1] > .13
        model.motor(env, local, mask, None)
        commitment = np.array([[False, False, False], [False, True, False]])
        np.testing.assert_array_equal(model.use_hand, commitment)
        for tick in range(83):
            action = model.motor(env, *env.local(), None)
            np.testing.assert_array_equal(model.use_hand, commitment)
            env.step(action, tick % 2)
        env.reset_at([1], data[:1])
        model.motor(env, *env.local(), None)
        assert not model.use_hand.any()
        env.reset_at([1], data[1:])
        model.motor(env, *env.local(), None)
        np.testing.assert_array_equal(model.use_hand, commitment)


def test_delayed_switch_uses_shadow_proposal_conditioned_on_executed_trajectory():
    role = ship_roles.load_motor("learned")
    hand = ship_dense_hand.load_motor("dense")
    model = hybrid.Motor(24, .073)
    with SlotEnv(2, horizon=149) as env:
        env.reset(maps())
        chosen = np.zeros((2, 3), dtype=bool)
        distinct_after_switch = 0
        for tick in range(env.horizon):
            local, mask = env.local()
            args = (env, local, mask, None)
            ordinary = role.motor(*args)
            specialist = hand.motor(*args)
            if tick == 24:
                chosen = hybrid.private_density(local, 32) >= .073
                assert chosen.any() and not chosen.all()
            actual = model.motor(*args)
            np.testing.assert_array_equal(model.use_hand, chosen)
            np.testing.assert_array_equal(actual, np.where(chosen, specialist, ordinary))
            if tick >= 24:
                distinct_after_switch += np.count_nonzero(chosen & (ordinary != specialist))
            env.step(actual, tick % 2)
        assert distinct_after_switch > 0
