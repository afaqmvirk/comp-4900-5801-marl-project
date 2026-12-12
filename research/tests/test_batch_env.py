import numpy as np
import pytest

from lunar.env import BatchEnv, CRITIC_DIM, OBS_DIM, REACTIVE_DIM


def clear_world(batch=1, side=13):
    maps = np.zeros((batch, side, side), dtype=np.uint8)
    maps[:, side // 2, side // 2] = 3
    return maps


def test_hidden_terrain_affects_only_privileged_critic():
    maps = clear_world(batch=2, side=21)
    maps[1, 1, 1] = 2
    maps[1, 1, 2] = 1
    with BatchEnv(2) as env:
        env.reset(maps)
        local, critic, mask = env.observe()
        np.testing.assert_array_equal(local[0], local[1])
        np.testing.assert_array_equal(mask[0], mask[1])
        np.testing.assert_array_equal(env.reactive()[0], env.reactive()[1])
        assert np.any(critic[0] != critic[1])
        a, m = env.local()
        np.testing.assert_array_equal(a, local)
        np.testing.assert_array_equal(m, mask)


def play_relay(blackout):
    with BatchEnv(1, team_size=2, radio_range=3, horizon=20, blackout=blackout) as env:
        env.reset(clear_world())
        # North rover moves beyond lander range. South rover loops around the
        # lander to bridge the gap. Each send consumes a separate time step.
        actions = [[2, 1], [2, 2], [2, 1], [0, 2], [0, 2], [0, 2], [3, 1], [0, 3]]
        rewards, observations = [], []
        for i, a in enumerate(actions):
            local, mask = env.local()
            assert np.all(mask[0, np.arange(2), a])
            reward, _ = env.step(np.array([a]))
            rewards.append(reward)
            observations.append(local)
        return np.stack(observations), np.stack(rewards), env.metrics()


def test_blackout_changes_actor_knowledge_and_preserves_packet_delivery():
    physical_obs, physical_rewards, physical_metrics = play_relay(False)
    blind_obs, blind_rewards, blind_metrics = play_relay(True)
    np.testing.assert_array_equal(physical_obs[:7], blind_obs[:7])
    assert np.any(physical_obs[7, 0, 1] != blind_obs[7, 0, 1])
    np.testing.assert_array_equal(physical_rewards, blind_rewards)
    assert physical_metrics["relay_cells"].item() == 7
    for key in physical_metrics:
        np.testing.assert_array_equal(physical_metrics[key], blind_metrics[key])


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_team_independent_encoders_and_masks(n):
    with BatchEnv(2, team_size=n, horizon=4, auto_send=True) as env:
        env.reset(clear_world(2))
        local, critic, mask = env.observe()
        assert local.shape == (2, n, OBS_DIM)
        assert critic.shape == (2, n, CRITIC_DIM)
        assert env.reactive().shape == (2, n, REACTIVE_DIM)
        assert mask.dtype == np.bool_
        assert np.all(mask[:, :, :3]) and not np.any(mask[:, :, 3])
        for _ in range(4):
            env.step(env.heuristic(8))
        assert np.all(env.metrics()["sends"] == 4 * n)


def test_partial_reset_and_completed_lanes_are_isolated():
    with BatchEnv(2, team_size=2, horizon=2) as env:
        maps = clear_world(2)
        env.reset(maps)
        a = np.zeros((2, 2), dtype=int)
        _, done = env.step(a)
        assert not done.any()
        env.reset_at([0], maps[:1])
        _, done = env.step(a)
        assert done.tolist() == [False, True]
        before = env.state()
        rewards, done = env.step(a)
        assert done.all()
        assert not rewards[1].any()
        assert before["t"].tolist() == [1, 2]
        np.testing.assert_array_equal(before["heading"][1], env.state()["heading"][1])
        _, _, mask = env.observe()
        assert np.isfinite(env.metrics()["coverage_auc"]).all() and mask[:, :, 0].all()


def test_invalid_inputs_leave_current_batch_intact():
    with BatchEnv(2, team_size=2) as env:
        maps = clear_world(2)
        with pytest.raises(RuntimeError):
            env.local()
        env.reset(maps)
        bad = maps.copy()
        bad[1, 0, 0] = 255
        before = env.observe()[0]
        with pytest.raises(ValueError):
            env.reset(bad)
        for indices in ([0, 0], [0, 3], [-1, 0]):
            with pytest.raises(ValueError):
                env.reset_at(indices, maps)
        with pytest.raises(ValueError):
            env.reset_at([0], clear_world(side=14))
        for action in (np.full((2, 2), -1), np.full((2, 2), 2**40), [[0, 1], [0, 4]]):
            with pytest.raises(ValueError):
                env.step(action)
        np.testing.assert_array_equal(env.observe()[0], before)
    with pytest.raises(RuntimeError):
        env.metrics()


def test_fast_planner_matches_stepping_primitive_actions():
    maps = clear_world(2)
    maps[1, 2:7, 3] = 1
    with BatchEnv(2, horizon=64) as direct, BatchEnv(2, horizon=64) as stepped:
        direct.reset(maps)
        stepped.reset(maps)
        direct_metrics = direct.run_heuristic(12)
        done = np.zeros(2, dtype=bool)
        while not done.all():
            _, done = stepped.step(stepped.heuristic(12))
        for key, values in stepped.metrics().items():
            np.testing.assert_array_equal(values, direct_metrics[key])
