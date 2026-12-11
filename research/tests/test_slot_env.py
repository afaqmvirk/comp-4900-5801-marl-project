import copy

import numpy as np
import pytest

from lunar.env import BatchEnv
from lunar.slot_env import SlotEnv, verify_slot_trace


def terrain(batch=1, side=13):
    grids = np.zeros((batch, side, side), np.uint8)
    grids[:, side//2, side//2] = 3
    return grids


def test_fair_ordered_pair_rotation_and_exclusive_motor_cost():
    with SlotEnv(1, horizon=48, period=8) as env:
        env.reset(terrain())
        seen = []
        for t in range(48):
            signal = env.slot()
            before = env.state()
            env.step(np.ones((1, 3), np.int32), grant=1)
            after = env.audit()
            moved = (after["heading"][0] - before["heading"][0]) % 4
            if (t+1) % 8:
                assert not signal["due"][0]
                assert (signal["requester"][0], signal["holder"][0]) == (-1, -1)
                assert after["last_sender"][0] == -1
                assert (moved == 1).all()
            else:
                requester, holder = signal["requester"][0], signal["holder"][0]
                seen.append((requester, holder))
                assert after["last_sender"][0] == requester
                assert after["last_actions"][0, requester] == 3
                assert moved[requester] == 0 and moved.sum() == 2
        assert seen == [(0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)]
        assert after["granted"].tolist() == [[2, 2, 2]]
        assert after["contested"].tolist() == [6]
        assert env.metrics()["sends"].tolist() == [6]
        assert not env.slot()["due"][0]


def test_single_and_empty_slots_and_disconnected_control_pair():
    with SlotEnv(3, horizon=3, period=3, radio_range=1) as env:
        env.reset(terrain(3))
        motors = np.array([[2, 2, 2], [2, 0, 0], [0, 0, 0]])
        for _ in range(2):
            env.step(motors)
        signal = env.slot()
        # Both last-lane invitees hear the lander but are two squares apart.
        assert signal["direct"].tolist() == [[False]*3, [False, True, True], [True]*3]
        assert not signal["peer"].any()
        env.step(motors, grant=1)
        audit = env.audit()
        assert audit["last_sender"].tolist() == [-1, 1, 0]
        assert audit["empty"].tolist() == [1, 0, 0]
        assert audit["single"].tolist() == [0, 1, 0]
        assert audit["contested"].tolist() == [0, 0, 1]


def test_peer_only_packet_and_personal_ack_with_independent_reconstruction():
    grid = terrain()
    grid[0, 0, 6] = 2
    trace = dict(terrain=grid[0].tolist(), horizon=12, period=6, radio_range=2, frames=[])
    prefix = [[2, 0, 0], [2, 1, 2], [1, 0, 0], [1, 1, 2]]
    with SlotEnv(1, horizon=12, period=6, radio_range=2) as env:
        env.reset(grid)
        for t, motor in enumerate(prefix + [[0, 0, 0]]*8, 1):
            before = env.audit()
            signal = env.slot()
            if t == 6:
                assert (not signal["direct"][0, 0]) and signal["peer"][0, 0]
                assert signal["pending_poi"].tolist() == [[1, 0, 0]]
            grant = int(t == 6)
            r, _ = env.step(np.array([motor]), grant)
            a, m = env.audit(), env.metrics()
            if t == 6:
                assert a["last_sender"][0] == 0 and a["delivered_poi"][0] == 0
                assert env.slot()["pending_poi"].tolist() == [[1, 0, 1]]
            if t == 12:
                assert a["last_sender"][0] == 2 and a["delivered_poi"][0] == 1
                assert env.slot()["pending_poi"][0, 0] == 1
                assert env.slot()["pending_poi"][0, 2] == 0
            trace["frames"].append(dict(t=t, pos=before["pos"][0].tolist(), heading=before["heading"][0].tolist(),
               motors=motor, grant=grant, actions=a["last_actions"][0].tolist(), team_reward=float(r[0, 0, 0]),
               coverage=m["coverage"][0], relay_cells=m["relay_cells"][0], sends=m["sends"][0]))
        trace.update(end_pos=a["pos"][0].tolist(), end_heading=a["heading"][0].tolist(),
                     final_metrics={k: v[0] for k, v in m.items()})
        result = verify_slot_trace(trace)
        assert result["relay_cells"] > 0 and result["poi_coverage"] == 1
        assert result["granted"] == [1, 0, 1]
        bad = copy.deepcopy(trace)
        bad["frames"][5]["grant"] = 0
        with pytest.raises(ValueError, match="arbitration"):
            verify_slot_trace(bad)


def test_canonical_observations_rewards_metrics_and_planner_on_executed_actions():
    g = terrain(3)
    g[1, 3, 1:8] = 1
    g[:, 1, 7] = 2
    g[2, 5:9, 9] = 1
    T, period = 127, 5
    rng = np.random.default_rng(789)
    visit = [(0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)]
    with SlotEnv(3, horizon=T, period=period, radio_range=3) as new, BatchEnv(3, horizon=T, radio_range=3) as ref:
        new.reset(g)
        ref.reset(g)
        for t in range(T):
            for actual, expected in zip(new.observe(), ref.observe()):
                np.testing.assert_array_equal(actual, expected)
            a, mask = ref.local()
            signal = new.slot()
            np.testing.assert_array_equal(signal["direct"], a[:, :, 81])
            np.testing.assert_array_equal(signal["peer"], a[:, :, 82])
            np.testing.assert_array_equal(signal["eligible"], mask[:, :, 3])
            np.testing.assert_array_equal(new.heuristic(32), ref.heuristic(32))
            motor = rng.integers(0, 3, (3, 3), dtype=np.int32)
            grant = rng.integers(0, 2, 3)
            actions = motor.copy()
            if (t+1) % period == 0:
                req, holder = visit[t//period % 6]
                for lane in range(3):
                    order = (req, holder) if grant[lane] else (holder, req)
                    for sender in order:
                        if mask[lane, sender, 3]:
                            actions[lane, sender] = 3
                            break
            for actual, expected in zip(new.step(motor, grant), ref.step(actions)):
                np.testing.assert_array_equal(actual, expected)
        for key, expected in ref.metrics().items():
            np.testing.assert_array_equal(new.metrics()[key], expected)


def test_complete_clone_subset_fork_and_selective_reset_are_independent():
    g = terrain(2)
    g[1, 10, 4] = 2
    with SlotEnv(2, horizon=17, period=2) as parent:
        parent.reset(g)
        motors = np.zeros((2, 3), np.int32)
        parent.step(motors)
        with parent.clone([1, 0, 0]) as sub:
            np.testing.assert_array_equal(sub.observe()[0], parent.observe()[0][[1, 0, 0]])
            sub.step(np.zeros((3, 3), np.int32), grant=np.array([0, 0, 1]))
            parent.step(motors, grant=0)
            assert sub.audit()["last_sender"].tolist() == [1, 1, 0]
            np.testing.assert_array_equal(sub.local()[0][1], parent.local()[0][0])
            before = sub.local()[0].copy()
            sub.reset_at([1], g[1:])
            assert sub.audit()["t"].tolist() == [2, 0, 2]
            np.testing.assert_array_equal(sub.local()[0][[0, 2]], before[[0, 2]])
            assert parent.audit()["t"].tolist() == [2, 2]
            a = sub.audit()
            with pytest.raises(ValueError):
                sub.step(np.zeros((3, 3), np.int32), [1, 2, 1])
            for key, val in a.items():
                np.testing.assert_array_equal(sub.audit()[key], val)
