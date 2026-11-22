"""Compare the PPO world against the deployed mission loop, including staggered clocks."""
import numpy as np

from lunar import slot_env
from lunar.maps import load_pool
from lunar.slot_mission import Transfer, evaluate
from lunar.slot_nav import TrainingWorld


def test_training_and_deployment_agree_at_staggered_and_terminal_resets(monkeypatch):
    # Real evaluation generates the reference trajectories and chooses the grants itself.
    steps = []
    native = slot_env.SlotEnv

    class RecordingEnv(native):
        def step(self, motors, grant=None):
            actor, physical_mask = self.local()
            rewards, done = super().step(motors, grant)
            audit = self.audit()
            steps.append(dict(motors=motors.copy(), actor=actor.copy(), mask=physical_mask.copy(),
                              done=done.copy(), **{k: audit[k] for k in
                              ("pos", "heading", "last_sender", "last_actions", "delivered",
                               "delivered_poi", "target", "poi_count", "contested", "granted")}))
            return rewards, done

    maps = load_pool("data/val64.npz")[:3]
    with monkeypatch.context() as patch:
        patch.setattr(slot_env, "SlotEnv", RecordingEnv)
        results = evaluate(maps, Transfer(), navigator_seed=101, draw=331711)
    assert len(steps) == 512
    ref = {k: np.stack([s[k] for s in steps]) for k in steps[0]}
    world = TrainingWorld(3)
    try:
        mid = np.arange(3)
        age = np.zeros(3, int)
        accrued = np.zeros(3)
        world.reset(maps)
        for wall_tick in range(602):
            if wall_tick in (19, 134):
                i = 1 if wall_tick == 19 else 2
                mid[i] = (mid[i] + 1) % 3
                age[i] = 0
                accrued[i] = 0
                world.reset_at([i], maps[mid[i:i+1]])
            current = {k: x[age, mid] for k, x in ref.items()}
            actor, critic, mask = world.observe()
            np.testing.assert_array_equal(actor, current["actor"])
            np.testing.assert_array_equal(critic, np.broadcast_to(actor.mean(axis=1, keepdims=True), actor.shape))
            np.testing.assert_array_equal(mask[:, :, :3], current["mask"][:, :, :3])
            assert not mask[:, :, 3].any()
            parts, done = world.step(current["motors"])
            np.testing.assert_array_equal(done, current["done"])
            audit = world.env.audit()
            for k in ("pos", "heading", "last_actions", "last_sender", "contested", "granted",
                      "delivered", "delivered_poi", "target", "poi_count"):
                np.testing.assert_array_equal(audit[k], current[k])
            # The PPO reward telescopes to 256 times the same equal-weight final mission score.
            score = 128.*(current["delivered"]/current["target"] + current["delivered_poi"]/current["poi_count"])
            gain = score-accrued
            np.testing.assert_allclose(parts[:, :, 0], np.broadcast_to(gain[:, None], (3, 3)), atol=5e-6)
            assert not parts[:, :, 1:].any()
            accrued = score
            age += 1
            np.testing.assert_array_equal(world.t, age)
            reset = np.flatnonzero(done)
            if len(reset):
                for i in reset:
                    np.testing.assert_allclose(accrued[i], 256*results[mid[i]]["objective"])
                world.reset_at(reset, maps[mid[reset]])
                age[reset] = 0
                accrued[reset] = 0
    finally:
        world.env.close()
