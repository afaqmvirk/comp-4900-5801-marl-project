import numpy as np
import torch

from lunar.learn import Config, Policy, Rollouts, critic_input, gae, load_policy, mix_rewards, network, optimize
from lunar.recurrent import RecurrentActor, RecurrentPolicy


def test_factorial_holds_shared_objective_fixed():
    components = np.array([10., 4., -2., 7.], dtype=np.float32).reshape(1, 1, 4)
    expected = {"shared": 10, "flat": 7, "difference": 5.5, "shaping": 8, "full": 3.5, "ippo": 3.5}
    for variant, target in expected.items():
        np.testing.assert_allclose(mix_rewards(components, variant, .75), target)
    local, privileged = np.ones((2, 3, 4)), np.zeros((2, 3, 6))
    assert critic_input(local, privileged, "ippo").shape == (2, 3, 4)
    assert critic_input(local, privileged, "full").shape == (2, 3, 10)


def test_gae_cuts_episode_boundaries_and_bootstraps_partials():
    reward = np.array([[[1., 2.]], [[3., 4.]], [[5., 6.]]], dtype=np.float32)
    value = np.full_like(reward, 2)
    done = np.array([[False], [True], [False]])
    adv, target = gae(reward, value, done, np.array([[8., 8.]]), gamma=.5, lam=1.)
    expected = np.array([[[2.5, 4]], [[3, 4]], [[9, 10]]])
    np.testing.assert_allclose(target, expected)
    np.testing.assert_allclose(adv, expected - value)


def test_masked_execution_and_exact_checkpoint_roundtrip(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(95)
    actor = network(2, 8, 4, .01)
    local = np.zeros((3, 2, 2), dtype=np.float32)
    mask = np.broadcast_to(np.array([False, True, True, False]), (3, 2, 4)).copy()
    uniforms = np.array([[0., .49], [.51, .999], [.1, .8]])
    policy = Policy(actor)
    actions = policy.act(local, mask, uniforms=uniforms)
    np.testing.assert_array_equal(actions, [[1, 1], [2, 2], [1, 2]])
    assert np.all(policy.act(local, mask) == 1)
    path = tmp_path / "model.pt"
    torch.save(dict(local_dim=2, hidden=8, actor=actor.state_dict()), path)
    np.testing.assert_array_equal(load_policy(path).act(local, mask, uniforms=uniforms), actions)


class TinyBatch:
    """Staggered deterministic terminations exercise asynchronous resets and restore."""

    def __init__(self, batch, team):
        self.batch = batch
        self.team = team
        self.age = np.zeros(batch, dtype=int)
        self.terrain = np.zeros(batch, dtype=int)
        self.track = np.zeros((batch, team), dtype=int)

    def reset_at(self, lanes, maps):
        self.age[lanes] = 0
        self.track[lanes] = 0
        self.terrain[lanes] = maps[:, 0, 0]

    def reset(self, maps):
        self.reset_at(np.arange(self.batch), maps)

    def observe(self):
        age = np.broadcast_to(self.age[:, None], self.track.shape)
        local = np.stack((age, self.track), axis=-1).astype(np.float32)
        all_terrain = np.broadcast_to(self.terrain[:, None, None], (*self.track.shape, 1))
        return local, all_terrain.astype(np.float32), np.ones((*self.track.shape, 4), dtype=bool)

    def step(self, actions):
        self.track += actions
        self.age += 1
        parts = np.broadcast_to(actions[..., None], (*self.track.shape, 4)).astype(np.float32)
        return parts, self.age >= 2 + self.terrain

    def reactive(self):
        return np.broadcast_to(self.age[:, None, None], (self.batch, self.team, 1)).astype(np.float32)


def test_staggered_rollout_resume_and_ppo_update():
    torch.set_num_threads(1)
    torch.manual_seed(31)
    cfg = Config("train", "val", "out", batch=4, horizon=12, team_size=2, hidden=8, minibatch=16)
    maps = np.arange(8, dtype=np.uint8).reshape(8, 1, 1)
    original = Rollouts(TinyBatch(cfg.batch, cfg.team_size), maps, cfg)
    actor, critic = network(2, cfg.hidden, 4, .01), network(3, cfg.hidden, 1, 1.)
    data, _ = original.collect(actor, critic, 15)
    original_rng = torch.get_rng_state()
    snapshot = original.snapshot()
    restored = Rollouts(TinyBatch(cfg.batch, cfg.team_size), maps, cfg)
    restored.restore(snapshot)
    np.testing.assert_array_equal(original.env.track, restored.env.track)
    np.testing.assert_array_equal(original.env.age, restored.env.age)
    original_data, _ = original.collect(actor, critic, 7)
    torch.set_rng_state(original_rng)
    restored_data, _ = restored.collect(actor, critic, 7)
    for key in original_data:
        torch.testing.assert_close(original_data[key], restored_data[key])
    before = list(actor.parameters())[-1].detach().clone()
    optim = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=cfg.lr)
    losses = optimize(actor, critic, optim, data, cfg)
    assert all(np.isfinite(list(losses.values())))
    assert not torch.equal(list(actor.parameters())[-1], before)


def test_recurrent_bptt_and_reset_boundaries():
    torch.set_num_threads(1)
    torch.manual_seed(32)
    actor = RecurrentActor(3, 8)
    x = torch.randn(5, 2, 3, requires_grad=True)
    starts = torch.zeros(5, 2, dtype=torch.bool)
    starts[3, 0] = True
    h0 = torch.randn(2, 8)
    stacked = actor.sequence(x, h0, starts)
    hidden = h0
    outputs = []
    for t in range(len(x)):
        hidden = hidden.masked_fill(starts[t, :, None], 0)
        scores, hidden = actor.step(x[t], hidden)
        outputs.append(scores)
    torch.testing.assert_close(stacked, torch.stack(outputs))
    stacked[-1].sum().backward()
    assert torch.all(x.grad[:3, 0] == 0)
    assert torch.any(x.grad[0, 1] != 0)
    # Evaluation resets discard only lanes that ended.
    policy = RecurrentPolicy(actor)
    mask = np.ones((2, 1, 4), dtype=bool)
    policy.act(np.ones((2, 1, 3), dtype=np.float32), mask)
    policy.reset(np.array([True, False]))
    assert torch.all(policy.hidden[0] == 0) and torch.any(policy.hidden[1] != 0)


def test_recurrent_trainer_restores_hidden_and_trains():
    torch.set_num_threads(1)
    torch.manual_seed(33)
    cfg = Config("train", "val", "out", variant="recurrent", batch=4, horizon=12, team_size=2,
                 hidden=8, minibatch=16)
    maps = np.arange(8, dtype=np.uint8).reshape(8, 1, 1)
    original = Rollouts(TinyBatch(cfg.batch, cfg.team_size), maps, cfg)
    actor, critic = RecurrentActor(1, cfg.hidden), network(3, cfg.hidden, 1, 1.)
    data, _ = original.collect(actor, critic, 15)
    original_rng = torch.get_rng_state()
    restored = Rollouts(TinyBatch(cfg.batch, cfg.team_size), maps, cfg)
    restored.restore(original.snapshot())
    original_data, _ = original.collect(actor, critic, 7)
    torch.set_rng_state(original_rng)
    restored_data, _ = restored.collect(actor, critic, 7)
    for key in original_data:
        torch.testing.assert_close(original_data[key], restored_data[key])
    optim = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=cfg.lr)
    losses = optimize(actor, critic, optim, data, cfg)
    assert all(np.isfinite(list(losses.values())))
