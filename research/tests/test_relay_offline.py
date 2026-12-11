import itertools

import numpy as np

from lunar.relay_offline import (
    allocation,
    fit_from_log,
    log_stages,
    logging_batch,
    population_certificate,
    score_exact,
)


def test_factual_optimizer_against_every_toy_joint_policy():
    hist = np.random.default_rng(22).integers(0, 20, size=(1, 3, 2, 2, 5))
    sender, grant = fit_from_log(hist)

    def direct_score(s, g):
        result = 0.0
        for a, b in itertools.product(range(3), range(2)):
            action = int(g[b, s[a]])
            observed = hist[0, a, b, action]
            result += (
                hist[0, a, b].sum()
                * sum(r * n for r, n in enumerate(observed))
                / observed.sum()
            )
        return result

    achieved = direct_score(sender[0], grant[0])
    best = max(
        direct_score(s, np.array(bits).reshape(2, 2))
        for s in itertools.product((0, 1), repeat=3)
        for bits in itertools.product((0, 1), repeat=4)
    )
    np.testing.assert_allclose(achieved, best, rtol=1e-15)


def test_one_scalar_logged_and_unobserved_actions_have_finite_fallback():
    from lunar.relay_assignment import Q, V

    batch = logging_batch(np.random.default_rng(125), 10000)
    assert batch.shape == (10000, 5)
    _, a, b, grant, reward = batch.T
    first, second = np.where(grant, a, b), np.where(grant, b, a)
    assert np.all((reward == V[first]) | (reward == V[first] + V[second]))
    assert np.all(reward[Q[second] == 0] == V[first[Q[second] == 0]])
    hist = np.zeros((1, 2, 2, 2, 4), int)
    hist[0, 0, 0, 1, 2] = 1
    sender, receiver = fit_from_log(hist)
    assert sender.shape == (1, 2) and receiver.shape == (1, 2, 2)


def test_logged_prefixes_and_exact_numerator_invariance():
    stream = list(log_stages(999, (4096, 8192)))
    single = next(iter(log_stages(999, (8192,))))
    np.testing.assert_array_equal(single[1], stream[1][1])
    assert single[2] == stream[1][2]
    assert np.all(stream[1][1] >= stream[0][1])
    upper, den, table, codes = population_certificate()
    assert all(x >= 2 and x % 2 == 0 for x in codes)
    reversed_labels = 1 - table[0], table[1][:, :, ::-1]
    np.testing.assert_array_equal(allocation(table), allocation(reversed_labels))
    assert score_exact(table) == score_exact(reversed_labels) == (upper, den)


def test_certificate_ignores_unreachable_receiver_actions():
    # A constant sender can never present a one. Both choices in that column
    # are equally valid descriptions of the very same deployed policy.
    sender = np.zeros((2, 9), int)
    receiver = np.zeros((2, 9, 2), bool)
    unreachable_change = receiver.copy()
    unreachable_change[:, :, 1] = True
    assert score_exact((sender, receiver)) == score_exact((sender, unreachable_change))
