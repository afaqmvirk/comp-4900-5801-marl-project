import itertools

import numpy as np
import pytest

from lunar.relay_assignment import (
    LOSS,
    TYPE_P,
    Q,
    V,
    best_response,
    controls,
    exact_value,
    expected,
    greedy,
    mission_suite,
    outcomes,
    score,
    train,
)


def test_second_window_cost_and_ceiling():
    a, b = 8, 3
    for ca, cb, grant in itertools.product((False, True), repeat=3):
        now, later = (a, b) if grant else (b, a)
        realized = cb if grant else ca
        assert score(a, b, ca, cb, grant) == V[now] + (V[later] if realized else 0)
    for a, b in itertools.product(range(9), repeat=2):
        for c in (0, 1):
            # Exhaust the four potential recovery outcomes; verify expected
            # loss ranking against direct enumeration of delivered science.
            predicted = []
            for grant in (False, True):
                predicted.append(
                    sum(
                        score(a, b, ca, cb, grant)
                        * (Q[a] if ca else 1 - Q[a])
                        * (Q[b] if cb else 1 - Q[b])
                        for ca, cb in itertools.product((False, True), repeat=2)
                    )
                )
            assert predicted[1] - predicted[0] == pytest.approx(LOSS[a] - LOSS[b])


def test_bayes_receiver_and_exact_one_bit_optimum():
    tables = controls()
    for c in (0, 1):
        # Every message map can choose keep/grant separately for each receiver
        # information state. Sum cell-wise maxima of direct payoff integrals.
        keep = V[None, :] + (V * Q)[:, None]
        give = V[:, None] + (V * Q)[None, :]
        joint = np.outer(TYPE_P[c], TYPE_P[c])
        best = -np.inf
        for code in itertools.product((0, 1), repeat=9):
            send = np.array(code)
            total = 0
            for bit in (0, 1):
                event = joint * (send[:, None] == bit)
                total += np.maximum(
                    (keep * event).sum(axis=0), (give * event).sum(axis=0)
                ).sum()
            assert expected(c, send, best_response(c, send)) == pytest.approx(total)
            best = max(best, total)
        s, g = tables["one_bit_bayes"]
        assert expected(c, s[c], g[c]) == pytest.approx(best)
    assert exact_value(tables["one_bit_bayes"]) > exact_value(tables["no_bit_bayes"])


def test_training_repeatability_and_independent_mission_streams():
    first_initial, first_selected, _ = train(8001, updates=4, batch=128)
    second_initial, second_selected, _ = train(8001, updates=4, batch=128)
    for a, b in zip(
        (*first_initial, *first_selected), (*second_initial, *second_selected)
    ):
        np.testing.assert_array_equal(a, b)
    sample = mission_suite((701, 702), frames=29)
    reverse = mission_suite((702, 701), frames=29)
    for a, b in zip(sample, reverse):
        np.testing.assert_array_equal(a, b[::-1])
    out = outcomes(sample, "learned", greedy(first_selected))
    assert out.shape == (2, 8)
    for i in range(2):
        np.testing.assert_allclose(
            out[i, 0] + out[i, 4], (V[sample[1][i]] + V[sample[2][i]]).mean()
        )


def test_broken_link_keeps_grant_policy_and_replaces_only_request():
    c, a, b, ca, cb, ghost = mission_suite((711, 712), frames=80)
    table = controls()["one_bit_bayes"]
    changed = outcomes((c, a, b, ca, cb, ghost), "broken_link", table)
    expected_science = []
    for mission in range(2):
        points = []
        for j in range(80):
            key = (mission, j)
            received = table[0][c[key], ghost[key]]
            allocated = table[1][c[key], b[key], received]
            points.append(score(a[key], b[key], ca[key], cb[key], allocated))
        expected_science.append(np.mean(points))
    np.testing.assert_allclose(changed[:, 0], expected_science)
