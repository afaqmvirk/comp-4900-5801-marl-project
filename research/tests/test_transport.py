"""Independent checks of the direct-evidence ledger and frozen actor information."""

from collections import Counter
from functools import cache

import numpy as np
import pytest

from lunar.env import METRICS, BatchEnv
from lunar.replay_check import clear_segment
from lunar.transport_env import TransportBatch


def direct_oracle(grid, actions, cap):
    """Set-based geometry, movement and direct uploads. It has no peer-map code."""
    T, n = len(actions), len(actions[0])
    side = len(grid)
    y, x = np.argwhere(grid == 3)[0]
    lander = int(x), int(y)
    direction = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    offsets = ((0, -1), (0, 1), (1, 0), (-1, 0), (1, -1))
    pos = [(lander[0] + a, lander[1] + b) for a, b in offsets[:n]]
    heading = [0, 2, 1, 3, 1][:n]
    obstacles = {(int(x), int(y)) for y, x in np.argwhere(grid == 1)}
    cells = {(x, y) for x in range(side) for y in range(side)}
    targets = cells - obstacles - set(pos) - {lander}
    pois = {(int(x), int(y)) for y, x in np.argwhere(grid == 2)} & targets
    personal = [set() for _ in pos]
    delivered = set()
    total_coverage, poi_arrivals, sends, moves, failed = 0, 0, 0, 0, 0

    @cache
    def visible(p, q):
        return clear_segment(p, q, obstacles)

    def observe():
        for i, ((x, y), h) in enumerate(zip(pos, heading)):
            dx, dy = direction[h]
            for f in range(5):
                for l in range(-f, f + 1):
                    p = (x + dx * f - dy * l, y + dy * f + dx * l)
                    if p in targets and visible((x, y), p):
                        personal[i].add(p)

    observe()
    for t, joint in enumerate(actions, 1):
        uploaded = set()
        for i, p in enumerate(pos):
            if joint[i] != 3:
                continue
            sends += 1
            d2 = (p[0] - lander[0]) ** 2 + (p[1] - lander[1]) ** 2
            if (not cap or d2 <= cap**2) and visible(p, lander):
                uploaded |= personal[i]
        poi_arrivals += t * len((uploaded - delivered) & pois)
        delivered |= uploaded
        total_coverage += len(delivered)
        next_pos = []
        for (x, y), h, a in zip(pos, heading, joint):
            dx, dy = direction[h]
            q = x + dx, y + dy
            legal = (
                a == 2
                and q in cells
                and q not in obstacles
                and q not in pos
                and q != lander
            )
            next_pos.append(q if legal else None)
        multiplicity = Counter(next_pos)
        for i, (a, p) in enumerate(zip(joint, next_pos)):
            if a in (0, 1):
                heading[i] = (heading[i] + (1 if a else -1)) % 4
            if a == 2:
                moves += 1
                if p is None or multiplicity[p] > 1:
                    failed += 1
                else:
                    pos[i] = p
        observe()
        if delivered == targets:
            break
    complete = targets == delivered
    union = set.union(*personal)
    multi = sum(sum(c in sight for sight in personal) > 1 for c in union)
    return {
        "coverage_auc": (total_coverage + (T - t) * len(targets) * complete)
        / (T * len(targets)),
        "coverage": len(delivered) / len(targets),
        "complete": int(complete),
        "steps": t,
        "poi_time": (poi_arrivals + T * len(pois - delivered)) / len(pois)
        if pois
        else 0,
        "poi_coverage": len(pois & delivered) / len(pois) if pois else 0,
        "seen": len(union) / len(targets),
        "overlap": multi / len(union) if union else 0,
        "sends": sends,
        "failed_forward": failed,
        "attempted_forward": moves,
        "relay_cells": 0,
    }


def test_necessary_two_hop_survives_receiving_but_fails_at_restricted_lander():
    grid = np.zeros((1, 13, 13), np.uint8)
    grid[0, 6, 6] = 3
    grid[0, 0, 6] = 2
    actions = np.array(
        [[2, 0, 0], [2, 1, 2], [1, 0, 0], [1, 1, 2], [3, 0, 3], [0, 0, 3]]
    )
    with TransportBatch(grid, len(actions), radio_range=2) as paired:
        for joint in actions:
            paired.step(joint[None, :])
        both = paired.metrics()[0]
    assert both[0, METRICS.index("relay_cells")] > 0
    assert both[0, METRICS.index("poi_coverage")] == 1
    assert both[1, METRICS.index("poi_coverage")] == 0
    assert both[0, METRICS.index("sends")] == both[1, METRICS.index("sends")]


@pytest.mark.parametrize("blackout", [False, True])
def test_actor_parity_and_independent_direct_endpoints(blackout):
    grid = np.zeros((1, 9, 9), np.uint8)
    grid[0, 4, 4] = 3
    grid[0, 2, 2:5] = 1
    grid[0, 6:8, 6] = 2
    T, n, cap = 320, 5, 3
    actions = np.random.default_rng(19).integers(0, 4, (T, n))
    expected = direct_oracle(grid[0], actions, cap)
    with (
        TransportBatch(grid, T, n=n, radio_range=cap, blackout=blackout) as paired,
        BatchEnv(
            1, horizon=T, team_size=n, radio_range=cap, blackout=blackout
        ) as ordinary,
    ):
        ordinary.reset(grid)
        completed_ordinary = False
        for joint in actions:
            if not completed_ordinary:
                for a, b in zip(paired.local(), ordinary.local()):
                    np.testing.assert_array_equal(a, b)
                _, done = ordinary.step(joint[None, :])
                completed_ordinary = done[0]
            if paired.step(joint[None, :]).all():
                break
        full, direct = paired.metrics()[0]
        np.testing.assert_allclose(
            full, [ordinary.metrics()[m][0] for m in METRICS], atol=1e-12
        )
        for name, val in expected.items():
            assert direct[METRICS.index(name)] == pytest.approx(val)
        assert full[3] < direct[3], (
            "fixture must continue the direct-only ledger beyond ordinary completion"
        )
