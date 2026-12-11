import json

import numpy as np
import pytest

from lunar.evaluate import evaluate
from lunar.replay_check import clear_segment, verify


def test_closed_cell_intersection():
    assert not clear_segment((0, 0), (1, 1), {(0, 1)})
    assert clear_segment((0, 0), (1, 1), {(1, 1)})
    assert clear_segment((1, 1), (0, 0), {(0, 0)})
    assert not clear_segment((1, 4), (1, 1), {(1, 2)})
    assert clear_segment((1, 4), (1, 1), {(2, 2)})


@pytest.mark.parametrize("n,peer,auto,cap", [(3, True, False, 0), (2, False, False, 0),
                                               (4, True, True, 0), (5, True, False, 3)])
def test_independent_replay(tmp_path, n, peer, auto, cap):
    grid = np.zeros((1, 13, 13), dtype=np.uint8)
    grid[:, 6, 6] = 3
    grid[:, 2:4, 4] = 1
    grid[:, 4, 9] = 1
    grid[:, 2, 2:5] = 2
    pool_path = tmp_path / "test.npz"
    np.savez(pool_path, maps=grid)
    path = tmp_path / "trace.json"
    row, = evaluate(pool_path, controller="random", n=n, horizon=96, only=[0],
                    peer=peer, auto_send=auto, radio_range=cap, trace_path=path)
    trace = json.loads(path.read_text())
    checked = verify(trace)
    for name, actual in checked.items():
        assert actual == pytest.approx(row[name])
    trace["frames"][5]["coverage"] += .01
    with pytest.raises(ValueError, match="step 6 delivered coverage"):
        verify(trace)
