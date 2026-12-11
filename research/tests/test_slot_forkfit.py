from itertools import product
import json
from pathlib import Path

import numpy as np

from lunar.slot_forkfit import ForkPolicy, load_policy, optimal_bit


def test_sender_and_receiver_equal_unrestricted_brute_force():
    delta = np.array([[1.3, -4.2, .1], [-.3, 2.1, 4.4], [2., .5, -6.], [-3., 4., 1.]])
    joint = []
    for bits in product((0, 1), repeat=4):
        for dec in product((0, 1), repeat=6):
            action = np.array(dec).reshape(2, 3)[list(bits)]
            joint.append((delta*action).sum())
    sender, receiver, optimum = optimal_bit(delta)
    assert sender[0] == 0
    assert np.isclose(optimum, max(joint))
    assert np.isclose((delta*receiver.T[sender]).sum(), max(joint))
    _, tie, _ = optimal_bit(np.zeros((3, 4)))
    assert not tie.any()


def test_archived_forks_obey_contact_time_and_deployment_contract():
    root = Path(__file__).resolve().parents[1] / "results/slot/forkfit"
    with np.load(root / "training_forks.npz") as f:
        private, outcomes, before = f["private"], f["outcomes"], f["before"]
        assert len(np.unique(f["map_id"])) == 256
        assert len(np.unique(np.stack((f["map_id"], f["tick"]), axis=1), axis=0)) == len(before)
        np.testing.assert_array_equal(np.unique(f["tick"] % 8), [0])
        assert np.all(outcomes >= before[:, None, None, :])
        assert np.all(outcomes[:, 1] >= outcomes[:, 0])
        assert np.all(outcomes <= f["totals"][:, None, None, :])
        for action, role in ((0, 1), (1, 0)):
            peer_only = private[:, role, 2] == 0
            assert peer_only.any() and np.all(private[peer_only, role, 3] == 1)
            np.testing.assert_array_equal(outcomes[peer_only, 0, action], before[peer_only])
        at_deadline = f["tick"] == 512
        assert at_deadline.any()
        np.testing.assert_array_equal(outcomes[at_deadline, 1], outcomes[at_deadline, 0])
        selected = json.loads((root / "selection.json").read_text())["winners"]["objective"]
        policy = ForkPolicy(json.loads((root / f"{selected}.json").read_text()))
        x = private[:, 0].copy()
        phase = (f["tick"] > 256).astype(int)
        sent = policy.encode(phase, x)
        recv = policy.grant(phase, private[:, 1], sent)
        assert 0 < recv.sum() < len(recv)
        x[:, 5:] = np.nan
        np.testing.assert_array_equal(policy.encode(phase, x), sent)
        np.testing.assert_array_equal(load_policy().encode(phase, x), sent)
