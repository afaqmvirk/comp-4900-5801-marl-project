"""Learn one-bit arbitration for two-window lunar science uplinks."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from .evaluate import write_csv

ROOT = Path("results/decision/relay")
VALUES = np.array([2.0, 5.0, 12.0])
RECOVERY = np.array([0.0, 0.45, 0.90])
V = np.repeat(VALUES, 3)
Q = np.tile(RECOVERY, 3)
LOSS = V * (1 - Q)
P_VALUE = np.array([[0.55, 0.32, 0.13], [0.25, 0.45, 0.30]])
P_LINK = np.array([[0.15, 0.35, 0.50], [0.40, 0.40, 0.20]])
TYPE_P = (P_VALUE[:, :, None] * P_LINK[:, None, :]).reshape(2, 9)
SEEDS = tuple(range(71, 81))
TEST_SEEDS = tuple(range(690000, 692048))
DEV_SEEDS = tuple(range(48100, 48228))
FRAMES = 64
BATCH = 2048
UPDATES = 1200
LR = 0.035
METRICS = (
    "science",
    "products",
    "first_slot_value",
    "remaining_product_value",
    "undelivered_science",
    "requester_wins",
    "bit_high",
    "allocation_accuracy",
)


def draw(rng, size):
    """Private types, potential second-window contacts and an unrelated matching sender."""
    c = rng.integers(0, 2, size=size)
    cdf = np.cumsum(TYPE_P, axis=1)
    cdf[:, -1] = 1

    def types():
        return (rng.random((*np.shape(c), 1)) >= cdf[c]).sum(axis=-1)

    a, b, other = types(), types(), types()
    contact_a = rng.random(size) < Q[a]
    contact_b = rng.random(size) < Q[b]
    return c, a, b, contact_a, contact_b, other


def mission_suite(seeds, frames=FRAMES):
    # Mission seeds own independent layout/type and channel realizations.
    draws = [draw(np.random.default_rng(s), frames) for s in seeds]
    return tuple(np.stack(x) for x in zip(*draws))


def score(a, b, contact_a, contact_b, grant):
    """Granting sends A now and leaves B for its private recovery opportunity."""
    return np.where(grant, V[a] + contact_b * V[b], V[b] + contact_a * V[a])


def expected(c, send, grant):
    """Expected score of arbitrary deterministic tables in one public terrain regime."""
    own = np.arange(9)
    choose = grant[own[None, :], send[:, None].astype(int)]
    r = np.where(choose, V[:, None] + (V * Q)[None, :], V[None, :] + (V * Q)[:, None])
    return np.einsum("i,j,ij->", TYPE_P[c], TYPE_P[c], r)


def best_response(c, message):
    # Action compares the receiver's own delay loss to the requester's
    # conditional mean delay loss. A tie keeps the slot with the receiver.
    thresholds = np.empty(2)
    for bit in (0, 1):
        weight = TYPE_P[c] * (message == bit)
        thresholds[bit] = (
            np.dot(weight, LOSS) / weight.sum() if weight.sum() > 0 else -1.0
        )
    return thresholds[None, :] > LOSS[:, None]


def optimal(candidates):
    send = np.zeros((2, 9), int)
    grant = np.zeros((2, 9, 2), bool)
    for c in (0, 1):
        best = -np.inf
        for message in candidates:
            response = best_response(c, message)
            value = expected(c, message, response)
            if value > best + 1e-12:
                best = value
                send[c], grant[c] = message, response
    return send, grant


def codes(attribute):
    _, ids = np.unique(attribute, return_inverse=True)
    return [
        np.asarray(bits)[ids]
        for bits in itertools.product((0, 1), repeat=int(ids.max()) + 1)
    ]


def controls():
    return {
        "no_bit_bayes": optimal([np.zeros(9, dtype=int)]),
        "value_bit_bayes": optimal(codes(V)),
        "contact_bit_bayes": optimal(codes(Q)),
        "one_bit_bayes": optimal(codes(np.arange(9))),
    }


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30.0, 30.0)))


def init(rng):
    return rng.normal(0, 0.12, (2, 9)), rng.normal(0, 0.12, (2, 9, 2))


class Adam:
    def __init__(self, params):
        self.m = np.zeros_like(params)
        self.v = np.zeros_like(params)
        self.t = 0

    def apply(self, params, gradient):
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * gradient
        self.v = 0.999 * self.v + 0.001 * gradient**2
        m = self.m / (1 - 0.9**self.t)
        v = self.v / (1 - 0.999**self.t)
        params += LR * m / (np.sqrt(v) + 1.0e-8)


def greedy(params):
    return (params[0] > 0).astype(int), params[1] > 0


def table_actions(table, c, a, b):
    message = table[0][c, a]
    return message, table[1][c, b, message]


def train(seed, updates=UPDATES, batch=BATCH):
    """On-policy joint REINFORCE with a learned centralized state baseline."""
    rng = np.random.default_rng(seed)
    params = init(rng)
    original = tuple(p.copy() for p in params)
    optim = [Adam(p) for p in params]
    critic = np.zeros((2, 9, 9))
    dev = mission_suite(DEV_SEEDS)
    curve = []
    best = -np.inf
    selected = None
    for step in range(1, updates + 1):
        c, a, b, ca, cb, _ = draw(rng, batch)
        ps = sigmoid(params[0][c, a])
        msg = (rng.random(batch) < ps).astype(int)
        pg = sigmoid(params[1][c, b, msg])
        grant = rng.random(batch) < pg
        delivered = score(a, b, ca, cb, grant)
        advantage = delivered - critic[c, a, b]
        # Score-function derivatives for the two sampled local actions share
        # the realized team return. The baseline predates this update's actions.
        gs = (
            np.bincount(
                c * 9 + a, weights=advantage * (msg - ps), minlength=18
            ).reshape(2, 9)
            / batch
        )
        gg = (
            np.bincount(
                (c * 9 + b) * 2 + msg, weights=advantage * (grant - pg), minlength=36
            ).reshape(2, 9, 2)
            / batch
        )
        for opt, p, g in zip(optim, params, (gs, gg)):
            opt.apply(p, g)
        keys = (c * 9 + a) * 9 + b
        total = np.bincount(keys, weights=advantage, minlength=162).reshape(2, 9, 9)
        freq = np.bincount(keys, minlength=162).reshape(2, 9, 9)
        critic += 0.10 * total / np.maximum(1, freq)
        if step % 100 == 0 or step == updates:
            dc, da, db, dca, dcb, _ = dev
            _, choice = table_actions(greedy(params), dc, da, db)
            dev_score = score(da, db, dca, dcb, choice).mean()
            curve.append(
                {
                    "update": step,
                    "training_science": delivered.mean(),
                    "validation_science": dev_score,
                }
            )
            if dev_score > best:
                best = dev_score
                selected = tuple(p.copy() for p in params)
    return original, selected, curve


def exact_value(table):
    return np.mean([expected(c, table[0][c], table[1][c]) for c in range(2)])


def calibrate():
    known = controls()
    rows = [
        {"method": name, "exact_science": exact_value(table)}
        for name, table in known.items()
    ]
    for seed in (901, 902, 903):
        _, selected, _ = train(seed)
        rows.append(
            {
                "method": f"pilot_seed_{seed}",
                "exact_science": exact_value(greedy(selected)),
            }
        )
    write_csv(ROOT / "development.csv", rows)
    print(rows, flush=True)


def plan():
    return {
        "training_seeds": SEEDS,
        "development_missions": [DEV_SEEDS[0], DEV_SEEDS[-1]],
        "independent_test_missions": [TEST_SEEDS[0], TEST_SEEDS[-1]],
        "mission_pairs": FRAMES,
        "train_updates": UPDATES,
        "pairs_per_update": BATCH,
        "learning_rate": LR,
        "validation_selection": "highest empirical delivered science, measured every 100 updates; first tie",
        "observation": "public terrain regime; private science and recovery category; grant holder also sees one bit",
        "training": "joint stochastic REINFORCE with action-independent state baseline, no imitation or oracle gradients",
        "endpoint": "mean science units delivered per two-window pair, 64 pairs per mission",
        "primary": "learned minus the knowledge-matched Bayes-optimal silent allocator; crossed lower 95% bound > 0",
        "oracle": "enumerate all 512 binary messages per regime with Bayes receiver; full-information loss ordering",
        "deployment": "greedy threshold >0 on local logits; a zero grant logit retains the slot",
        "comparators": [
            "tdma",
            "no_bit_bayes",
            "value_bit_bayes",
            "contact_bit_bayes",
            "one_bit_bayes",
            "central_forecast",
            "clairvoyant",
            "weights_reset",
            "broken_link",
        ],
        "broken_link": "replace the requester's bit with one from an independent same-regime product; grant policy frozen",
        "inference": "10000 jointly paired map/seed bootstrap draws, entropy 24228, and exact 1024 seed sign flips",
        "contact_probabilities": RECOVERY.tolist(),
        "values": VALUES.tolist(),
        "type_probabilities": TYPE_P.tolist(),
        "terrain_draw": "equiprobable per pair",
        "code_version": 1,
    }


def freeze():
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / "protocol.json"
    payload = json.dumps(plan(), indent=2) + "\n"
    if path.exists() and path.read_text() != payload:
        raise ValueError("protocol no longer matches frozen experiment")
    if not path.exists():
        path.write_text(payload, encoding="utf-8")


def fit():
    freeze()
    for seed in SEEDS:
        initial, parameters, curve = train(seed)
        d = ROOT / "runs" / str(seed)
        d.mkdir(exist_ok=True, parents=True)
        np.savez(
            d / "checkpoint.npz",
            initial_sender=initial[0],
            initial_grant=initial[1],
            sender=parameters[0],
            grant=parameters[1],
        )
        write_csv(d / "validation.csv", curve)
        print("fit", seed, flush=True)
    checkpoints = {
        str(s): hashlib.sha256(
            (ROOT / "runs" / str(s) / "checkpoint.npz").read_bytes()
        ).hexdigest()
        for s in SEEDS
    }
    (ROOT / "checkpoint_seal.json").write_text(json.dumps(checkpoints, indent=2) + "\n")


def outcomes(suite, method, table=None):
    c, a, b, ca, cb, ghost = suite
    if method == "central_forecast":
        grant = LOSS[a] > LOSS[b]
        message = np.zeros_like(a)
    elif method == "clairvoyant":
        grant = (V[a] * (~ca)) > (V[b] * (~cb))
        message = np.zeros_like(a)
    elif method == "tdma":
        # Requester role alternates by pair. It always takes window one.
        grant = np.ones_like(a, bool)
        message = np.zeros_like(a)
    else:
        send_from = ghost if method == "broken_link" else a
        message, grant = table_actions(table, c, send_from, b)
    science = score(a, b, ca, cb, grant)
    strict = LOSS[a] != LOSS[b]
    correct = ((LOSS[a] > LOSS[b]) == grant) & strict
    accuracy = correct.sum(axis=1) / np.maximum(1, strict.sum(axis=1))
    return np.stack(
        [
            science.mean(axis=1),
            (1 + np.where(grant, cb, ca).astype(int)).mean(axis=1),
            np.where(grant, V[a], V[b]).mean(axis=1),
            np.where(grant, V[b], V[a]).mean(axis=1),
            (V[a] + V[b] - science).mean(axis=1),
            grant.mean(axis=1),
            message.mean(axis=1),
            accuracy,
        ],
        axis=1,
    )


def evaluate():
    freeze()
    sealed = json.loads((ROOT / "checkpoint_seal.json").read_text())
    for seed in SEEDS:
        current = hashlib.sha256(
            (ROOT / "runs" / str(seed) / "checkpoint.npz").read_bytes()
        ).hexdigest()
        if current != sealed[str(seed)]:
            raise ValueError(
                f"Checkpoint for training seed {seed} changed after selection"
            )
    suite = mission_suite(TEST_SEEDS)
    baseline = controls()
    results = {}
    seed_rows = []
    codes_rows = []
    for k in ("tdma", *baseline, "central_forecast", "clairvoyant"):
        results[k] = [outcomes(suite, k, baseline.get(k))]
    for seed in SEEDS:
        with np.load(ROOT / "runs" / str(seed) / "checkpoint.npz") as model:
            learned = greedy((model["sender"], model["grant"]))
            reset = greedy((model["initial_sender"], model["initial_grant"]))
        for k, pair in (
            ("learned", learned),
            ("broken_link", learned),
            ("weights_reset", reset),
        ):
            results.setdefault(k, []).append(outcomes(suite, k, pair))
        for c in (0, 1):
            for j in range(9):
                codes_rows.append(
                    {
                        "seed": seed,
                        "regime": c,
                        "value": V[j],
                        "recovery": Q[j],
                        "learned_bit": learned[0][c, j],
                        "grant_if_zero": int(learned[1][c, j, 0]),
                        "grant_if_one": int(learned[1][c, j, 1]),
                        "model_optimal_bit": baseline["one_bit_bayes"][0][c, j],
                        "model_optimal_grant_if_zero": int(
                            baseline["one_bit_bayes"][1][c, j, 0]
                        ),
                        "model_optimal_grant_if_one": int(
                            baseline["one_bit_bayes"][1][c, j, 1]
                        ),
                    }
                )
    results = {k: np.stack(v) for k, v in results.items()}
    # Use separate files for mission IDs and the rectangular arrays: no repeated
    # deterministic controllers, arbitrary pickled data or per-frame outcome log.
    np.savez_compressed(
        ROOT / "mission_outcomes.npz",
        mission_seeds=TEST_SEEDS,
        training_seeds=SEEDS,
        metric_names=METRICS,
        **results,
    )
    for method, data in results.items():
        for seed, sample in zip(SEEDS if len(data) > 1 else (0,), data):
            seed_rows.append(
                dict(
                    method=method,
                    seed=seed,
                    missions=len(sample),
                    **dict(zip(METRICS, sample.mean(axis=0))),
                )
            )
    write_csv(ROOT / "seed_means.csv", seed_rows)
    write_csv(ROOT / "learned_codes.csv", codes_rows)
    summarize(results)


def summarize(results):
    rng = np.random.default_rng(24228)
    s = len(SEEDS)
    m = len(TEST_SEEDS)
    reps = 10000
    # Each bootstrap replicate draws one common terrain/packet mission sample
    # and one common training-seed sample for all paired comparisons.
    sm = rng.multinomial(s, [1 / s] * s, size=reps) / s
    summaries = []
    comparisons = []
    differences = {
        k: results["learned"][:, :, 0] - v[:, :, 0]
        for k, v in results.items()
        if k != "learned"
    }
    samples = {
        **{("mean", k): v[:, :, 0] for k, v in results.items()},
        **{("diff", k): v for k, v in differences.items()},
    }
    boots = {k: [] for k in samples}
    for start in range(0, reps, 128):
        n = min(128, reps - start)
        wm = rng.multinomial(m, [1 / m] * m, size=n) / m
        for k, v in samples.items():
            if len(v) == 1:
                replicate = np.einsum("bm,m->b", wm, v[0])
            else:
                by_map = np.einsum("bs,sm->bm", sm[start : start + n], v)
                replicate = np.einsum("bm,bm->b", wm, by_map)
            boots[k].extend(replicate)
    for (kind, k), v in samples.items():
        lo, hi = np.percentile(boots[kind, k], [2.5, 97.5])
        entry = {
            "method": k,
            "science": v.mean(),
            "low": lo,
            "high": hi,
            "missions": m,
            "training_seeds": len(v) if kind == "diff" or len(v) > 1 else 0,
        }
        if kind == "mean":
            summaries.append(entry)
        else:
            seed_avg = v.mean(axis=1)
            null = np.array(
                [
                    np.mean(seed_avg * np.array(signs))
                    for signs in itertools.product((-1, 1), repeat=s)
                ]
            )
            entry.update(
                positive_seeds=int((seed_avg > 0).sum()),
                sign_flip_p=float(np.mean(abs(null) >= abs(seed_avg.mean()) - 1e-12)),
            )
            comparisons.append(entry)
    write_csv(ROOT / "means.csv", summaries)
    write_csv(ROOT / "learned_minus.csv", comparisons)
    print(summaries, flush=True)


def verify():
    """Check the public artifact against independently reconstructed dropped packets."""
    freeze()
    c, a, b, ca, cb, ghost = mission_suite(TEST_SEEDS)
    offered = V[a] + V[b]
    archive = ROOT / "mission_outcomes.npz"
    solvers = controls()
    optimal = exact_value(solvers["one_bit_bayes"])
    optimum_count = 0
    total_rows = 0
    with np.load(archive, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["mission_seeds"], TEST_SEEDS)
        np.testing.assert_array_equal(saved["training_seeds"], SEEDS)
        assert set(saved["metric_names"]) == set(METRICS)
        for i, seed in enumerate(SEEDS):
            path = ROOT / "runs" / str(seed) / "checkpoint.npz"
            if (
                hashlib.sha256(path.read_bytes()).hexdigest()
                != json.loads((ROOT / "checkpoint_seal.json").read_text())[str(seed)]
            ):
                raise ValueError(f"checkpoint hash mismatch for {seed}")
            with np.load(path) as model:
                learned = greedy((model["sender"], model["grant"]))
                reset = greedy((model["initial_sender"], model["initial_grant"]))
                if i == 0:
                    initial, selected, _ = train(seed)
                    for name, weights in zip(
                        ("initial_sender", "initial_grant", "sender", "grant"),
                        (*initial, *selected),
                    ):
                        # Floating-point optimizers can differ in their last bits across CPUs.
                        # The deployed decisions and the archived checkpoint digest are exact.
                        np.testing.assert_allclose(model[name], weights, rtol=0, atol=1e-12)
                        np.testing.assert_array_equal(model[name] > 0, weights > 0)
            optimum_count += int(abs(exact_value(learned) - optimal) < 1e-10)
            policies = {
                "learned": learned,
                "broken_link": learned,
                "weights_reset": reset,
            }
            if i == 0:
                policies.update(solvers)
                policies.update(
                    {"tdma": None, "central_forecast": None, "clairvoyant": None}
                )
            for name, pair in policies.items():
                idx = i if name in ("learned", "broken_link", "weights_reset") else 0
                if pair is not None:
                    message = pair[0][c, ghost if name == "broken_link" else a]
                    give = pair[1][c, b, message]
                elif name == "tdma":
                    give = np.ones_like(a, bool)
                elif name == "central_forecast":
                    give = V[a] + V[b] * Q[b] > V[b] + V[a] * Q[a] + 1e-12
                else:
                    give = np.where(cb, 0, V[b]) < np.where(ca, 0, V[a])
                lost = np.where(give, (~cb) * V[b], (~ca) * V[a])
                measured = (offered - lost).mean(axis=1)
                np.testing.assert_array_equal(measured, saved[name][idx, :, 0])
                np.testing.assert_array_equal(lost.mean(axis=1), saved[name][idx, :, 4])
                np.testing.assert_array_equal(
                    (2 - (lost > 0)).mean(axis=1), saved[name][idx, :, 1]
                )
                total_rows += len(measured)
        with (ROOT / "means.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                if (
                    abs(saved[row["method"]][:, :, 0].mean() - float(row["science"]))
                    > 1e-10
                ):
                    raise ValueError("summary has changed")
        with (ROOT / "learned_minus.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                d = saved["learned"][:, :, 0] - saved[row["method"]][:, :, 0]
                if abs(d.mean() - float(row["science"])) > 1e-10:
                    raise ValueError("paired estimate differs")
    audit = {
        "verified_seed_mission_rows": total_rows,
        "distinct_holdout_missions": len(TEST_SEEDS),
        "physical_contact_pairs": len(TEST_SEEDS) * FRAMES,
        "trained_policies": len(SEEDS),
        "training_contact_pairs": len(SEEDS) * UPDATES * BATCH,
        "exact_population_optimum": optimal,
        "trained_greedy_policies_reaching_exact_optimum": optimum_count,
        "independently_retrained_and_matched_seed": SEEDS[0],
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }
    (ROOT / "audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(audit, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("pilot", "plan", "train", "evaluate", "verify")
    )
    stage = parser.parse_args().stage
    {
        "pilot": calibrate,
        "plan": freeze,
        "train": fit,
        "evaluate": evaluate,
        "verify": verify,
    }[stage]()


if __name__ == "__main__":
    main()
