"""Fit and certify decentralized one-bit relay policies from factual randomized uplinks."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from .evaluate import write_csv

ROOT = Path("results/decision/relay_offline")
SEEDS = tuple(range(121, 131))
PILOTS = (1771, 1772, 1773, 1774)
BUDGETS = (4096, 16384, 65536, 262144, 1048576)
PILOT_BUDGETS = (*BUDGETS, 4194304)
TEST_MISSIONS = tuple(range(790000, 792048))
FRAMES = 64
LOG_BLOCK = 4096


def partitions(n):
    """Message complementation gives the same allocations; pin the first symbol to zero."""
    return np.array(
        [(0, *tail) for tail in itertools.product((0, 1), repeat=n - 1)], dtype=np.int64
    )


def fit_from_log(hist):
    """Input is a lossless frequency table of (context, opaque A, opaque B, grant, reward).

    No environment constants, packet values, forecasts or reference policies are inputs.
    Only one action/reward pair was logged for each training contact.
    """
    if hist.ndim != 5 or hist.shape[-2] != 2 or (hist < 0).any() or not hist.sum():
        raise ValueError(
            "expected nonempty nonnegative factual counts by action and reward"
        )
    counts = hist.sum(axis=-1)
    rewards = hist @ np.arange(hist.shape[-1], dtype=np.int64)
    global_mean = rewards.sum() / counts.sum()
    model = np.divide(
        rewards, counts, out=np.full(counts.shape, global_mean), where=counts > 0
    )
    observed_state = counts.sum(axis=-1)
    weighted = model * observed_state[..., None]
    symbols = partitions(hist.shape[1])
    sender = np.empty((hist.shape[0], hist.shape[1]), dtype=np.uint8)
    receiver = np.empty((hist.shape[0], hist.shape[2], 2), dtype=bool)
    for c in range(hist.shape[0]):
        # For each candidate sender code, maximize learned expected reward at
        # each of the receiver's observable information states (private B, bit).
        groups = np.stack(
            [np.einsum("ks,sba->kba", symbols == bit, weighted[c]) for bit in (0, 1)],
            axis=2,
        )
        values = groups.max(axis=3).sum(axis=(1, 2))
        k = values.argmax()
        sender[c] = symbols[k]
        receiver[c] = groups[k, :, :, 1] > groups[k, :, :, 0]
    return sender, receiver


def logging_batch(rng, n):
    """Synthetic data source: draw only the recovery outcome for the rover actually deferred."""
    from .relay_assignment import TYPE_P, Q, V

    regime = rng.integers(0, 2, n)
    cdf = TYPE_P.cumsum(axis=1)
    cdf[:, -1] = 1.0
    a = (rng.random((n, 1)) >= cdf[regime]).sum(axis=1)
    b = (rng.random((n, 1)) >= cdf[regime]).sum(axis=1)
    grant = rng.integers(0, 2, n)
    first = np.where(grant, a, b)
    deferred = np.where(grant, b, a)
    delivered = V[first] + (rng.random(n) < Q[deferred]) * V[deferred]
    return np.column_stack((regime, a, b, grant, delivered)).astype(np.uint8)


def log_stages(seed, budgets, block=LOG_BLOCK):
    rng = np.random.default_rng(seed)
    count = 0
    hist = np.zeros((2, 9, 9, 2, 25), dtype=np.int64)
    sha = hashlib.sha256()
    for target in budgets:
        while count < target:
            batch = logging_batch(rng, min(block, target - count))
            key = np.ravel_multi_index(batch.T, hist.shape)
            hist += np.bincount(key, minlength=hist.size).reshape(hist.shape)
            sha.update(batch.tobytes())
            count += len(batch)
        yield target, hist.copy(), sha.hexdigest()


def population():
    """Evaluator-only integer numerators: all probabilities/prior weights are rational."""
    from .relay_assignment import P_LINK, P_VALUE, RECOVERY, VALUES

    vp = np.rint(100 * P_VALUE).astype(np.int64)
    qp = np.rint(100 * P_LINK).astype(np.int64)
    v = np.repeat(VALUES.astype(np.int64), len(RECOVERY))
    q = np.tile(np.rint(100 * RECOVERY).astype(np.int64), len(VALUES))
    w = (vp[:, :, None] * qp[:, None, :]).reshape(2, 9)
    # Utility numerator before applying joint private-type weights.
    keep = 100 * v[None, :] + (q * v)[:, None]
    grant = 100 * v[:, None] + (q * v)[None, :]
    mass = w[:, :, None] * w[:, None, :]
    joint = mass[..., None] * np.stack((keep, grant), axis=-1)[None]
    return joint, 2 * 10000**2 * 100


def score_exact(table):
    joint, denominator = population()
    sender, receiver = table
    total = 0
    for c in range(2):
        decisions = receiver[c, np.arange(9)[None, :], sender[c, :, None]]
        total += np.where(decisions, joint[c, :, :, 1], joint[c, :, :, 0]).sum()
    return int(total), denominator


def population_certificate():
    """Independent literal enumeration over all 512 codes, including both symbol labels."""
    joint, denominator = population()
    best_by_regime = []
    for c in range(2):
        best = -1
        contenders = []
        for code in itertools.product((0, 1), repeat=9):
            value = 0
            responses = np.empty((9, 2), bool)
            for bit in (0, 1):
                selected = np.array(code) == bit
                at_receiver = joint[c, selected].sum(axis=0)
                responses[:, bit] = at_receiver[:, 1] > at_receiver[:, 0]
                value += sum(max(int(x), int(y)) for x, y in at_receiver)
            if value > best:
                best = value
                contenders = []
            if value == best:
                contenders.append((code, responses.copy()))
        best_by_regime.append((best, contenders))
    numerator = sum(v for v, _ in best_by_regime)
    first = [s[0] for _, s in best_by_regime]
    table = np.array([x[0] for x in first]), np.array([x[1] for x in first])
    return numerator, denominator, table, [len(s) for _, s in best_by_regime]


def protocol():
    return {
        "training_seeds": SEEDS,
        "pilot_seeds": PILOTS,
        "prefix_budgets": BUDGETS,
        "primary_budget": BUDGETS[-1],
        "test_mission_seeds": [TEST_MISSIONS[0], TEST_MISSIONS[-1]],
        "test_missions": len(TEST_MISSIONS),
        "frames_per_mission": FRAMES,
        "primary": "number of final policies with zero exact population regret relative to best one-bit policy",
        "secondary": "paired realized science vs optimal silence, optimal value/contact-only bit and exact one-bit optimum",
        "auxiliary": "same trained allocator with an independent same-context sender input, and full-information forecast benchmark",
        "development_rule": "four pilot seeds tested through 4194304; 4/4 exact from 65536; froze 1048576 as primary with all preceding fits reported",
        "logging": "independent fair first-slot grant; only granted packet and a single deferred recovery sampled; one scalar team reward logged",
        "fit": "empirical state frequencies and mean observed rewards per action, all 256 one-bit partitions per terrain regime",
        "tie": "first lexicographic partition with first symbol zero; retain slot on empirical action-value tie",
        "unobserved_state_action": "pooled mean across all observed factual rewards; unobserved states have zero empirical mass",
        "selection": "all registered training prefixes retained, fixed final budget, no checkpoint or test-based selection",
        "label_count": 0,
        "randomization": "PCG64 factual trajectory stream per seed",
        "certificate": "exact integer score vs complete enumeration of 512 codes per context and pointwise-optimal grant actions",
    }


def freeze():
    ROOT.mkdir(exist_ok=True, parents=True)
    content = json.dumps(protocol(), indent=2) + "\n"
    path = ROOT / "protocol.json"
    if path.exists() and path.read_text() != content:
        raise ValueError("frozen offline study differs")
    if not path.exists():
        path.write_text(content, encoding="utf-8")


def pilot():
    optimal, den, _, _ = population_certificate()
    rows = []
    for seed in PILOTS:
        for n, hist, _ in log_stages(seed, PILOT_BUDGETS):
            score, _ = score_exact(fit_from_log(hist))
            rows.append(
                {
                    "dev_seed": seed,
                    "contacts": n,
                    "regret": (optimal - score) / den,
                    "exact": int(optimal == score),
                }
            )
    write_csv(ROOT / "development.csv", rows)
    for n in PILOT_BUDGETS:
        g = [r for r in rows if r["contacts"] == n]
        print(
            n, sum(r["exact"] for r in g), np.mean([r["regret"] for r in g]), flush=True
        )


def fit():
    freeze()
    seals = []
    for seed in SEEDS:
        histograms = []
        codes = []
        grants = []
        hashes = []
        for n, hist, sha in log_stages(seed, BUDGETS):
            s, g = fit_from_log(hist)
            histograms.append(hist)
            codes.append(s)
            grants.append(g)
            hashes.append(sha)
        path = ROOT / "runs" / f"{seed}.npz"
        path.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            path,
            training_seed=seed,
            budgets=BUDGETS,
            factual_histograms=histograms,
            stream_sha256=hashes,
            sender=codes,
            receiver=grants,
        )
        seals.append(
            {
                "seed": seed,
                "contacts": n,
                "final_stream_sha256": sha,
                "checkpoints_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        print("fit", seed, flush=True)
    write_csv(ROOT / "seal.csv", seals)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def actual_mission_scores(suite, table, broken=False):
    # Evaluation reads private data only via each deployed role's own table.
    from .relay_assignment import V

    c, a, b, ca, cb, other = suite
    send, receive = table
    message = send[c, other if broken else a]
    give = receive[c, b, message]
    first_value = np.where(give, V[a], V[b])
    spare_value = np.where(give, V[b], V[a])
    spare_ok = np.where(give, cb, ca)
    return (first_value + spare_value * spare_ok).mean(axis=1)


def crossed_ci(arrays):
    rng = np.random.default_rng(55247)
    n = len(SEEDS)
    m = len(TEST_MISSIONS)
    reps = 10000
    sw = rng.multinomial(n, [1 / n] * n, size=reps) / n
    boot = {key: [] for key in arrays}
    for left in range(0, reps, 128):
        size = min(128, reps - left)
        mw = rng.multinomial(m, [1 / m] * m, size=size) / m
        for k, a in arrays.items():
            if a.shape[0] == 1:
                vals = np.einsum("bm,m->b", mw, a[0])
            else:
                blended = np.einsum("bs,sm->bm", sw[left : left + size], a)
                vals = np.einsum("bm,bm->b", mw, blended)
            boot[k].extend(vals)
    return {k: np.percentile(v, [2.5, 97.5]) for k, v in boot.items()}


def evaluate():
    from .relay_assignment import controls, mission_suite, outcomes

    freeze()
    seals = read_csv(ROOT / "seal.csv")
    if [int(r["seed"]) for r in seals] != list(SEEDS):
        raise ValueError("all ten policies must be sealed before confirmation")
    suite = mission_suite(TEST_MISSIONS, FRAMES)
    optimal, den, reference, ties = population_certificate()
    # Confirm the integer evaluator's attainable value against the earlier,
    # independently implemented floating-point conditional-loss solver.
    baselines = controls()
    if score_exact(baselines["one_bit_bayes"]) != (optimal, den):
        raise ValueError("independent population oracles disagree")
    values = {
        name: actual_mission_scores(suite, t)[None, :] for name, t in baselines.items()
    }
    values["central_forecast"] = outcomes(suite, "central_forecast")[:, 0][None, :]
    cert_rows = []
    for budget in BUDGETS:
        values[f"learned_{budget}"] = []
    values["broken_final"] = []
    for item in seals:
        seed = int(item["seed"])
        source = ROOT / "runs" / f"{seed}.npz"
        if (
            hashlib.sha256(source.read_bytes()).hexdigest()
            != item["checkpoints_sha256"]
        ):
            raise ValueError("sealed factual training archive changed")
        with np.load(source, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["budgets"], BUDGETS)
            for j, n in enumerate(BUDGETS):
                table = archive["sender"][j], archive["receiver"][j]
                hist = archive["factual_histograms"][j]
                if hist.sum() != n:
                    raise ValueError("incorrect factual sample budget")
                for fitted, saved in zip(fit_from_log(hist), table):
                    np.testing.assert_array_equal(fitted, saved)
                val, _ = score_exact(table)
                if val > optimal:
                    raise ValueError(
                        "policy exceeds the exact decentralized upper bound"
                    )
                allocated = allocation(table)
                oracle_alloc = allocation(reference)
                cert_rows.append(
                    {
                        "seed": seed,
                        "contacts": n,
                        "score_numerator": val,
                        "upper_numerator": optimal,
                        "denominator": den,
                        "regret_numerator": optimal - val,
                        "regret": (optimal - val) / den,
                        "population_score": val / den,
                        "optimal": int(val == optimal),
                        "positive_private_type_allocations_differ": int(
                            np.count_nonzero(allocated != oracle_alloc)
                        ),
                        "zero_observed_state_actions": int(
                            np.count_nonzero(hist.sum(axis=-1) == 0)
                        ),
                    }
                )
                values[f"learned_{n}"].append(actual_mission_scores(suite, table))
                if n == BUDGETS[-1]:
                    values["broken_final"].append(
                        actual_mission_scores(suite, table, True)
                    )
    values = {k: np.asarray(v) for k, v in values.items()}
    final = values[f"learned_{BUDGETS[-1]}"]
    comparisons = {
        f"final_minus_{k}": final - v
        for k, v in values.items()
        if k != f"learned_{BUDGETS[-1]}"
    }
    all_samples = {**values, **comparisons}
    cis = crossed_ci(all_samples)
    rows = []
    for k, a in all_samples.items():
        lo, hi = cis[k]
        rows.append(
            {
                "arm": k,
                "mean": a.mean(),
                "cross_low": lo,
                "cross_high": hi,
                "missions": len(TEST_MISSIONS),
                "training_seed_groups": len(a),
            }
        )
    write_csv(ROOT / "certificates.csv", cert_rows)
    write_csv(ROOT / "holdout.csv", rows)
    curve = []
    for n in BUDGETS:
        subset = [r for r in cert_rows if r["contacts"] == n]
        curve.append(
            {
                "contacts": n,
                "seeds": len(subset),
                "exact": sum(r["optimal"] for r in subset),
                "mean_population_regret": np.mean([r["regret"] for r in subset]),
                "max_population_regret": max(r["regret"] for r in subset),
                "holdout_science": values[f"learned_{n}"].mean(),
            }
        )
    write_csv(ROOT / "budget_curve.csv", curve)
    np.savez_compressed(
        ROOT / "missions.npz",
        mission_seeds=TEST_MISSIONS,
        training_seeds=SEEDS,
        **values,
    )
    metadata = {
        "population_upper_numerator": optimal,
        "denominator": den,
        "best_one_bit_score": optimal / den,
        "full_code_search_each_regime": 512,
        "globally_optimal_sender_codes_per_regime": ties,
        "optimal_final_policies": curve[-1]["exact"],
        "new_holdout_missions": len(TEST_MISSIONS),
        "contact_pairs_per_policy": FRAMES * len(TEST_MISSIONS),
        "training_contact_pairs": len(SEEDS) * BUDGETS[-1],
        "training_log_format": "lossless frequency histogram of (public context,A state,B state,actual first-slot choice,actual delivered science)",
        "holdout_sha256": hashlib.sha256(
            (ROOT / "missions.npz").read_bytes()
        ).hexdigest(),
    }
    (ROOT / "certificate.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(metadata, flush=True)


def allocation(table):
    sender, receiver = table
    result = np.zeros((2, 9, 9), bool)
    for c in range(2):
        result[c] = receiver[c, np.arange(9)[None, :], sender[c, :, None]]
    return result


def verify():
    from .relay_assignment import V, mission_suite

    protocol_path = ROOT / "protocol.json"
    if json.loads(protocol_path.read_text()) != json.loads(json.dumps(protocol())):
        raise ValueError("incorrect protocol")
    optimum, den, _, _ = population_certificate()
    metadata = json.loads((ROOT / "certificate.json").read_text())
    seal = {int(r["seed"]): r for r in read_csv(ROOT / "seal.csv")}
    if (metadata["population_upper_numerator"], metadata["denominator"]) != (
        optimum,
        den,
    ):
        raise ValueError("published upper bound differs from exhaustive enumeration")
    if (
        hashlib.sha256((ROOT / "missions.npz").read_bytes()).hexdigest()
        != metadata["holdout_sha256"]
    ):
        raise ValueError("holdout outcome archive changed")
    certificate = read_csv(ROOT / "certificates.csv")
    cert = {(int(r["seed"]), int(r["contacts"])): r for r in certificate}
    if len(cert) != len(SEEDS) * len(BUDGETS) or len(cert) != len(certificate):
        raise ValueError("expected a complete, unique seed/budget matrix")
    c, a, b, ca, cb, _ = mission_suite(TEST_MISSIONS, FRAMES)
    offered = V[a] + V[b]
    with np.load(ROOT / "missions.npz", allow_pickle=False) as missions:
        np.testing.assert_array_equal(missions["training_seeds"], SEEDS)
        np.testing.assert_array_equal(missions["mission_seeds"], TEST_MISSIONS)
        if set(TEST_MISSIONS) & set(range(690000, 692048)):
            raise ValueError("previous confirmation mission IDs overlap")
        for j, seed in enumerate(SEEDS):
            path = ROOT / "runs" / f"{seed}.npz"
            if (
                hashlib.sha256(path.read_bytes()).hexdigest()
                != seal[seed]["checkpoints_sha256"]
            ):
                raise ValueError("training archive differs from its seal")
            with np.load(path, allow_pickle=False) as saved:
                for k, (n, hist, sha) in enumerate(log_stages(seed, BUDGETS)):
                    np.testing.assert_array_equal(saved["factual_histograms"][k], hist)
                    if saved["stream_sha256"][k] != sha:
                        raise ValueError("regenerated factual log differs")
                    fitted = fit_from_log(hist)
                    np.testing.assert_array_equal(fitted[0], saved["sender"][k])
                    np.testing.assert_array_equal(fitted[1], saved["receiver"][k])
                    val, _ = score_exact(fitted)
                    row = cert[seed, n]
                    if (
                        int(row["regret_numerator"]) != optimum - val
                        or int(row["denominator"]) != den
                    ):
                        raise ValueError("regret certificate differs")
                    # Independent accounting uses expected offered science minus
                    # the value of an expired unsent product, on each exact draw.
                    give = allocation(fitted)[c, a, b]
                    lost = np.where(give, V[b] * (~cb), V[a] * (~ca))
                    np.testing.assert_array_equal(
                        (offered - lost).mean(axis=1), missions[f"learned_{n}"][j]
                    )
    print(
        f"Verified {len(cert)} fitted teams, every factual logging tuple digest, all learned holdout rows, and the integer optimum {optimum}/{den}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("pilot", "plan", "train", "evaluate", "verify")
    )
    args = parser.parse_args()
    {
        "pilot": pilot,
        "plan": freeze,
        "train": fit,
        "evaluate": evaluate,
        "verify": verify,
    }[args.stage]()


if __name__ == "__main__":
    main()
