"""Checks 1, 3 and parts of 7: point estimates, factorial, means, curves, labels, markdown."""
import csv
import re
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import D, FACT_FNS, P, R, RES, S, matrix, pair, scale, sha_norm  # noqa: E402

TOL = 0.01
problems = []


def flag(msg):
    problems.append(msg)
    print("MISMATCH:", msg)


# ------------------------------------------------------------------ protocol vs result.json definitions
pc, rc = P["contrasts"], RES["contrasts"]
print("contrasts in protocol:", len(pc), "in result.json:", len(rc))
if [c["id"] for c in pc] != [c["id"] for c in rc]:
    flag("contrast id list/order differs between protocol and result.json")
for c in pc:
    r = next((x for x in rc if x["id"] == c["id"]), None)
    if r is None:
        flag(f"{c['id']} missing from result.json")
        continue
    for k in ("setting", "first", "second", "metric", "predicted_sign", "note"):
        if c[k] != r[k]:
            flag(f"{c['id']} field {k}: protocol={c[k]!r} result={r[k]!r}")

# ------------------------------------------------------------------ check 1: contrast point estimates
mine = {}
worst = 0.0
for c in pc:
    a, b, la, lb = pair(c)
    sc = scale(c["metric"])
    d = sc * (a.mean() - b.mean())
    fm, sm = sc * a.mean(), sc * b.mean()
    ahead = int((a.mean(1) > b.mean()).sum()) if la else None
    mine[c["id"]] = dict(difference=d, first_mean=fm, second_mean=sm, seeds_ahead=ahead, seeds=len(a), n=a.shape[1])
    r = next(x for x in rc if x["id"] == c["id"])
    for k, v in (("difference", d), ("first_mean", fm), ("second_mean", sm)):
        worst = max(worst, abs(v - r[k]))
        if abs(v - r[k]) > TOL:
            flag(f"{c['id']} {k}: mine={v:.4f} result.json={r[k]:.4f}")
    if r["seeds_ahead"] != (ahead if la else None) or r["seeds"] != len(a):
        flag(f"{c['id']} seeds_ahead/seeds: mine={ahead}/{len(a)} result.json={r['seeds_ahead']}/{r['seeds']}")
print(f"contrast point estimates: max |mine - result.json| over difference/first_mean/second_mean = {worst:.2e}")
print("maps used per contrast:", sorted({(c['id'].split('-')[0], v['n']) for c, v in zip(pc, mine.values())}))

# ------------------------------------------------------------------ check 1: factorial
fact = P["factorial"]
fworst = 0.0
fmine = []
for metric in fact["metrics"]:
    order = [matrix(fact["arms"][k], fact["setting"], metric)[0] for k in ("full", "difference", "shaping", "shared")]
    n = min(x.shape[1] for x in order)
    sc = 1.0 if metric == "steps" else 100.0
    for name, fn in FACT_FNS.items():
        v = sc * fn(*[x[:, :n].mean() for x in order])
        fmine.append((metric, name, v))
        r = next((x for x in RES["factorial"] if x["metric"] == metric and x["effect"] == name), None)
        if r is None:
            flag(f"factorial {metric}/{name} missing")
            continue
        fworst = max(fworst, abs(v - r["difference"]))
        if abs(v - r["difference"]) > TOL:
            flag(f"factorial {metric}/{name}: mine={v:.4f} result.json={r['difference']:.4f}")
print(f"factorial: {len(fmine)} effects, max |mine - result.json| = {fworst:.2e}")
if len(RES["factorial"]) != len(fmine):
    flag(f"factorial count {len(RES['factorial'])} != {len(fmine)}")

# ------------------------------------------------------------------ means per setting
mworst = 0.0
for setting in P["settings"]:
    names = [f"hand:{h}" for h, x in P["hands"].items() if setting in x["settings"]]
    names += [a for a, x in P["arms"].items() if setting in x["settings"]]
    if sorted(names) != sorted(RES["means"].get(setting, {})):
        flag(f"means[{setting}] controllers {sorted(RES['means'].get(setting, {}))} != {sorted(names)}")
    for nm in names:
        got = RES["means"][setting][nm]
        for m in ("coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap", "useful_send_fraction",
                  "relay_cells", "sends"):
            v = matrix(nm, setting, m)[0].mean()
            mworst = max(mworst, abs(v - got[m]) * scale(m))
            if abs(v - got[m]) * scale(m) > TOL:
                flag(f"means {setting}/{nm}/{m}: mine={v} result={got[m]}")
        if not nm.startswith("hand:"):
            sd = 100 * matrix(nm, setting, "coverage_auc")[0].mean(1).std()
            if abs(sd - got["seed_sd_area"]) > TOL:
                flag(f"seed_sd_area {setting}/{nm}: mine={sd} result={got['seed_sd_area']}")
print(f"means: max scaled |mine - result.json| = {mworst:.2e}")

# ------------------------------------------------------------------ validation curves
cworst = 0.0
for arm in P["arms"]:
    finals = []
    for s in D["seeds"][arm]:
        with (S / "runs" / arm / str(s) / "validation.csv").open(newline="") as f:
            finals.append([float(x["coverage_auc"]) for x in csv.DictReader(f)])
    L = min(len(x) for x in finals)
    if len({len(x) for x in finals}) != 1:
        print(f"  note: {arm} validation lengths differ: {[len(x) for x in finals]}")
    arr = 100 * np.array([x[:L] for x in finals])
    mu, sd = arr.mean(0).round(2), arr.std(0).round(2)
    got = RES["validation_curves"][arm]
    cworst = max(cworst, np.abs(mu - got["mean"]).max(), np.abs(sd - got["sd"]).max())
    if len(got["mean"]) != L or np.abs(mu - got["mean"]).max() > TOL or np.abs(sd - got["sd"]).max() > TOL:
        flag(f"validation curve {arm} differs")
print(f"validation curves: max |mine - result.json| = {cworst:.3f}")

# ------------------------------------------------------------------ check 3: labels
counts = {"held": 0, "contradicted": 0, "not shown": 0}
for r in rc:
    pred = r["predicted_sign"]
    lo, hi = r["low95"], r["high95"]
    if pred is None:
        if r["prediction_held"] is not None or r["prediction_contradicted"] is not None:
            flag(f"{r['id']} has a label but no prediction")
        continue
    held = lo > 0 if pred > 0 else hi < 0
    contra = hi < 0 if pred > 0 else lo > 0
    if held != r["prediction_held"] or contra != r["prediction_contradicted"]:
        flag(f"{r['id']} label: rule gives held={held} contra={contra}; result.json {r['prediction_held']}/{r['prediction_contradicted']}")
    counts["held" if held else "contradicted" if contra else "not shown"] += 1
    if not (lo <= r["difference"] <= hi):
        print(f"  note: {r['id']} point estimate outside its interval")
print("labels from result.json intervals:", counts, "total", sum(counts.values()))
closest = sorted((min(abs(r["low95"]), abs(r["high95"])), r["id"], r["low95"], r["high95"]) for r in rc
                 if r["predicted_sign"] is not None)[:5]
print("predicted contrasts with an interval end closest to 0:", closest)

# ------------------------------------------------------------------ markdown
md = (R / "PROPOSAL_STUDY_RESULT.md").read_text(encoding="utf-8")
m = re.search(r"\*\*Proposal predictions:\*\* (\d+) checked, (\d+) held, (\d+) contradicted, (\d+) not shown", md)
hdr = tuple(int(x) for x in m.groups())
print("markdown header counts:", hdr)
if hdr != (sum(counts.values()), counts["held"], counts["contradicted"], counts["not shown"]):
    flag(f"markdown header {hdr} != {counts}")

row_re = re.compile(r"^\| (\S+) \| (.+?) − (.+?) \| (\w+) \| ([+-][\d.]+) \| \[([+-][\d.]+), ([+-][\d.]+)\] \| "
                    r"(\d+/\d+)? ?\| ([+−]?) ?\| ?(.*?) ?\|$")
seen = set()
for line in md.splitlines():
    mm = row_re.match(line)
    if not mm:
        continue
    cid, first, second, metric, d, lo, hi, ahead, pred, verdict = mm.groups()
    seen.add(cid)
    c = next(x for x in pc if x["id"] == cid)
    r = next(x for x in rc if x["id"] == cid)
    me = mine[cid]
    if (first, second, metric) != (c["first"], c["second"], c["metric"]):
        flag(f"markdown {cid} comparison {first} - {second} {metric} != protocol")
    if abs(float(d) - me["difference"]) > TOL:
        flag(f"markdown {cid} difference {d} vs mine {me['difference']:.4f}")
    if abs(float(lo) - r["low95"]) > TOL or abs(float(hi) - r["high95"]) > TOL:
        flag(f"markdown {cid} interval [{lo},{hi}] vs result.json [{r['low95']:.4f},{r['high95']:.4f}]")
    exp_ahead = f"{me['seeds_ahead']}/{me['seeds']}" if me["seeds_ahead"] is not None else None
    if (ahead or None) != exp_ahead:
        flag(f"markdown {cid} seeds ahead {ahead} vs mine {exp_ahead}")
    exp_pred = {1: "+", -1: "−", None: ""}[c["predicted_sign"]]
    if pred != exp_pred:
        flag(f"markdown {cid} predicted {pred!r} vs protocol {exp_pred!r}")
    if c["predicted_sign"] is None:
        exp_v = ""
    else:
        p_ = c["predicted_sign"]
        held = r["low95"] > 0 if p_ > 0 else r["high95"] < 0
        con = r["high95"] < 0 if p_ > 0 else r["low95"] > 0
        exp_v = "held" if held else ("**contradicted**" if con else "not shown")
    if verdict.strip() != exp_v:
        flag(f"markdown {cid} verdict {verdict!r} vs rule {exp_v!r}")
missing = [c["id"] for c in pc if c["id"] not in seen]
print(f"markdown contrast rows parsed: {len(seen)}; missing: {missing}")

fact_re = re.compile(r"^\| (coverage_auc|complete|steps|overlap) \| (difference main effect|shaping main effect|interaction) \| "
                     r"([+-][\d.]+) \| \[([+-][\d.]+), ([+-][\d.]+)\] \|$")
nf = 0
for line in md.splitlines():
    mm = fact_re.match(line)
    if not mm:
        continue
    nf += 1
    metric, eff, d, lo, hi = mm.groups()
    v = next(x[2] for x in fmine if x[0] == metric and x[1] == eff)
    r = next(x for x in RES["factorial"] if x["metric"] == metric and x["effect"] == eff)
    if abs(float(d) - v) > TOL or abs(float(lo) - r["low95"]) > TOL or abs(float(hi) - r["high95"]) > TOL:
        flag(f"markdown factorial {metric}/{eff}: {d} [{lo},{hi}] vs mine {v:.4f} / result [{r['low95']:.3f},{r['high95']:.3f}]")
print("markdown factorial rows parsed:", nf)

# means tables in markdown
cur = None
nmeans = 0
for line in md.splitlines():
    h = re.match(r"^\*\*(\w+)\*\*$", line)
    if h and h.group(1) in P["settings"]:
        cur = h.group(1)
        continue
    if cur and line.startswith("| ") and not line.startswith("| Controller") and not line.startswith("|---"):
        cells = [x.strip() for x in line.strip("|").split("|")]
        nm = cells[0]
        if nm not in RES["means"][cur]:
            continue
        mat = {k: matrix(nm, cur, k)[0] for k in ("coverage_auc", "coverage", "complete", "steps", "poi_time", "overlap",
                                                   "useful_send_fraction")}
        exp = [f"{100 * mat['coverage_auc'].mean():.2f}", f"{100 * mat['coverage'].mean():.2f}",
               f"{100 * mat['complete'].mean():.1f}", f"{mat['steps'].mean():.0f}", f"{mat['poi_time'].mean():.0f}",
               f"{100 * mat['overlap'].mean():.1f}", f"{100 * mat['useful_send_fraction'].mean():.1f}",
               (f"{100 * mat['coverage_auc'].mean(1).std():.2f}" if not nm.startswith("hand:") else "")]
        nmeans += 1
        for col, (g, e) in enumerate(zip(cells[1:], exp)):
            if g != e and (not g or not e or abs(float(g) - float(e)) > TOL):
                flag(f"markdown means {cur}/{nm} col {col}: md={g} mine={e}")
    if line.startswith("## 7"):
        cur = None
print("markdown means rows parsed:", nmeans)

# validation-curve table (section 7 only)
ncurves = 0
for line in md.split("## 7.", 1)[1].splitlines():
    mm = re.match(r"^\| ([SF]-\w+) \| (.+) \|$", line)
    if mm and mm.group(1) in RES["validation_curves"]:
        ncurves += 1
        c = RES["validation_curves"][mm.group(1)]
        exp = ", ".join(f"{a:.1f}±{b:.1f}" for a, b in zip(c["mean"][::2], c["sd"][::2]))
        if exp != mm.group(2):
            flag(f"markdown curve {mm.group(1)} differs")
print("markdown curve rows parsed:", ncurves)

# result.json hashes of protocol/derived
print("result.json protocol_sha256 matches:", RES["protocol_sha256"] == sha_norm(S / "protocol.json"),
      "derived_sha256 matches:", RES["derived_sha256"] == sha_norm(S / "derived.json"))

# M1-overlap exact bounds
r = next(x for x in rc if x["id"] == "M1-overlap")
print("M1-overlap exact:", r["difference"], r["low95"], r["high95"])
print("\nTOTAL MISMATCHES:", len(problems))
