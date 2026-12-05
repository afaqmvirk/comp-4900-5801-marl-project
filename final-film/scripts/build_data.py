"""Collect every number the final film's charts show into src/final-data.json (no hand-typed results).

Sources (research/ on branch fair-retest):
- results/proposal/study/result.json, derived.json, episodes/std64/*.csv and maps/std64.npz (main study);
- results/extension/credit/contrasts.csv (the earlier one-million-step credit study);
- results/proposal/addendum/result.json, if the addendum has been analysed;
- public/traces/*.json written by lunar.film_traces (delivered-coverage curves of the replayed missions).
Run from final-film/ with the research virtualenv:  ../research/.venv/Scripts/python.exe scripts/build_data.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT.parent / "research"
MAIN = RESEARCH / "results" / "proposal" / "study"
ADD = RESEARCH / "results" / "proposal" / "addendum"


def contrast(rows, cid):
    r = rows[cid]
    opt = lambda k: round(r[k], 6) if k in r else None
    return {"id": cid, "d": round(r["difference"], 6), "lo": round(r["low95"], 6), "hi": round(r["high95"], 6),
            "a": opt("first_mean"), "b": opt("second_mean"),
            "held": r.get("prediction_held"), "against": r.get("prediction_contradicted"),
            "higher": r.get("seeds_higher", r.get("seeds_ahead")), "seeds": r.get("seeds")}


def mean(means, setting, name, metric, scale=100):
    return round(scale * means[setting][name][metric], 3)


def behaviour():
    der = json.loads((MAIN / "derived.json").read_text())
    maps = np.load(MAIN / "maps" / "std64.npz")["maps"]
    targets = np.array([int((m != 1).sum()) - 4 for m in maps])
    files = {"relay64": ["hand-relay64"], "best64": ["hand-best64"]}
    for arm in ("F-full", "F-shared", "F-flat", "F-lander", "F-cnn"):
        files[arm] = [f"{arm}-{s}" for s in der["seeds"][arm]]
    out = {}
    for name, fs in files.items():
        table = []
        for f in fs:
            with (MAIN / "episodes" / "std64" / f"{f}.csv").open(newline="") as h:
                table.append(list(csv.DictReader(h)))
        col = lambda k: np.array([[float(r[k]) for r in rows] for rows in table])
        delivered = col("coverage") * targets[None, :]
        out[name] = {"sends": round(float(col("sends").mean()), 1),
                     "useful": round(100 * float(col("useful_send_fraction").mean()), 1),
                     "relay_share": round(100 * float(col("relay_cells").sum() / delivered.sum()), 1),
                     "overlap": round(100 * float(col("overlap").mean()), 1),
                     "coverage": round(100 * float(col("coverage").mean()), 1)}
    return out


def pilot():
    with (RESEARCH / "results" / "extension" / "credit" / "contrasts.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["contrast"] == "full_minus_shared" and r["metric"] == "coverage_auc":
                return {"d": round(100 * float(r["mean"]), 3), "lo": round(100 * float(r["low"]), 3),
                        "hi": round(100 * float(r["high"]), 3), "wins": int(r["seed_wins"]), "steps": 1_048_576}
    raise KeyError("earlier credit contrast not found")


def maps_montage(n=12):
    maps = np.load(MAIN / "maps" / "std64.npz")["maps"][:n]
    return ["".join("".join(str(int(v)) for v in row) for row in m) for m in maps]


def curves():
    index = ROOT / "public" / "traces" / "index.json"
    if not index.exists():
        return {}
    out = {}
    listing = json.loads(index.read_text())
    for item in listing["traces"] if isinstance(listing, dict) else listing:
        trace = json.loads((ROOT / "public" / "traces" / item["file"]).read_text())
        c = [0.0] + [f["coverage"] for f in trace["frames"]]
        c += [c[-1]] * (trace["horizon"] + 1 - len(c))
        out[item["id"]] = {"controller": item["controller"], "label": item["label"], "coverage": [round(x, 4) for x in c]}
    return out


def main():
    res = json.loads((MAIN / "result.json").read_text())
    rows = {r["id"]: r for r in res["contrasts"]}
    m = res["means"]
    c = lambda cid: contrast(rows, cid)
    data = {
        "std64": {n: {k: mean(m, "std64", n, k, 1 if k in ("steps", "poi_time") else 100)
                      for k in ("coverage_auc", "coverage", "complete", "steps", "overlap", "useful_send_fraction")}
                  for n in m["std64"]},
        "std32": {n: {k: mean(m, "std32", n, k, 1 if k in ("steps", "poi_time") else 100)
                      for k in ("coverage_auc", "coverage", "complete", "steps", "overlap", "useful_send_fraction")}
                  for n in m["std32"]},
        "contrasts": {cid: c(cid) for cid in rows},
        "factorial": [{"metric": f["metric"], "effect": f["effect"], "d": round(f["difference"], 3),
                       "lo": round(f["low95"], 3), "hi": round(f["high95"], 3)} for f in res["factorial"]],
        "generalization": ["dense64", "sparse64", "grid48", "grid80", "team2", "team4", "team5"],
        "validation_curves": res["validation_curves"],
        "behaviour": behaviour(),
        "pilot": pilot(),
        "maps": maps_montage(),
        "curves": curves(),
        "predictions": {"checked": sum(r["predicted_sign"] is not None for r in res["contrasts"]),
                        "held": sum(bool(r["prediction_held"]) for r in res["contrasts"]),
                        "contradicted": sum(bool(r["prediction_contradicted"]) for r in res["contrasts"])},
    }
    if (ADD / "result.json").exists():
        a = json.loads((ADD / "result.json").read_text())
        arows = {r["id"]: r for r in a["contrasts"]}
        data["addendum"] = {"selection": a["selection"], "contrasts": {cid: contrast(arows, cid) for cid in arows},
                            "means": {s: {n: {k: round((1 if k == "steps" else 100) * v, 3) for k, v in x.items()
                                              if k != "seed_sd_area"} for n, x in names.items()}
                                      for s, names in a["means"].items()},
                            "validation_curves": a["validation_curves"]}
    (ROOT / "src" / "final-data.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print("wrote src/final-data.json:", ", ".join(k for k in data), f"({len(data['curves'])} curves)")


if __name__ == "__main__":
    main()
