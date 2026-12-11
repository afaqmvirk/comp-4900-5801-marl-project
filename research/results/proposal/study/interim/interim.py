"""Interim look at the proposal study: the frozen analysis restricted to contrasts with no F-cnn arm.

Run from research/. Reuses lunar.proposal_study's own table/bootstrap/summarize, writes nothing under results/.
Intervals differ slightly from the final ones because the bootstrap stream is consumed in a different order.
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np  # noqa: E402

from lunar import proposal_study as ps  # noqa: E402

ps.verify()
p = ps.plan()
rng = np.random.default_rng(ps.derived()["draw_seed"])
rows, skipped = [], []
for ct in p["contrasts"]:
    if "F-cnn" in ct["first"] + ct["second"]:
        skipped.append(ct["id"])
        continue
    a, b = ps.table(ct["setting"], ct["first"], ct["metric"]), ps.table(ct["setting"], ct["second"], ct["metric"])
    n = min(a.shape[1], b.shape[1])
    a, b = a[:, :n], b[:, :n]
    scale = 1 if ct["metric"] in ("steps", "poi_time", "relay_cells", "sends") else 100
    r = ps.summarize(a.mean() - b.mean(), ps.bootstrap(lambda x, y: x - y, [a, b], rng, p["bootstrap"]),
                     ct["predicted_sign"], scale)
    r.update(first_mean=scale * a.mean(), second_mean=scale * b.mean(), seeds=len(a),
             seeds_ahead=int((a.mean(1) > b.mean()).sum()) if len(a) > 1 else None)
    rows.append({**ct, **r})
fact = p["factorial"]
fr = []
for metric in fact["metrics"]:
    arr = {k: ps.table(fact["setting"], v, metric) for k, v in fact["arms"].items()}
    scale = 1 if metric == "steps" else 100
    effects = {"difference": lambda f, d, s, h: ((f + d) - (s + h)) / 2,
               "shaping": lambda f, d, s, h: ((f + s) - (d + h)) / 2,
               "interaction": lambda f, d, s, h: (f - d) - (s - h)}
    order = [arr["full"], arr["difference"], arr["shaping"], arr["shared"]]
    for name, fn in effects.items():
        point = fn(*[x.mean() for x in order])
        fr.append({"metric": metric, "effect": name, **ps.summarize(point, ps.bootstrap(fn, order, rng, p["bootstrap"]),
                                                                    None, scale)})
means = {}
for setting in p["settings"]:
    names = [f"hand:{h}" for h, x in p["hands"].items() if setting in x["settings"]]
    names += [a for a, x in p["arms"].items() if setting in x["settings"] and a != "F-cnn"]
    means[setting] = {}
    for n in names:
        m = {k: float(ps.table(setting, n, k).mean()) for k in ("coverage_auc", "coverage", "complete", "steps",
                                                                 "poi_time", "overlap", "useful_send_fraction")}
        if not n.startswith("hand:"):
            m["seed_sd_area"] = float(100 * ps.table(setting, n, "coverage_auc").mean(1).std())
        means[setting][n] = m
out = os.environ.get("INTERIM_OUT", "interim.json")
with open(out, "w") as f:
    json.dump({"contrasts": rows, "factorial": fr, "means": means, "skipped": skipped}, f, indent=1)
for r in rows:
    flag = "" if r["predicted_sign"] is None else (
        "HELD" if r["prediction_held"] else ("CONTRADICTED" if r["prediction_contradicted"] else "not shown"))
    print(f"{r['id']:26} {r['first']:13}-{r['second']:15} {r['metric']:20} {r['difference']:+8.2f} "
          f"[{r['low95']:+.2f},{r['high95']:+.2f}] ({r['first_mean']:.1f} vs {r['second_mean']:.1f}) {flag}")
for r in fr:
    print(f"FACT {r['metric']:13} {r['effect']:12} {r['difference']:+8.2f} [{r['low95']:+.2f},{r['high95']:+.2f}]")
for setting, names in means.items():
    print(f"== {setting}")
    for n, m in names.items():
        print(f"   {n:14} area {100 * m['coverage_auc']:6.2f} cov {100 * m['coverage']:6.2f} "
              f"done {100 * m['complete']:5.1f} steps {m['steps']:5.0f} poi {m['poi_time']:5.0f} "
              f"overlap {100 * m['overlap']:5.1f} useful {100 * m['useful_send_fraction']:5.1f} "
              f"sd {m.get('seed_sd_area', float('nan')):.2f}")
print("skipped (need F-cnn):", ", ".join(skipped))
