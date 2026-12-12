"""Check 6 (DIAGNOSTIC, outside the frozen analysis): why does no learned team finish a 1,024-tick test map?

Part A, all 2,560 learned test missions (CSV only). The simulator's `seen` is the share of target cells inside some
rover's own sensor cone at some tick; every delivered cell was sensed by someone, so per map
  never seen = 1 - seen,   seen but not delivered = seen - coverage   (both as shares of target cells).
Part B, per-tick traces on 12 test maps (8 random + the 4 lowest-coverage for H-full) for H-full 4177805,
H-shared 8844267 and the best hand rule, with the test draw: coverage and seen over time, the cells never seen,
where they are, and how many reachable rover poses could have seen them (line of sight re-implemented in Python
and checked against the simulator's own visibility cones).
"""
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import A2, DER, MAIN, PROTO, ROOT, Log, matrix  # noqa: E402

os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
log = Log("check6_diagnostic")
log("DIAGNOSTIC - not part of the frozen protocol or its analysis.\n")
FREE, HAZARD, POI, LANDER = range(4)
DX, DY = (0, 1, 0, -1), (-1, 0, 1, 0)
MAPS = np.load(A2 / "maps/std64.npz")["maps"]
SIDE = MAPS.shape[1]


def target_mask(m):
    flat = m.reshape(-1)
    lander = int(np.flatnonzero(flat == LANDER)[0])
    t = flat != HAZARD
    t[lander] = False
    for s in (-SIDE, SIDE, 1):  # team of 3: north, south, east of the lander
        t[lander + s] = False
    return t, lander


T = np.array([target_mask(m)[0].sum() for m in MAPS])

# ---------------------------------------------------------------------------------------------------- Part A
log("Part A - all test missions, from the episode CSVs (cells summed over maps and seeds)")
log(f"{'controller':22} {'ticks':>5} {'missions':>8} {'missing %':>9} {'never seen %':>12} {'seen, undelivered %':>19} "
    f"{'never-seen share of missing':>27} {'missions with 0 undelivered seen':>33}")
specs = [("std64long", "H-full", 1024), ("std64long", "H-shared", 1024), ("std64long", "hand:best64", 1024),
         ("std64long", "hand:relay64", 1024), ("std64", "L-full", 512), ("std64", "L-shared", 512)]
for setting, ref, hz in specs:
    cov, seen = matrix(setting, ref, "coverage"), matrix(setting, ref, "seen")
    missing = np.rint((1 - cov) * T).astype(int)
    unseen = np.rint((1 - seen) * T).astype(int)
    held = missing - unseen
    log(f"{ref:22} {hz:5} {cov.size:8} {100 * missing.sum() / (T.sum() * len(cov)):9.2f} "
        f"{100 * unseen.sum() / (T.sum() * len(cov)):12.2f} {100 * held.sum() / (T.sum() * len(cov)):19.3f} "
        f"{100 * unseen.sum() / max(missing.sum(), 1):26.1f}% {int((held == 0).sum()):>15} of {held.size}")
    if ref == "H-full":
        h_full_cov = cov
for arm in ("F-full", "F-shared"):
    cov = matrix("std64", f"main:{arm}", "coverage")
    seen = matrix("std64", f"main:{arm}", "seen")
    log(f"{'main:' + arm:22} {512:5} {cov.size:8} {100 * (1 - cov).mean():9.2f} {100 * (1 - seen).mean():12.2f} "
        f"{100 * (seen - cov).mean():19.3f}   (unweighted means)")
for ref in ("H-full", "H-shared"):
    cov, seen = matrix("std64long", ref, "coverage"), matrix("std64long", ref, "seen")
    miss = np.rint((1 - cov) * T)
    held = np.rint((seen - cov) * T)
    log(f"  {ref}: missing target cells per mission median {np.median(miss):.0f} (10-90%: {np.percentile(miss, 10):.0f}-"
        f"{np.percentile(miss, 90):.0f}); seen-but-undelivered per mission median {np.median(held):.0f}, max {held.max():.0f}")

# ---------------------------------------------------------------------------------------------------- Part B
import torch  # noqa: E402

torch.set_num_threads(1)
from lunar.advised import AdvisedEnv, load  # noqa: E402
from lunar.env_coord import CoordBatchEnv  # noqa: E402
from lunar.evaluate import uniforms_for  # noqa: E402
from lunar.hand_coord import params  # noqa: E402
import json  # noqa: E402

rng = np.random.default_rng(6102026)
worst = [int(x) for x in np.argsort(h_full_cov.mean(0))[:4]]
pool = [m for m in range(256) if m not in worst]
ids = sorted(int(x) for x in rng.choice(pool, 8, replace=False)) + worst
log(f"\nPart B - traces on test maps {ids} (last 4 = lowest H-full coverage), 1024 ticks, test draw {DER['draw_seed']}")
KW = dict(team_size=3, peer=True, auto_send=False, blackout=False)
H = 1024


def cone_from_reactive(obs, pos, heading):
    """visible cells (flat indices) of one rover from its 80-d reactive vector."""
    x, y, h = pos % SIDE, pos // SIDE, heading
    r = (h + 1) % 4
    cells, k = [], 0
    for f in range(5):
        for l in range(-f, f + 1):
            if obs[3 * k] == 1:
                cells.append((y + DY[h] * f + DY[r] * l) * SIDE + (x + DX[h] * f + DX[r] * l))
            k += 1
    return cells


def los(terr, frm, to):
    """Python transcription of Sim::line_of_sight (native/sim.cpp)."""
    dx, dy = to % SIDE - frm % SIDE, to // SIDE - frm // SIDE
    nx, ny = abs(dx), abs(dy)
    sx, sy = (dx > 0) - (dx < 0), ((dy > 0) - (dy < 0)) * SIDE
    c, cx, cy = frm, ny, nx
    while c != to:
        if cx == cy:
            if terr[c + sx] == HAZARD or terr[c + sy] == HAZARD:
                return False
            c += sx + sy
            cx += 2 * ny
            cy += 2 * nx
        elif cx < cy:
            c += sx
            cx += 2 * ny
        else:
            c += sy
            cy += 2 * nx
        if c != to and terr[c] == HAZARD:
            return False
    return True


def cone_py(terr, pos, h):
    x, y, r = pos % SIDE, pos // SIDE, (h + 1) % 4
    out = []
    for f in range(5):
        for l in range(-f, f + 1):
            cx, cy = x + DX[h] * f + DX[r] * l, y + DY[h] * f + DY[r] * l
            if 0 <= cx < SIDE and 0 <= cy < SIDE and los(terr, pos, cy * SIDE + cx):
                out.append(cy * SIDE + cx)
    return out


def trace(kind, ids, arm=None, seed=None):
    maps = MAPS[ids]
    n = len(ids)
    if kind == "learned":
        policy, _ = load(A2 / "runs" / arm / str(seed) / "best.pt")
        env = AdvisedEnv(n, horizon=H, **KW)
        draws = uniforms_for(DER["draw_seed"], ids, H, 3)
    else:
        spec = PROTO["hands"]["best64"]["spec"]
        prm = params(json.loads((ROOT / spec).read_text())["winner"])
        env = CoordBatchEnv(n, horizon=H, **KW)
    seen = np.zeros((n, SIDE * SIDE), bool)
    first_seen = np.full((n, SIDE * SIDE), -1)
    cov = np.zeros((H + 1, n))
    seen_frac = np.zeros((H + 1, n))
    poses, acts = [], []
    with env:
        env.reset(maps)

        def record(t):
            obs, st = env.reactive(), env.state()
            for lane in range(n):
                for i in range(3):
                    p, h = int(st["pos"][lane, i]), int(st["heading"][lane, i])
                    poses.append((lane, p, h, t, tuple(cone_from_reactive(obs[lane, i], p, h))))
                    for c in poses[-1][4]:
                        if not seen[lane, c]:
                            seen[lane, c] = True
                            first_seen[lane, c] = t
            met = env.metrics()
            cov[t], seen_frac[t] = met["coverage"], met["seen"]
            return met

        record(0)
        done = np.zeros(n, bool)
        for t in range(1, H + 1):
            if kind == "learned":
                local, mask = env.local()
                a = policy.act(local, mask, uniforms=draws[t - 1])
            else:
                a = env.coord(prm)
            acts.append(a.copy())
            _, done = env.step(a)
            met = record(t)
            if done.all():
                cov[t + 1:], seen_frac[t + 1:] = cov[t], seen_frac[t]
                break
    return dict(seen=seen, first=first_seen, cov=cov, seen_frac=seen_frac, poses=poses, acts=np.array(acts), final=met)


t0 = time.time()
runs = {"H-full 4177805": trace("learned", ids, "H-full", 4177805),
        "H-shared 8844267": trace("learned", ids, "H-shared", 8844267),
        "best64": trace("hand", ids)}
log(f"traces took {time.time() - t0:.0f} s")

# validate the traces against the CSVs and the simulator's own seen metric
from common import read_rows  # noqa: E402
csvs = {"H-full 4177805": "H-full-4177805", "H-shared 8844267": "H-shared-8844267", "best64": "hand-best64"}
for name, r in runs.items():
    rows = {int(x["map"]): x for x in read_rows(A2 / "episodes/std64long" / f"{csvs[name]}.csv")}
    same = all(float(rows[m][k]) == float(r["final"][k][j]) for j, m in enumerate(ids)
               for k in ("coverage", "seen", "coverage_auc", "steps", "overlap"))
    log.check(same, f"{name}: traced missions end exactly as in the test CSV (coverage, seen, area, ticks, overlap)")
    recon = [(r["seen"][j] & target_mask(MAPS[m])[0]).sum() / T[m] for j, m in enumerate(ids)]
    log.check(np.allclose(recon, r["final"]["seen"], rtol=0, atol=1e-12),
              f"{name}: per-cell seen sets rebuilt from the visibility cones reproduce the simulator's seen metric")

# validate the Python line of sight against the simulator's cones
checked, bad = 0, 0
cache = {}
for name, r in runs.items():
    for lane, p, h, t, cells in r["poses"][::7]:
        key = (ids[lane], p, h)
        if key not in cache:
            cache[key] = tuple(cone_py(MAPS[ids[lane]].reshape(-1), p, h))
        checked += 1
        bad += sorted(cache[key]) != sorted(cells)
log.check(bad == 0, f"Python line of sight reproduces the simulator's visibility cone at {checked} sampled poses")

# coverage over time
log(f"\n{'map':>4} | " + " | ".join(f"{n:^40}" for n in runs))
log(f"{'':>4} | " + " | ".join(f"{'cov@256/512/768/1024':>22} {'seen@1024':>9} {'lastnew':>7}" for _ in runs))
summary = {n: [] for n in runs}
for j, m in enumerate(ids):
    parts = []
    for name, r in runs.items():
        c, s = r["cov"][:, j], r["seen_frac"][:, j]
        last_new = int(np.max(np.flatnonzero(np.diff(s) > 0)) + 1) if (np.diff(s) > 0).any() else 0
        last_del = int(np.max(np.flatnonzero(np.diff(c) > 0)) + 1) if (np.diff(c) > 0).any() else 0
        summary[name].append((c[256], c[512], c[768], c[1024], s[1024], last_new, last_del,
                              (s[1024] - s[768]) * T[m], (s[1024] - s[512]) * T[m]))
        parts.append(f"{100 * c[256]:5.1f}/{100 * c[512]:5.1f}/{100 * c[768]:5.1f}/{100 * c[1024]:5.1f} "
                     f"{100 * s[1024]:9.2f} {last_new:7d}")
    log(f"{m:4} | " + " | ".join(parts))
log("")
for name, rows in summary.items():
    a = np.array(rows)
    log(f"{name:17}: mean coverage at 256/512/768/1024 ticks {100 * a[:, 0].mean():.1f}/{100 * a[:, 1].mean():.1f}/"
        f"{100 * a[:, 2].mean():.1f}/{100 * a[:, 3].mean():.2f}%; new target cells first seen in ticks 769-1024: "
        f"median {np.median(a[:, 7]):.0f} per map (513-1024: {np.median(a[:, 8]):.0f}); last new cell seen at tick "
        f"median {np.median(a[:, 5]):.0f}; last delivery at tick median {np.median(a[:, 6]):.0f}")

# what the never-seen cells are
log("\nNever-seen target cells at tick 1024 (learned), against all target cells of the same maps:")
vis_all, feats = {}, {}
t_vis, n_poses = time.time(), 0
for j, m in enumerate(ids):
    terr = MAPS[m].reshape(-1)
    tgt, lander = target_mask(MAPS[m])
    # reachable rover cells: flood fill from the start cells through non-hazard, non-lander cells
    reach = np.zeros(SIDE * SIDE, bool)
    q = deque(lander + s for s in (-SIDE, SIDE, 1))
    for c in q:
        reach[c] = True
    while q:
        c = q.popleft()
        x, y = c % SIDE, c // SIDE
        for h in range(4):
            nx, ny = x + DX[h], y + DY[h]
            if 0 <= nx < SIDE and 0 <= ny < SIDE:
                d = ny * SIDE + nx
                if not reach[d] and terr[d] != HAZARD and terr[d] != LANDER:
                    reach[d] = True
                    q.append(d)
    vis = np.zeros(SIDE * SIDE, int)
    for p in np.flatnonzero(reach):
        for h in range(4):
            n_poses += 1
            for c in cone_py(terr, int(p), h):
                vis[c] += 1
    vis_all[m] = vis
    grid = terr.reshape(SIDE, SIDE) == HAZARD
    pad = np.pad(grid, 1, constant_values=False)
    nbr = sum(np.roll(np.roll(pad, a, 0), b, 1)[1:-1, 1:-1] for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0))
    xs, ys = np.arange(SIDE * SIDE) % SIDE, np.arange(SIDE * SIDE) // SIDE
    border = (xs == 0) | (ys == 0) | (xs == SIDE - 1) | (ys == SIDE - 1)
    dist = np.abs(xs - lander % SIDE) + np.abs(ys - lander // SIDE)
    feats[m] = dict(tgt=tgt, vis=vis, nbr=nbr.reshape(-1), border=border, dist=dist, reach=reach)
log(f"visibility counted over {n_poses} reachable rover poses (cell x heading) on {len(ids)} maps in "
    f"{time.time() - t_vis:.0f} s; reachable cells per map: { {m: int(feats[m]['reach'].sum()) for m in ids} }")
log(f"target cells visible from no reachable pose (cannot ever be seen): "
    f"{ {m: int((feats[m]['tgt'] & (vis_all[m] == 0)).sum()) for m in ids} }")
for name in ("H-full 4177805", "H-shared 8844267", "best64"):
    r = runs[name]
    rows = []
    for j, m in enumerate(ids):
        f = feats[m]
        miss = f["tgt"] & ~r["seen"][j]
        rows.append((miss.sum(), f["tgt"].sum(), f["vis"][miss], f["vis"][f["tgt"]], f["nbr"][miss], f["nbr"][f["tgt"]],
                     f["border"][miss], f["border"][f["tgt"]], f["dist"][miss], f["dist"][f["tgt"]],
                     (miss & runs["best64"]["seen"][j]).sum()))
    nm = sum(x[0] for x in rows)
    if nm == 0:
        log(f"{name}: no never-seen target cells on these maps")
        continue
    cat = lambda k: np.concatenate([x[k] for x in rows])  # noqa: E731
    log(f"{name}: {nm} never-seen target cells over {len(ids)} maps ({100 * nm / sum(x[1] for x in rows):.2f}% of targets); "
        f"seen by the best hand rule on the same map: {sum(x[10] for x in rows)} of {nm}")
    log(f"    poses that can see the cell (median; share with <= 8 poses): missing {np.median(cat(2)):.0f} "
        f"({100 * (cat(2) <= 8).mean():.0f}%) vs all targets {np.median(cat(3)):.0f} ({100 * (cat(3) <= 8).mean():.0f}%)")
    log(f"    hazard neighbours (mean of 8): missing {cat(4).mean():.2f} vs all {cat(5).mean():.2f}; on the map border: "
        f"missing {100 * cat(6).mean():.0f}% vs all {100 * cat(7).mean():.0f}%; Manhattan distance to lander (median): "
        f"missing {np.median(cat(8)):.0f} vs all {np.median(cat(9)):.0f}")

# what the rovers do late in the mission
log("\nRover behaviour in ticks 769-1024 (learned) and overall:")
names = ("turn left", "turn right", "forward", "send")
for name in ("H-full 4177805", "H-shared 8844267"):
    a = runs[name]["acts"]
    late = a[768:]
    share = [100 * (late == k).mean() for k in range(4)]
    early = [100 * (a[:256] == k).mean() for k in range(4)]
    cells = {}
    for lane, p, h, t, _ in runs[name]["poses"]:
        if t > 768:
            cells.setdefault(lane, set()).add(p)
    log(f"{name}: late actions " + ", ".join(f"{n} {s:.0f}%" for n, s in zip(names, share)) +
        "; first 256 ticks " + ", ".join(f"{n} {s:.0f}%" for n, s in zip(names, early)) +
        f"; distinct cells occupied by the team in ticks 769-1024: median {np.median([len(v) for v in cells.values()]):.0f}")
log.save()
