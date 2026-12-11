"""Check 1: provenance of the freeze, the beacon, the derived seeds and the copied maps.

Independent of lunar.* except for running the study's own `verify` subcommand as a subprocess.
Network: fetches the drand round and chain info from two relays (saved under audit/drand/).
"""
import datetime as dt
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import A3, AUDIT, DER, FREEZE, MAIN, MAIN_DER, PROTO, REPO, ROOT, Log, git, sha_norm, sha_raw  # noqa: E402

log = Log("check1_provenance")
PPATH = "research/results/proposal/addendum3/protocol.json"

# 1a. the study's own verify and an independent re-hash ----------------------------------------------------------
r = subprocess.run([str(ROOT / ".venv/Scripts/python.exe"), "-m", "lunar.addendum3_study", "verify"], cwd=ROOT,
                   capture_output=True, text=True)
log.check(r.returncode == 0 and "frozen inputs verified" in r.stdout, "addendum3_study verify passes",
          (r.stdout + r.stderr).strip())
bad = [f for f, h in {**PROTO["code_sha256"], **PROTO["input_sha256"]}.items() if sha_norm(ROOT / f) != h]
log.check(not bad, f"independent re-hash of {len(PROTO['code_sha256'])} code files and "
                   f"{len(PROTO['input_sha256'])} inputs matches protocol.json", f"mismatches: {bad}")

# 1b. the freeze commit ------------------------------------------------------------------------------------------
at_freeze = git("show", f"{FREEZE}:{PPATH}", text=False)
work = (A3 / "protocol.json").read_bytes()
log.check(work.replace(b"\r\n", b"\n") == at_freeze.replace(b"\r\n", b"\n") and json.loads(at_freeze) == PROTO,
          "protocol.json in the working tree equals the freeze commit's (line endings normalised)")
added = git("log", "--all", "--diff-filter=A", "--format=%H", "--", PPATH).splitlines()
touched = git("log", "--all", "--format=%H", "--", PPATH).splitlines()
log.check(added == [FREEZE], f"{FREEZE[:7]} is the only commit (any ref) that adds protocol.json", f"adds: {added}")
log.check(touched == [FREEZE], "no later commit (any ref) modifies protocol.json", f"touching commits: {touched}")
log.check(DER["commit"] == FREEZE, "derived.json names the freeze commit")
anc = subprocess.run(["git", "merge-base", "--is-ancestor", FREEZE, "HEAD"], cwd=REPO).returncode == 0
log.check(anc, "freeze commit is an ancestor of HEAD")
frozen_files = sorted(git("show", "--name-only", "--format=", FREEZE).splitlines())
log(f"  files in the freeze commit: {frozen_files}")
for f in frozen_files:
    blob = git("show", f"{FREEZE}:{f}", text=False).replace(b"\r\n", b"\n")
    log.check(blob == (REPO / f).read_bytes().replace(b"\r\n", b"\n"), f"{f} unchanged since the freeze")
later = git("log", "--format=%h %s", f"{FREEZE}..HEAD", "--", "research").splitlines()
log.check(not later, "no commit after the freeze touches research/ (before the results commit)", str(later))
dirty = git("status", "--porcelain", "--untracked-files=no", "--", "research")
log.check(dirty == "", "no tracked file under research/ is modified in the working tree", dirty)
log.note(f"HEAD is on branch '{git('rev-parse', '--abbrev-ref', 'HEAD')}' at {git('rev-parse', 'HEAD')[:7]}")

# 1c. timing: freeze commit vs beacon round ----------------------------------------------------------------------
GENESIS, PERIOD = 1595431050, 30
rnd = int(PROTO["beacon"]["round"])
round_time = dt.datetime.fromtimestamp(GENESIS + (rnd - 1) * PERIOD, dt.timezone.utc)
log.check(round_time.strftime("%Y-%m-%dT%H:%M:%SZ") == PROTO["beacon"]["round_time_utc"],
          "protocol's round_time_utc = genesis + (round-1)*period", round_time.isoformat())
ctime = dt.datetime.fromisoformat(git("show", "-s", "--format=%cI", FREEZE))
atime = dt.datetime.fromisoformat(git("show", "-s", "--format=%aI", FREEZE))
log.check(ctime < round_time and atime < round_time, "freeze commit (author and committer) time precedes the round",
          f"commit {ctime.astimezone(dt.timezone.utc).isoformat()} vs round {round_time.isoformat()} "
          f"(lead {(round_time - ctime).total_seconds():.0f} s)")
log.check(DER["commit_time"] == git("show", "-s", "--format=%cI", FREEZE), "derived.json commit_time matches git")
made = dt.datetime.fromtimestamp((A3 / "derived.json").stat().st_mtime, dt.timezone.utc)
log.check(made > round_time, "derived.json was written after the round time", made.isoformat())
log.note("Git and file times are local and self-reported (the branch is local only), so the ordering rests on that "
         "metadata, not on an external timestamp.")

# 1d. drand round, fetched independently from two relays -------------------------------------------------------
chain = PROTO["beacon"]["chain"]
got = {}
for base in ("https://api.drand.sh", "https://api2.drand.sh", "https://api3.drand.sh", "https://drand.cloudflare.com"):
    try:
        with urllib.request.urlopen(f"{base}/{chain}/public/{rnd}", timeout=30) as resp:
            body = resp.read()
        got[base] = json.loads(body.decode())
        (AUDIT / "drand" / f"round_{rnd}_{base.split('//')[1].replace('.', '_')}.json").write_bytes(body)
    except Exception as e:  # noqa: BLE001
        log(f"  relay {base}: failed ({type(e).__name__}: {e})")
    if len(got) >= 2:
        break
try:
    with urllib.request.urlopen(f"{next(iter(got))}/{chain}/info", timeout=30) as resp:
        info_body = resp.read()
    info = json.loads(info_body.decode())
    (AUDIT / "drand" / "chain_info.json").write_bytes(info_body)
    log.check(info.get("genesis_time") == GENESIS and info.get("period") == PERIOD and info.get("hash") == chain,
              "chain info: genesis 1595431050, period 30 s, hash matches the protocol's chain")
except Exception as e:  # noqa: BLE001
    log.check(False, "chain info fetched", repr(e))
log.check(len(got) >= 2, f"round {rnd} fetched from {len(got)} relays", ", ".join(got))
rands = {b: g["randomness"] for b, g in got.items()}
log.check(len(set(rands.values())) == 1 and all(int(g["round"]) == rnd for g in got.values()),
          "relays agree on round and randomness")
randomness = next(iter(rands.values()))
log.check(randomness == DER["beacon"]["randomness"], "randomness equals derived.json's", randomness)
sig = next(iter(got.values()))["signature"]
log.check(hashlib.sha256(bytes.fromhex(sig)).hexdigest() == randomness, "randomness = SHA-256(signature)")
log.note("BLS signature itself not verified (no pairing library in the venv; nothing installed)")

# 1e. recompute seeds and the bootstrap seed exactly as `prepare` does ----------------------------------------
base = hashlib.sha256(f"proposal-addendum3:{FREEZE}:{randomness}".encode()).digest()
rng = np.random.default_rng(np.random.SeedSequence(list(np.frombuffer(base, dtype="<u4"))))
seeds = {arm: sorted(int(x) for x in rng.choice(np.arange(1_000_000, 9_000_000), size=a["seeds"], replace=False))
         for arm, a in PROTO["arms"].items()}
boot = int(rng.integers(10 ** 6, 10 ** 9))
log.check(seeds == DER["seeds"], "re-derived learner seeds equal derived.json", json.dumps(seeds))
log.check(boot == DER["bootstrap_seed"], "re-derived bootstrap seed equals derived.json", str(boot))
alt = hashlib.sha256(f"proposal-addendum3:{FREEZE}:{'0' * 64}".encode()).digest()
alt_rng = np.random.default_rng(np.random.SeedSequence(list(np.frombuffer(alt, dtype="<u4"))))
alt_seeds = sorted(int(x) for x in alt_rng.choice(np.arange(1_000_000, 9_000_000), size=5, replace=False))
log.check(alt_seeds != DER["seeds"]["F-ippo"], "sanity: a different beacon gives different seeds")
on_disk = {arm: sorted(int(p.name) for p in (A3 / "runs" / arm).iterdir() if p.is_dir()) for arm in PROTO["arms"]}
log.check(on_disk == DER["seeds"], "run folders are exactly the derived seeds", json.dumps(on_disk))
extra = sorted(p.name for p in (A3 / "runs").iterdir() if p.name not in PROTO["arms"])
log.check(not extra, "no extra arm folders under runs/", str(extra))
ep_names = sorted(f"{p.parent.name}/{p.stem}" for p in (A3 / "episodes").glob("*/*.csv"))
want = sorted(f"{s}/{a}-{seed}" for a, x in PROTO["arms"].items() for s in x["settings"] for seed in DER["seeds"][a])
log.check(ep_names == want, f"episode CSVs are exactly the 15 learned runs in their settings ({len(ep_names)} files)")
log.check(DER["draw_seed"] == MAIN_DER["draw_seed"], "draw seed equals the main study's", str(DER["draw_seed"]))
overlap = sorted({s for v in MAIN_DER["seeds"].values() for s in v} & {s for v in seeds.values() for s in v})
log.note(f"addendum-3 seeds shared with the main study's seeds: {overlap}")

# 1f. the copied test maps ---------------------------------------------------------------------------------------
for suite, shape in (("std64", (256, 64, 64)), ("std32", (256, 32, 32))):
    h_copy, h_main = sha_raw(A3 / f"maps/{suite}.npz"), sha_raw(MAIN / f"maps/{suite}.npz")
    frozen = PROTO["input_sha256"][f"results/proposal/study/maps/{suite}.npz"]
    log.check(h_copy == h_main == frozen, f"copied maps/{suite}.npz = main study's = frozen input hash", h_copy)
    with np.load(A3 / f"maps/{suite}.npz") as z1, np.load(MAIN / f"maps/{suite}.npz") as z2:
        log.check(list(z1) == ["maps"] and np.array_equal(z1["maps"], z2["maps"]) and z1["maps"].shape == shape,
                  f"copied {suite} map array equals the main study's {shape}")
log.save()
