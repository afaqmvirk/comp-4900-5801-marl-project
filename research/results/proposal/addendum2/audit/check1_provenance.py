"""Check 1: provenance of the freeze, the beacon, the derived seeds and the copied maps.

Independent of lunar.* except for running the study's own `verify` subcommand as a subprocess.
Network: fetches drand round and chain info from two relays (saved under audit/drand/).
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
from common import (A2, AUDIT, DER, DERIVE, FREEZE, MAIN, MAIN_DER, PROTO, REPO, ROOT, Log, git, sha_norm,  # noqa: E402
                    sha_raw)

log = Log("check1_provenance")
PPATH = "research/results/proposal/addendum2/protocol.json"

# 1a. the study's own verify -------------------------------------------------------------------------------------
r = subprocess.run([str(ROOT / ".venv/Scripts/python.exe"), "-m", "lunar.addendum2_study", "verify"], cwd=ROOT,
                   capture_output=True, text=True)
log.check(r.returncode == 0 and "frozen inputs verified" in r.stdout, "addendum2_study verify passes",
          (r.stdout + r.stderr).strip())

# 1b. independent re-hash of every frozen code file and input -----------------------------------------------------
bad = [f for f, h in {**PROTO["code_sha256"], **PROTO["input_sha256"]}.items() if sha_norm(ROOT / f) != h]
log.check(not bad, f"independent re-hash of {len(PROTO['code_sha256'])} code files and "
                   f"{len(PROTO['input_sha256'])} inputs matches protocol.json", f"mismatches: {bad}")

# 1c. protocol.json at HEAD and in the working tree equals the freeze commit's ----------------------------------------
at_freeze = git("show", f"{FREEZE}:{PPATH}", text=False)
at_head = git("show", f"HEAD:{PPATH}", text=False)
work = (ROOT / "results/proposal/addendum2/protocol.json").read_bytes()
log.check(at_freeze == at_head, "protocol.json at HEAD is byte-identical to the freeze commit's")
log.check(work.replace(b"\r\n", b"\n") == at_freeze.replace(b"\r\n", b"\n"),
          "protocol.json in the working tree equals the freeze commit's (line endings normalised)")
log.check(json.loads(at_freeze) == PROTO, "protocol.json parses identically")

# 1d. the freeze commit is the one that first added it, on every ref ---------------------------------------------------
added = git("log", "--all", "--diff-filter=A", "--format=%H", "--", PPATH).splitlines()
touched = git("log", "--all", "--format=%H", "--", PPATH).splitlines()
log.check(added == [FREEZE], "e42b5d9 is the only commit (any ref) that adds protocol.json", f"adds: {added}")
log.check(touched == [FREEZE], "no later commit (any ref) modifies protocol.json", f"touching commits: {touched}")
log.check(DER["commit"] == FREEZE, "derived.json names the freeze commit")
anc = subprocess.run(["git", "merge-base", "--is-ancestor", FREEZE, "HEAD"], cwd=REPO).returncode == 0
log.check(anc, "freeze commit is an ancestor of HEAD")
head_branch = git("rev-parse", "--abbrev-ref", "HEAD")
containing = git("branch", "--contains", FREEZE).replace("*", "").split()
log.note(f"HEAD is on branch '{head_branch}' ({git('rev-parse', 'HEAD')[:7]}); branches containing the freeze: "
         f"{containing}; 'fair-retest' points at {git('rev-parse', 'fair-retest')[:7]} and does "
         f"{'' if 'fair-retest' in containing else 'NOT '}contain the freeze")
log(git("log", "--format=  %h %cI %s", f"{FREEZE}~1..HEAD"))
for c in (DERIVE, git("rev-parse", "HEAD")):
    files = git("show", "--name-only", "--format=", c).splitlines()
    log(f"  files in {c[:7]}: {len(files)}; outside final-film/: {[f for f in files if not f.startswith('final-film/')]}")
head_files = git("show", "--name-only", "--format=", "HEAD").splitlines()
log.check(all(f.startswith("final-film/") for f in head_files), "commit after the derivation (HEAD) touches only final-film/")
diff = git("diff", "--name-status", FREEZE, "HEAD", "--", "research").splitlines()
log.check(sorted(diff) == sorted(["A\tresearch/results/proposal/addendum2/derived.json",
                                  "A\tresearch/results/proposal/addendum2/maps/std64.npz"]),
          "between the freeze and HEAD, research/ only gains derived.json and maps/std64.npz", f"{diff}")
dirty = git("status", "--porcelain", "--untracked-files=no", "--", "research")
log.check(dirty == "", "no tracked file under research/ is modified in the working tree", dirty)
for rel in ("derived.json", "maps/std64.npz"):
    blob = git("show", f"{DERIVE}:research/results/proposal/addendum2/{rel}", text=False)
    now = (A2 / rel).read_bytes()
    same = blob.replace(b"\r\n", b"\n") == now.replace(b"\r\n", b"\n")
    log.check(same, f"{rel} in the working tree equals its committed version ({DERIVE[:7]})")

# 1e. timing: commit time vs beacon round time --------------------------------------------------------------------------
GENESIS, PERIOD = 1595431050, 30
rnd = int(PROTO["beacon"]["round"])
round_time = dt.datetime.fromtimestamp(GENESIS + (rnd - 1) * PERIOD, dt.timezone.utc)
log.check(round_time.strftime("%Y-%m-%dT%H:%M:%SZ") == PROTO["beacon"]["round_time_utc"],
          "protocol's round_time_utc = genesis + (round-1)*period", f"{round_time.isoformat()}")
ctime = dt.datetime.fromisoformat(git("show", "-s", "--format=%cI", FREEZE))
atime = dt.datetime.fromisoformat(git("show", "-s", "--format=%aI", FREEZE))
dtime = dt.datetime.fromisoformat(git("show", "-s", "--format=%cI", DERIVE))
log.check(ctime < round_time and atime < round_time,
          "freeze commit (author and committer) time precedes the beacon round time",
          f"commit {ctime.astimezone(dt.timezone.utc).isoformat()} vs round {round_time.isoformat()} "
          f"(lead {(round_time - ctime).total_seconds():.0f} s)")
log.check(dtime > round_time, "derivation commit is after the round was published",
          f"{dtime.astimezone(dt.timezone.utc).isoformat()}")
log.check(DER["commit_time"] == git("show", "-s", "--format=%cI", FREEZE), "derived.json commit_time matches git")
reflog = [l for l in git("reflog", "--date=iso").splitlines() if FREEZE[:7] in l and "commit" in l]
log.note(f"reflog entry for the freeze: {reflog}. Git times are local and self-reported (branch is local only), "
         "so the ordering rests on git metadata, not on an external timestamp.")

# 1f. drand round, fetched independently from two relays ----------------------------------------------------------------
chain = PROTO["beacon"]["chain"]
relays = ["https://api.drand.sh", "https://drand.cloudflare.com", "https://api2.drand.sh", "https://api3.drand.sh"]
got = {}
for base in relays:
    try:
        with urllib.request.urlopen(f"{base}/{chain}/public/{rnd}", timeout=30) as resp:
            body = resp.read()
        got[base] = json.loads(body.decode())
        name = base.split("//")[1].replace(".", "_")
        (AUDIT / "drand" / f"round_{rnd}_{name}.json").write_bytes(body)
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
              "chain info: genesis 1595431050, period 30 s, hash matches the protocol's chain",
              f"scheme {info.get('schemeID')}")
except Exception as e:  # noqa: BLE001
    log.check(False, "chain info fetched", repr(e))
log.check(len(got) >= 2, f"round {rnd} fetched from {len(got)} relays", ", ".join(got))
rands = {b: g["randomness"] for b, g in got.items()}
log.check(len(set(rands.values())) == 1 and all(int(g["round"]) == rnd for g in got.values()),
          "relays agree on round and randomness")
randomness = next(iter(rands.values()))
log.check(randomness == DER["beacon"]["randomness"], "randomness equals derived.json's", randomness)
sig = next(iter(got.values()))["signature"]
log.check(hashlib.sha256(bytes.fromhex(sig)).hexdigest() == randomness,
          "randomness = SHA-256(signature) (chained-scheme consistency)")
try:
    import py_ecc  # noqa: F401
    log.note("py_ecc available but BLS pairing check not attempted")
except ImportError:
    log.note("BLS signature itself not verified (no pairing library in the venv; nothing installed)")

# 1g. recompute seeds and the bootstrap seed exactly as `prepare` does -------------------------------------------------
base = hashlib.sha256(f"proposal-addendum2:{FREEZE}:{randomness}".encode()).digest()
rng = np.random.default_rng(np.random.SeedSequence(list(np.frombuffer(base, dtype="<u4"))))
seeds = {arm: sorted(int(x) for x in rng.choice(np.arange(1_000_000, 9_000_000), size=a["seeds"], replace=False))
         for arm, a in PROTO["arms"].items()}
boot = int(rng.integers(10 ** 6, 10 ** 9))
log.check(seeds == DER["seeds"], "re-derived learner seeds equal derived.json", json.dumps(seeds))
log.check(boot == DER["bootstrap_seed"], "re-derived bootstrap seed equals derived.json", str(boot))
# the derivation is sensitive to the inputs (guard against a check that cannot fail)
alt = hashlib.sha256(f"proposal-addendum2:{FREEZE}:{'0' * 64}".encode()).digest()
alt_rng = np.random.default_rng(np.random.SeedSequence(list(np.frombuffer(alt, dtype="<u4"))))
alt_seeds = sorted(int(x) for x in alt_rng.choice(np.arange(1_000_000, 9_000_000), size=5, replace=False))
log.check(alt_seeds != DER["seeds"]["L-full"], "sanity: a different beacon gives different seeds")
on_disk = {arm: sorted(int(p.name) for p in (A2 / "runs" / arm).iterdir() if p.is_dir()) for arm in PROTO["arms"]}
log.check(on_disk == DER["seeds"], "run folders are exactly the derived seeds", json.dumps(on_disk))
extra = sorted(p.name for p in (A2 / "runs").iterdir() if p.name not in PROTO["arms"])
log.check(not extra, "no extra arm folders under runs/", str(extra))
ep_names = sorted(p.stem for p in (A2 / "episodes").glob("*/*.csv"))
want = sorted([f"{a}-{s}" for a in PROTO["arms"] for s in DER["seeds"][a]] + ["hand-relay64", "hand-best64"])
log.check(ep_names == want, f"episode CSVs are exactly the 20 learned runs + 2 hand rules ({len(ep_names)} files)")
log.check(DER["draw_seed"] == MAIN_DER["draw_seed"], "draw seed equals the main study's", str(DER["draw_seed"]))
log.check(DER["beacon"]["round"] == rnd and DER["beacon"]["chain"] == chain, "derived beacon = protocol beacon")
main_seeds_all = {s for v in MAIN_DER["seeds"].values() for s in v}
log.note(f"addendum-2 seeds shared with the main study's seeds: {sorted(main_seeds_all & {s for v in seeds.values() for s in v})}")

# 1h. the copied test maps --------------------------------------------------------------------------------------------
h_copy, h_main = sha_raw(A2 / "maps/std64.npz"), sha_raw(MAIN / "maps/std64.npz")
frozen = PROTO["input_sha256"]["results/proposal/study/maps/std64.npz"]
log.check(h_copy == h_main == frozen, "copied maps/std64.npz = main study's = frozen input hash", h_copy)
main_info = MAIN_DER.get("maps", {}).get("std64", {})
log(f"  main derived.json std64 entry: { {k: v for k, v in main_info.items() if k != 'maps'} }")
with np.load(A2 / "maps/std64.npz") as z1, np.load(MAIN / "maps/std64.npz") as z2:
    log.check(list(z1) == ["maps"] and np.array_equal(z1["maps"], z2["maps"]) and z1["maps"].shape == (256, 64, 64),
              "copied map array equals the main study's (256 x 64 x 64)")
log.save()
