"""Check 6: re-derive the addendum's seeds and bootstrap seed from commit + drand randomness."""
import hashlib
import json
import subprocess
import time

import numpy as np

from audit_common import ADD, ROOT, MAIN_DER, sha_lf

TOP = ROOT.parent


def git(*a):
    return subprocess.run(["git", "--no-optional-locks", *a], cwd=TOP, capture_output=True, text=True, check=True).stdout


first = git("log", "--diff-filter=A", "--format=%H", "--", "research/results/proposal/addendum/protocol.json").split()
full = first[-1]
print("commit that first added protocol.json:", full, "(all adding commits:", first, ")")
frozen_text = git("show", f"{full}:research/results/proposal/addendum/protocol.json")
frozen = json.loads(frozen_text)
wt_text = (ADD / "protocol.json").read_text()
print("working-tree protocol.json == frozen (parsed):", json.loads(wt_text) == frozen,
      "| byte-equal after LF:", wt_text.replace("\r\n", "\n") == frozen_text.replace("\r\n", "\n"))

der = json.loads((ADD / "derived.json").read_text())
der_commit = json.loads(git("show", "d5b8df0:research/results/proposal/addendum/derived.json"))
print("working-tree derived.json == committed (d5b8df0):", der == der_commit)
print("derived commit field == full hash:", der["commit"] == full)
print("derived beacon (minus randomness) == protocol beacon:",
      {k: v for k, v in der["beacon"].items() if k != "randomness"} == frozen["beacon"])

randomness = der["beacon"]["randomness"]
base = hashlib.sha256(f"proposal-addendum:{full}:{randomness}".encode()).digest()
rng = np.random.default_rng(np.random.SeedSequence(list(np.frombuffer(base, dtype=np.uint32))))
seeds = {arm: sorted(int(x) for x in rng.choice(np.arange(1_000_000, 9_000_000), size=a["seeds"], replace=False))
         for arm, a in frozen["arms"].items()}
boot = int(rng.integers(10 ** 6, 10 ** 9))
print("arm order used:", list(frozen["arms"]))
for arm in seeds:
    print(f"  {arm:13} mine {seeds[arm]} derived {der['seeds'][arm]} {'OK' if seeds[arm] == der['seeds'][arm] else 'MISMATCH'}")
print("bootstrap_seed mine", boot, "derived", der["bootstrap_seed"], "OK" if boot == der["bootstrap_seed"] else "MISMATCH")
print("seed sets for arms in derived == protocol arms:", set(der["seeds"]) == set(frozen["arms"]))
print("draw_seed derived", der["draw_seed"], "== main", MAIN_DER["draw_seed"], der["draw_seed"] == MAIN_DER["draw_seed"])
print("all addendum seeds distinct from each other and from main-study seeds:",
      len({s for v in seeds.values() for s in v}) == sum(len(v) for v in seeds.values()),
      not ({s for v in seeds.values() for s in v} & {s for v in MAIN_DER["seeds"].values() for s in v}))

GEN, PER = 1595431050, 30
rt = GEN + (frozen["beacon"]["round"] - 1) * PER
print("round time recomputed:", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(rt)), "protocol:", frozen["beacon"]["round_time_utc"])
ct = git("show", "-s", "--format=%ct", full).strip()
dt = git("show", "-s", "--format=%ct", "d5b8df0").strip()
print(f"freeze commit {int(ct)} is {rt - int(ct)} s before the round; derive commit is {int(dt) - rt} s after it")
print("result.json protocol_sha256/derived_sha256 match files:",
      json.loads((ADD / 'result.json').read_text())["protocol_sha256"] == sha_lf(ADD / "protocol.json"),
      json.loads((ADD / 'result.json').read_text())["derived_sha256"] == sha_lf(ADD / "derived.json"))
