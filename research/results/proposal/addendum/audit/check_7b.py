import json
from audit_common import ROOT, ADD, PROTO, DER, sha_raw
raw_now = {f: sha_raw(ROOT / f) for f in PROTO["code_sha256"]}
bad = []
n = 0
for arm, seeds in DER["seeds"].items():
    for s in seeds:
        run = json.loads((ADD / "runs" / arm / str(s) / "run.json").read_text())
        src = {k.replace(chr(92), "/"): v for k, v in run["source_sha256"].items()}
        for f, h in raw_now.items():
            if src.get(f) != h:
                bad.append((arm, s, f, src.get(f)))
        ms = run["map_sha256"]
        if ms["train"] != PROTO["input_sha256"]["data/train64.npz"] or ms["validation"] != PROTO["input_sha256"]["data/val64.npz"]:
            bad.append((arm, s, "map_sha256"))
        n += 1
print("runs checked", n, "; frozen-code raw hashes at training == now, and train/val pool hashes == frozen:", not bad, bad[:5])
