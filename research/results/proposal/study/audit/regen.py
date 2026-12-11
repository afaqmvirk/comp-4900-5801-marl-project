"""Regenerate each test suite from its derived split with the repo's map generator; compare to the stored maps."""
import json, sys
from pathlib import Path
import numpy as np
R = Path(r"C:/Users/afaqv/Carleton/COMP5801/lunar-fair-retest/research")
sys.path.insert(0, str(R))
from lunar.maps import make_map
S = R / "results/proposal/study"
P = json.loads((S / "protocol.json").read_text()); D = json.loads((S / "derived.json").read_text())
for suite, s in P["suites"].items():
    with np.load(S / "maps" / f"{suite}.npz") as z:
        stored = z["maps"]
    rng = np.random.default_rng(np.random.SeedSequence([58014900, D["splits"][suite]]))
    i = skipped = tries = 0
    while i < len(stored) and tries < len(stored) * 3:
        grid, _ = make_map(rng, s["side"], s["hazard"]); tries += 1
        if grid is None:
            continue
        if np.array_equal(grid, stored[i]):
            i += 1
        else:
            skipped += 1
    print(f"{suite:9s} split {D['splits'][suite]}: matched {i}/{len(stored)} stored maps in order; generated-but-absent {skipped}")
