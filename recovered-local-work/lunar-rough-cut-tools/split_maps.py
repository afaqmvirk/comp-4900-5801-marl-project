"""Real training and validation maps for the film's protocol diagram.

Writes final-film/src/split-maps.json: the first 5 training maps (data/train64.npz) and the first 6 validation maps
(data/val64.npz) of the frozen study, as strings of cell codes (0 free, 1 hazard, 2 point of interest, 3 lander).
Run with the research venv: python -I split_maps.py
"""
import json
from pathlib import Path

import numpy as np

RESEARCH = Path(r"C:\Users\afaqv\Carleton\COMP5801\lunar-fair-retest\research")
OUT = Path(__file__).resolve().parent / "final-film" / "src" / "split-maps.json"


def encode(grid):
    return "".join(str(int(v)) for v in grid.reshape(-1))


def main():
    train = np.load(RESEARCH / "data" / "train64.npz")["maps"]
    val = np.load(RESEARCH / "data" / "val64.npz")["maps"]
    OUT.write_text(json.dumps({"train": [encode(train[i]) for i in range(5)], "val": [encode(val[i]) for i in range(6)]}), encoding="utf-8")
    print(f"wrote {OUT} ({len(train)} training and {len(val)} validation maps in the pools)")


if __name__ == "__main__":
    main()
