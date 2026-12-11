"""Print word times and the energy envelope around the places the rough cut edits inside a take."""
import json
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def load(name):
    words = [w for s in json.loads((HERE / f"{name}-whisper.json").read_text(encoding="utf-8"))["segments"] for w in s["words"]]
    with wave.open(str(HERE / f"{name}16k.wav")) as f:
        rate = f.getframerate()
        x = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float64) / 32768
    hop = rate // 100
    frames = x[: len(x) // hop * hop].reshape(-1, hop)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    return words, db


def find(words, seq):
    seq = [s.lower() for s in seq]
    clean = lambda w: "".join(c for c in w.lower() if c.isalnum() or c == "%")
    for i in range(len(words)):
        if [clean(w["w"]) for w in words[i:i + len(seq)]] == seq:
            return i
    raise SystemExit(f"not found: {seq}")


def show(words, db, i, before=4, after=4, label=""):
    print(f"--- {label}")
    for k in range(max(0, i - before), min(len(words), i + after)):
        w = words[k]
        print(f"  [{k}] {w['s']:8.2f} {w['e']:8.2f}  {w['w']}")


def env(db, a, b):
    """10 ms frames from a to b (s), as a compact strip of dB values every 50 ms."""
    fa, fb = int(a * 100), int(b * 100)
    row = [f"{a + (k - fa) / 100:.2f}:{db[k]:.0f}" for k in range(fa, fb, 5)]
    print("   ", " ".join(row))


for name in ("ian", "raiqah"):
    words, db = load(name)
    print(f"\n===== {name}: noise floor p10 {np.percentile(db, 10):.1f} dB, p50 {np.percentile(db, 50):.1f}, p90 {np.percentile(db, 90):.1f}, p99 {np.percentile(db, 99):.1f}")
    if name == "ian":
        i = find(words, ["even", "a", "perfect"])
        show(words, db, i, 3, 12, "world-6 cut")
        env(db, words[i - 1]["e"] - 0.3, words[i + 9]["s"] + 0.3)
    else:
        i = find(words, ["github"]) if any(w["w"].lower().startswith("github") for w in words) else find(words, ["git", "hub"])
        show(words, db, i, 6, 6, "test-2 phrase")
        env(db, words[i - 5]["s"], words[i + 4]["s"])
        i = find(words, ["any", "missing"])
        show(words, db, i, 4, 14, "test-5 last sentence")
        env(db, words[i - 2]["s"], words[i]["s"] + 0.5)
        i = find(words, ["in", "our", "initial", "experiments"])
        show(words, db, i, 3, 16, "add-2 sentence")
        env(db, words[i - 1]["s"], words[i + 13]["s"])
        i = find(words, ["using", "our", "primary"])
        show(words, db, i, 3, 3, "hand-2 struck sentence start")
        env(db, words[i - 2]["s"], words[i]["s"] + 0.4)
        j = find(words, ["however", "when", "we", "look"])
        show(words, db, j, 6, 3, "hand-2 struck sentence end")
        env(db, words[j - 2]["s"], words[j]["s"] + 0.4)
