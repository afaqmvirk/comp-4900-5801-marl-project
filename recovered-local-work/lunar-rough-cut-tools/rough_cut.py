"""Make the rough cut's takes and script.

- Raiqah's and Ian's recorded takes, cut from their recordings with the planned in-take edits (and the no-record
  fallbacks for Raiqah's three pickups).
- The Windows timing voice for every line nobody has recorded yet: Ian's at rate -1 (his pace is slower), Afaq's at 0.
- Every take loudness-matched, written to lunar-rough-cut/takes/<id>.wav for build_film.py --takes.
- lunar-rough-cut/final-film/script/final-script.txt in the film's format: the draft's text (team-narration.md) with
  the visuals of the current final-script.txt, plus the planned visual edits.

Reads the shared checkout; writes only under lunar-rough-cut.  usage: python -I rough_cut.py [--script-only]
"""
import json
import re
import subprocess
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
FILM = Path(r"C:\Users\afaqv\Carleton\COMP5801\lunar-fair-retest\final-film")  # read only
ROUGH = Path(r"C:\Users\afaqv\Carleton\COMP5801\lunar-rough-cut")
TAKES, WORK = ROUGH / "takes", ROUGH / "work"
SR, TARGET = 48000, -20.0  # sample rate, loudness of every take (LUFS)
SOURCES = {"Ian": Path(r"C:\Users\afaqv\Downloads\2026-12-06 04-45-28.mkv"),
           "Raiqah": Path(r"C:\Users\afaqv\Downloads\raiqah recording.m4a"),
           "Afaq": Path(r"C:\Users\afaqv\Downloads\Untitled 1.flac"),
           "Afaq pickups": Path(r"C:\Users\afaqv\OneDrive\Documents\Sound Recordings\Recording (5).m4a")}
# Afaq's chosen takes: {id: {"parts": [[a, b], ...] in playing order, optional "exact_start"/"exact_end",
# "text": what he said}}, in seconds of his recording (made by afaq_spans.py from his transcripts; a part
# [a, b, "pickups"] is in seconds of his pickup recording, and ["pause", s] is s seconds of silence).
AFAQ_SPANS = FILM / "build" / "recorded" / "afaq-spans.json"
TTS_RATE = {"Ian": -1, "Afaq": 0}
HAND2_AFAQ = ("On coverage AUC, the best learned team, the CNN actor with the flat reward, averages fifty-seven point "
              "three, against fifty-two point four for the tuned heuristic.")
# Source-time edits inside recorded takes, chosen on the energy envelope (explore_cuts.py): each cut starts in the
# pause before the removed words and ends just before the next kept word.
CUTS = {"world-6": (452.20, 455.83),   # "Even a perfect sweep would run out of time."
        "test-2": (249.27, 250.84),    # "to our GitHub repository" (fallback for the pickup)
        "add-2": (423.33, 427.10)}     # "In our initial experiments, we used the full personal credit reward."
SPANS = {"test-5": [(355.53, 380.95)],  # ends before "Any missing visualizations ..."
         "hand-2": [(586.69, 596.30)], "hand-2-rest": [(611.93, 648.57)]}  # her struck sentence is replaced by Afaq's
CHANGES = "Changes since the proposal | 1. Main baseline: MAPPO with the shared team reward"
CONCLUSIONS = ["1. MAPPO learns effective exploration and reporting", "2. Difference rewards helped only without a centralized critic",
               "3. Relays, map memory and the CNN actor mattered", "4. Short pilots can mislead"]


def conclusions(n):
    return "card Conclusions | " + " | ".join(CONCLUSIONS[:n])


VISUALS = {  # planned visual edits; everything else keeps the current film's visuals
    "open-3": ['> photo apollo', '> at "So rovers can know a lot" proposal question 22-44'],
    "open-4": ['> card Two research questions | Can MARL learn to explore and report as a team? | Do difference rewards and shaping improve that learning?',
               '> at "This is our final report" replay S-shared ticks 0-414'],
    "world-6": ['> replay F-full ticks 0-512'],
    "score-2": ['> chart area-explainer', '> at "on a smaller map with 32 tiles per side" replay S-full ticks 0-381'],
    "learn-1": ['> chart area-explainer',
                '> at "We use MAPPO" card MAPPO | Multi-agent proximal policy optimization | One actor network, shared by every rover | Source: Yu et al., NeurIPS 2022',
                '> at "All the rovers share one network" proposal learning 0-14'],
    "learn-2": ['> proposal learning 0-14'],
    "learn-3": ['> proposal learning 14-27'],
    # Credit, shown on one real test mission with the rewards the simulator computed (src/credit-data.json).
    "idea-1": ['> scene credit-shared'],
    "idea-2": ['> scene credit-difference'],
    "idea-3": ['> scene credit-shaping', '> at "so in theory" chart credit-shaping'],
    "feedback-1": [f'> card {CHANGES}', '> at "Initially, we planned to compare" chart reward-formulas'],
    "feedback-2": ['> scene broadcast'],
    "feedback-3": ['> scene relay-bonus', '> at "We also removed assumptions" chart team-sizes'],
    "test-1": ['> chart protocol'],
    "result2-7": ['> card A clear negative result | The opposite of our prediction', '> at "Our best explanation" proposal learning 14-27'],
    "result2-7b": ['> chart critic-test'],
    "result3-1": ['> replay F-lander ticks 0-256', '> at "scores dropped" chart lander-only'],
    "result3-6": ['> chart cnn-views'],
    "hand-2-afaq": ['> chart hand-vs-learned'], "hand-2-rest": ['> chart hand-vs-learned'],
    "long-1": ['> chart training-curves', '> at "no team can finish" replay best64 F-shared ticks 400-512'],
    "end-1": [f'> {conclusions(1)}', '> at "trained that from scratch" chart vs-relay', '> at "and it holds its own" chart hand-vs-learned'],
    "end-2": [f'> {conclusions(2)}', '> at "made learning slightly worse" chart main-bars'],
    "end-2b": ['> chart critic-test'],
    "end-3": [f'> {conclusions(3)}'],
    "end-4": [f'> {conclusions(4)}', '> at "Our short pilot" chart pilot'],
    "end-why": ['> card Why it matters | Credit assignment is a central problem in cooperative MARL | Difference rewards helped only without a centralized critic | Pre-registration makes the negative result trustworthy',
                '> at "For teams like CADRE" photo cadre'],
    "end-team": ['> card Team | Ian Abcarius: environment and communication rules | Raiqah Islam: baselines, test maps and analysis | Afaq Virk: learning system | AI tools were used in this project'],
}


# ---------------------------------------------------------------------------------------------- the draft
def draft():
    header = re.compile(r"^\*\*(\S+)\*\* · (\w+) · (recorded \+ pickup|recorded|new) · ~?\d+ s$")
    body = (FILM / "script" / "team-narration.md").read_text(encoding="utf-8").split("\n---\n", 1)[1]
    takes, section = [], None
    for line in map(str.strip, body.splitlines()):
        if not line or line.startswith(("_Screen:", ">", "**Pickup:**")):
            continue
        if line.startswith("## "):
            section = line[3:]
            continue
        m = header.match(line)
        if m:
            takes.append({"id": m.group(1), "speaker": m.group(2), "kind": m.group(3), "section": section, "lines": []})
        else:
            takes[-1]["lines"].append(line)
    unstrike = lambda s: re.sub(r"\s*~~.*?~~", "", s).strip()
    out = []
    for t in takes:
        t["kind"] = "recorded" if t["kind"].startswith("recorded") else "new"
        if t["id"] == "test-2":  # keep her struck sentence, minus the phrase the fallback cuts
            struck = re.search(r"~~(.*?)~~", t["lines"][0]).group(1).replace(" to our GitHub repository.", ".")
            t["text"] = " ".join([unstrike(t["lines"][0]), struck, *t["lines"][1:]])
        elif t["id"] == "hand-2":  # her sentence, Afaq's replacement for the struck one, then the rest of hers
            t["text"] = unstrike(t["lines"][0])
            out += [t, {**t, "id": "hand-2-afaq", "speaker": "Afaq", "kind": "new", "text": HAND2_AFAQ},
                    {**t, "id": "hand-2-rest", "text": " ".join(t["lines"][1:])}]
            continue
        else:
            t["text"] = " ".join(unstrike(s) for s in t["lines"])
        out.append(t)
    # Afaq's recorded takes: what he actually said is the caption.
    afaq = json.loads(AFAQ_SPANS.read_text(encoding="utf-8")) if AFAQ_SPANS.exists() else {}
    for t in out:
        if t["speaker"] == "Afaq" and t["id"] in afaq:
            t["kind"], t["text"] = "recorded", afaq[t["id"]]["text"]
    for t in out:
        assert t["text"] and "~~" not in t["text"], t["id"]
    return out


def current_visuals():
    out, cur = {}, None
    for line in map(str.strip, (FILM / "script" / "final-script.txt").read_text(encoding="utf-8").splitlines()):
        if line.startswith("=="):
            cur = line[2:].partition("|")[0].strip()
            out[cur] = []
        elif line.startswith(">") and cur:
            out[cur].append(line)
    return out


# ---------------------------------------------------------------------------------------------- audio
def decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)


def envelope(x):
    hop = SR // 100
    frames = x[: len(x) // hop * hop].reshape(-1, hop)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)


def speech_runs(db, threshold):
    """Frames above threshold, bridging dips under 100 ms, keeping runs of at least 150 ms."""
    speech, runs, i = db > threshold, [], 0
    while i < len(speech):
        if not speech[i]:
            i += 1
            continue
        j = i
        while j < len(speech) and (speech[j] or speech[j:j + 10].any()):
            j += 1
        if j - i >= 15:
            runs.append((i, j))
        i = j
    return runs


def refine(db, runs, soft, start, end):
    """Cut around the words from start to end (Whisper times): from the onset of the first speech run to the decay of
    the last, with 80 ms before and 120 ms after, never reaching into neighbouring speech."""
    f0, f1 = int(start * 100), int(end * 100)
    i = next(k for k, (a, b) in enumerate(runs) if b > f0 - 5)
    j = max(k for k, (a, b) in enumerate(runs) if a < f1)
    on = runs[i][0]
    while on > 0 and runs[i][0] - on < 25 and db[on - 1] > soft:
        on -= 1
    off, long = runs[j][1], runs[j][1] - f1 > 60
    while off < len(db) and off - runs[j][1] < 30 and db[off] > soft:
        off += 1
    before = runs[i - 1][1] / 100 if i else 0.0
    after = runs[j + 1][0] / 100 if j + 1 < len(runs) else len(db) / 100
    a, b = max(on / 100 - 0.08, before + 0.03), min(off / 100 + 0.12, after - 0.03)
    return round(a, 2), round(b, 2), on / 100 - before, after - off / 100, long


def fade(x, fin, fout):
    x = x.copy()
    n, m = int(fin * SR), int(fout * SR)
    if n:
        x[:n] *= np.linspace(0, 1, n)
    if m:
        x[-m:] *= np.linspace(1, 0, m)
    return x


JUNCTIONS = {}  # take id -> where its internal cuts fall, in seconds of the take (written to work/junctions.json)


def assemble(x, spans, take_id=None):
    if take_id:
        JUNCTIONS[take_id] = [round(float(v), 3) for v in np.cumsum([b - a for a, b in spans])[:-1]]
    pieces = [x[int(a * SR):int(b * SR)] for a, b in spans]
    out = []
    for k, p in enumerate(pieces):
        out.append(fade(p, 0.02 if k == 0 else 0.012, 0.03 if k == len(pieces) - 1 else 0.012))
    return np.concatenate(out)


def write_wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def loudness(x):
    tmp = WORK / "loudness.wav"
    write_wav(tmp, x)
    err = subprocess.run(["ffmpeg", "-nostats", "-hide_banner", "-i", str(tmp), "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", err)[-1])


def limit(x, ceiling=0.89):
    """Hold peaks under the ceiling (1 dB of headroom) with short gain dips, so every take can sit at the same
    loudness. Each peak pulls the gain down within 12 ms of it; a 6 ms moving average then smooths the dips, and
    because the smoothing is narrower than the dip, the gain at every peak stays at or below what it needs."""
    need = np.minimum(1.0, ceiling / (np.abs(x) + 1e-12))
    idx = np.flatnonzero(need < 1.0)
    if not len(idx):
        return x
    r, s = int(0.012 * SR), int(0.006 * SR)
    g = np.ones_like(x)
    for i in idx:
        lo, hi = max(0, i - r), min(len(x), i + r + 1)
        np.minimum(g[lo:hi], need[i], out=g[lo:hi])
    c = np.cumsum(np.concatenate([[0.0], g]))
    smooth = g.copy()
    smooth[s:len(g) - s] = (c[2 * s + 1:] - c[:-(2 * s + 1)]) / (2 * s + 1)
    return x * smooth


MAX_PAUSE = 0.65  # longest silence kept inside a take (s): longer hesitations read as dead air in the film
BREATH_GAP = 0.2  # silence kept either side of a breath inside a long pause (s)
SILENCE = -45.0   # dBFS per 10 ms frame once a take sits at TARGET loudness; the pause audit uses the same line
TIGHTENED = {}    # take id -> seconds of silence removed


def runs_of(mask):
    """(start, end) indices of every run of True in a boolean array."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def silent(db, threshold):
    """10 ms frames that are silence: under threshold dB, where clicks and lip noise under 40 ms count as silence."""
    loud = np.convolve((db > threshold).astype(int), np.ones(3, int), mode="same") >= 2
    for a, b in runs_of(loud):
        if b - a < 4:
            loud[a:b] = False
    return ~loud


def tighten(x, take_id, threshold):
    """Shorten every silence inside a take to MAX_PAUSE, keeping half of it on each side; the take's edges are left
    alone. In a pause that a breath stretches past a second (under threshold + 10 dB throughout, with at least 150 ms
    of breath between two silences), the silences either side of the breath are shortened to BREATH_GAP instead. The
    take's recorded cut points move to match."""
    db = envelope(x)
    quiet, low = silent(db, threshold), silent(db, threshold + 10)
    breathy = []
    for p, q in runs_of(low):
        sil = runs_of(quiet[p:q])
        if (q - p) / 100 > 1.0 and len(sil) >= 2 and sil[-1][0] - sil[0][1] - sum(b - a for a, b in sil[1:-1]) >= 15:
            breathy.append((p, q))
    drop = []  # stretches to remove, in seconds
    for a, b in runs_of(quiet):
        cap = BREATH_GAP if any(p <= a and b <= q for p, q in breathy) else MAX_PAUSE
        if a > 0 and b < len(quiet) and (b - a) / 100 > cap:
            drop.append((a / 100 + cap / 2, b / 100 - cap / 2))
    if not drop:
        return x
    # Join the kept pieces with a 20 ms equal-power crossfade, so any room tone runs on without a dip.
    h = int(0.01 * SR)
    up = np.sin(np.linspace(0, np.pi / 2, 2 * h))
    starts, ends = [0] + [int(b * SR) for a, b in drop], [int(a * SR) for a, b in drop] + [len(x)]
    out = x[:ends[0] + h].copy()
    for s, e in zip(starts[1:], ends[1:]):
        piece = x[s - h:e + h]
        out[-2 * h:] = out[-2 * h:] * up[::-1] + piece[:2 * h] * up
        out = np.concatenate([out, piece[2 * h:]])
    shift = lambda t: t - sum(min(b, max(a, t)) - a for a, b in drop)
    if take_id in JUNCTIONS:
        JUNCTIONS[take_id] = [round(shift(t), 3) for t in JUNCTIONS[take_id]]
    TIGHTENED[take_id] = round(sum(b - a for a, b in drop), 2)
    return out


def save(take_id, x):
    x = tighten(x, take_id, SILENCE - (TARGET - loudness(x)))
    level = loudness(x)
    gain = 10 ** ((TARGET - level) / 20)
    y = limit(x * gain)
    write_wav(TAKES / f"{take_id}.wav", y)
    return len(x) / SR, level, 20 * np.log10(gain), float(np.abs(y).max())


def write_script(takes):
    """The film script: the draft's text and speakers, the current film's visuals, the planned visual edits."""
    vis = current_visuals()
    lines = ["# Rough cut, made by rough_cut.py: recorded takes where we have them, the timing voice elsewhere.", ""]
    prev = None
    for t in takes:
        head = f"== {t['id']}" + (f" | {t['section']}" if t["section"] != prev else "")
        prev = t["section"]
        lines += [head, f"voice: {t['speaker']}", *(VISUALS.get(t["id"]) or vis[t["id"]]), t["text"], ""]
    (ROUGH / "final-film" / "script" / "final-script.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    TAKES.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    takes = draft()
    rows = {}

    # Ian: chosen spans from his transcript, refined on his envelope; one cut inside world-6.
    ian = decode(SOURCES["Ian"])
    db = envelope(ian)
    thr = float(np.percentile(db, 90)) - 25
    runs = speech_runs(db, thr)
    spans = json.loads((FILM / "build" / "recorded" / "ian-spans.json").read_text(encoding="utf-8"))
    print(f"Ian: speech threshold {thr:.1f} dB")
    for t in (t for t in takes if t["speaker"] == "Ian" and t["kind"] == "recorded"):
        sp = spans[t["id"]]
        a, b, gap_before, gap_after, long = refine(db, runs, thr - 15, sp["start"], sp["end"])
        parts = [(a, b)] if t["id"] not in CUTS else [(a, CUTS[t["id"]][0]), (CUTS[t["id"]][1], b)]
        flag = "  <-- check" if min(gap_before, gap_after) < 0.25 or long else ""
        print(f"  {t['id']:<10} {a:7.2f}-{b:7.2f}  pause before {gap_before:4.2f} s, after {gap_after:4.2f} s{flag}")
        rows[t["id"]] = ("Ian", "recorded", *save(t["id"], assemble(ian, parts, t["id"])))

    # Raiqah: her existing cuts, with the in-take edits.
    raiqah = decode(SOURCES["Raiqah"])
    cuts = {c["id"]: (c["start"], c["end"]) for c in json.loads((FILM / "build" / "recorded" / "raiqah-cuts.json").read_text(encoding="utf-8"))["takes"]}
    for t in (t for t in takes if t["speaker"] == "Raiqah"):
        if t["id"] in SPANS:
            parts = SPANS[t["id"]]
        elif t["id"] in CUTS:
            a, b = cuts[t["id"]]
            parts = [(a, CUTS[t["id"]][0]), (CUTS[t["id"]][1], b)]
        else:
            parts = [cuts[t["id"]]]
        rows[t["id"]] = ("Raiqah", "recorded", *save(t["id"], assemble(raiqah, parts, t["id"])))

    # Afaq: chosen spans from his transcript, refined on his envelope, with any cuts inside a take.
    mine = [t for t in takes if t["speaker"] == "Afaq" and t["kind"] == "recorded"]
    if mine:
        afaq = decode(SOURCES["Afaq"])
        db = envelope(afaq)
        thr = float(np.percentile(db, 90)) - 25
        # His pickup recording follows the main one after two seconds of silence, raised to the same speech level, so
        # a take can mix the two. Both recorders gated their pauses to near silence, so the backgrounds match.
        pick = decode(SOURCES["Afaq pickups"])
        speech = lambda d: float(np.median(d[d > np.percentile(d, 90) - 25]))
        pick *= 10 ** ((speech(db) - speech(envelope(pick))) / 20)
        quiet, at_pick = len(afaq) / SR + 0.5, len(afaq) / SR + 2.0
        afaq = np.concatenate([afaq, np.zeros(int(2.0 * SR)), pick])
        db = envelope(afaq)
        runs = speech_runs(db, thr)
        spans = json.loads(AFAQ_SPANS.read_text(encoding="utf-8"))
        print(f"Afaq: speech threshold {thr:.1f} dB")
        for t in mine:
            sp = spans[t["id"]]
            # Source seconds in playing order: [a, b] in the main recording, [a, b, "pickups"] in the pickups,
            # ["pause", s] for s seconds of silence.
            parts = [[quiet, quiet + p[1]] if p[0] == "pause" else [p[0] + at_pick, p[1] + at_pick] if len(p) == 3 else list(p)
                     for p in sp["parts"]]
            a, b, gap_before, gap_after, long = refine(db, runs, thr - 15, parts[0][0], parts[-1][1])
            # The outer edges are refined on the envelope unless a take starts or ends mid-flow (exact edges).
            if not sp.get("exact_start"):
                parts[0][0] = a
            if not sp.get("exact_end"):
                parts[-1][1] = b
            a, b = parts[0][0], parts[-1][1]
            flag = "  <-- check" if min(gap_before, gap_after) < 0.25 or long else ""
            print(f"  {t['id']:<12} {a:7.2f}-{b:7.2f}  pause before {gap_before:4.2f} s, after {gap_after:4.2f} s{flag}")
            rows[t["id"]] = ("Afaq", "recorded", *save(t["id"], assemble(afaq, parts, t["id"])))

    # The timing voice for every line not yet recorded.
    for speaker, rate in TTS_RATE.items():
        todo = [t for t in takes if t["speaker"] == speaker and t["kind"] == "new"]
        if not todo:
            continue
        jobs =[{"id": t["id"], "text": t["text"], "wav": str(WORK / f"tts-{t['id']}.wav")} for t in todo]
        (WORK / f"tts-{speaker}.json").write_text(json.dumps(jobs), encoding="utf-8")
        subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROUGH / "final-film" / "scripts" / "tts.ps1"),
                        "-Jobs", str(WORK / f"tts-{speaker}.json"), "-Out", str(WORK / f"tts-{speaker}-timings.json"),
                        "-Voice", "Microsoft David Desktop", "-Rate", str(rate)], check=True)
        for t in todo:
            rows[t["id"]] = (speaker, "timing voice", *save(t["id"], decode(WORK / f"tts-{t['id']}.wav")))

    write_script(takes)

    missing = [t["id"] for t in takes if t["id"] not in rows]
    assert not missing, missing
    manifest = {t["id"]: {"speaker": rows[t["id"]][0], "audio": rows[t["id"]][1], "seconds": round(rows[t["id"]][2], 2),
                          "measured_lufs": round(rows[t["id"]][3], 1), "gain_db": round(rows[t["id"]][4], 1),
                          "peak": round(rows[t["id"]][5], 3)} for t in takes}
    (ROUGH / "takes.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (WORK / "junctions.json").write_text(json.dumps({k: v for k, v in JUNCTIONS.items() if v}, indent=1), encoding="utf-8")
    print(f"\n{len(takes)} takes; long pauses shortened in {len(TIGHTENED)} of them, {sum(TIGHTENED.values()):.1f} s in all")
    for speaker in ("Ian", "Raiqah", "Afaq"):
        cut = [v for k, v in TIGHTENED.items() if manifest[k]["speaker"] == speaker]
        print(f"  {speaker:<7} {len(cut):2d} takes, {sum(cut):5.1f} s removed")
    for speaker in ("Ian", "Raiqah", "Afaq"):
        mine = [m for m in manifest.values() if m["speaker"] == speaker]
        rec = sum(m["seconds"] for m in mine if m["audio"] == "recorded")
        tts = sum(m["seconds"] for m in mine if m["audio"] != "recorded")
        print(f"  {speaker:<7} {len(mine):2d} takes  recorded {rec / 60:5.1f} min  timing voice {tts / 60:5.1f} min  (clip lengths, untrimmed)")
    for speaker in ("Ian", "Raiqah", "Afaq"):
        levels = [m["measured_lufs"] for m in manifest.values() if m["speaker"] == speaker]
        gains = [m["gain_db"] for m in manifest.values() if m["speaker"] == speaker]
        print(f"  {speaker:<7} measured {min(levels):6.1f} to {max(levels):6.1f} LUFS, gain {min(gains):+5.1f} to {max(gains):+5.1f} dB")
    print(f"  highest peak after limiting: {max(m['peak'] for m in manifest.values()):.3f}")
    after = {k: loudness(read_wav(TAKES / f"{k}.wav")) for k in manifest}
    print(f"  loudness after matching: {min(after.values()):.1f} to {max(after.values()):.1f} LUFS")


def read_wav(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768


if __name__ == "__main__":
    import sys
    write_script(draft()) if "--script-only" in sys.argv else main()
