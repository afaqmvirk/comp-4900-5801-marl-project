"""Build the final film's narration track and edit from script/final-script.txt.

1. Parse the script: segments, suggested voices, visual directions and cue phrases.
2. Fill the addendum sentences from script/addendum.json, or with --draft use a stand-in sentence.
3. Narration audio, one clip per segment:
   - default: a local Windows voice (scripts/tts.ps1), which also reports when each word starts;
   - --takes DIR: recorded takes named <segment-id>.wav (or .m4a/.mp3/.mkv); word times are then spread over
     each take in proportion to word length, which is enough for captions and cue phrases.
4. Assemble public/narration/final-master.wav and .m4a with short pauses between segments.
5. Write src/final-edit.json (segments, words, shots, captions, sections) and script/narration.md, the readable
   script with suggested voices and timings.

Run from final-film/:  <python> scripts/build_film.py [--draft] [--takes DIR] [--voice NAME] [--rate N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import wave

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "script" / "final-script.txt"
BUILD = ROOT / "build"
RATE = 24000
LEAD, GAP, SECTION_GAP, TAIL = 1.0, 0.5, 1.2, 3.0
SAPI_STRETCH = 22050 / 16000
DRAFT_SENTENCE ="We'll add that result here once the second round of tests has finished."


# ---------------------------------------------------------------------------------------------- script
def visual(d):
    kind, _, rest = d.partition(" ")
    rest = rest.strip()
    if kind == "photo":
        return {"type": "photo", "name": rest}
    if kind == "chart":
        return {"type": "chart", "name": rest}
    if kind == "maps":
        return {"type": "maps", "suite": rest}
    if kind == "card":
        parts = [p.strip() for p in rest.split("|")]
        return {"type": "card", "title": parts[0], "lines": parts[1:]}
    if kind == "proposal":
        chapter, span = rest.split()
        a, b = span.split("-")
        return {"type": "proposal", "chapter": chapter, "from": float(a), "to": float(b)}
    if kind == "replay":
        m = re.fullmatch(r"(.*)\s+ticks\s+(\d+)-(\d+)", rest)
        return {"type": "replay", "traces": m.group(1).split(), "from": int(m.group(2)), "to": int(m.group(3))}
    raise ValueError(f"unknown visual direction: {d}")


def parse(path=SCRIPT):
    segments, section, cur = [], None, None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("=="):
            sid, _, title = line[2:].partition("|")
            if title.strip():
                section = title.strip()
            cur = {"id": sid.strip(), "section": section, "voice": None, "visuals": [], "lines": [], "hold": 0.0}
            segments.append(cur)
            continue
        if cur is None:
            raise ValueError(f"text before the first segment: {line}")
        if line.startswith("voice:"):
            cur["voice"] = line[6:].strip()
        elif line.startswith(">"):
            d = line[1:].strip()
            m = re.fullmatch(r'at\s+"([^"]+)"\s+(.*)', d)
            if m:
                cur["visuals"].append({"at": m.group(1), **visual(m.group(2))})
            elif d.startswith("hold "):
                cur["hold"] = float(d.split()[1])
            else:
                cur["visuals"].append({"at": None, **visual(d)})
        else:
            cur["lines"].append(line)
    ids = [s["id"] for s in segments]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate segment ids")
    for s in segments:
        s["text"] = " ".join(s.pop("lines"))
        if not s["text"] or not s["visuals"] or s["visuals"][0]["at"] is not None:
            raise ValueError(f"segment {s['id']} needs narration and an opening visual")
    return segments


def fill(segments, draft):
    path = ROOT / "script" / "addendum.json"
    values = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for s in segments:
        def sub(m):
            key = m.group(1)
            if key in values:
                return values[key]
            if draft:
                return DRAFT_SENTENCE
            raise KeyError(f"no value for [A:{key}] in script/addendum.json (use --draft for a stand-in)")
        s["text"] = re.sub(r"\[A:([a-z0-9-]+)\]", sub, s["text"]).strip()


# ---------------------------------------------------------------------------------------------- audio
def speak(segments, voice, rate):
    tts = BUILD / "tts"
    tts.mkdir(parents=True, exist_ok=True)
    jobs = [{"id": s["id"], "text": s["text"], "wav": str(tts / f"{s['id']}.wav")} for s in segments]
    (BUILD / "tts-jobs.json").write_text(json.dumps(jobs), encoding="utf-8")
    out = BUILD / "tts-timings.json"
    subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "scripts" / "tts.ps1"),
                    "-Jobs", str(BUILD / "tts-jobs.json"), "-Out", str(out), "-Voice", voice, "-Rate", str(rate)], check=True)
    timings = json.loads(out.read_text(encoding="utf-8-sig"))
    resampled = BUILD / "tts24"
    resampled.mkdir(parents=True, exist_ok=True)
    for s in segments:
        s["clip"] = resampled / f"{s['id']}.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tts / f"{s['id']}.wav"), "-ac", "1", "-ar", str(RATE),
                        "-sample_fmt", "s16", str(s["clip"])], check=True)
        dur = duration(s["clip"])
        events = []
        for row in timings[s["id"]].strip().splitlines():
            pos, count, ms = row.split("\t")
            # The desktop voices report AudioPosition at 22.05 kHz while writing 16 kHz audio: a fixed
            # 22050/16000 stretch, measured against the clips' real pauses.
            events.append((int(pos), int(count), float(ms) / 1000 / SAPI_STRETCH))
        events.sort()
        if events and events[-1][2] > dur:
            raise ValueError(f"{s['id']}: word times run past the clip ({events[-1][2]:.2f} > {dur:.2f} s)")
        words = []
        for k, (pos, count, start) in enumerate(events):
            end = events[k + 1][2] if k + 1 < len(events) else dur
            words.append({"w": s["text"][pos:pos + count], "s": round(start, 3), "e": round(max(start + .05, end), 3)})
        s["words"], s["duration"] = words, dur


def takes(segments, folder):
    norm = BUILD / "takes"
    norm.mkdir(parents=True, exist_ok=True)
    for s in segments:
        found = [p for p in Path(folder).glob(f"{s['id']}.*") if p.suffix.lower() in (".wav", ".m4a", ".mp3", ".mkv", ".mp4", ".flac")]
        if not found:
            raise FileNotFoundError(f"no recorded take for segment {s['id']} in {folder}")
        out = norm / f"{s['id']}.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(found[0]), "-ac", "1", "-ar", str(RATE),
                        "-af", "silenceremove=start_periods=1:start_threshold=-45dB,areverse,"
                               "silenceremove=start_periods=1:start_threshold=-45dB,areverse", str(out)], check=True)
        s["clip"], s["duration"] = out, duration(out)
        tokens = [(m.group(0), m.start()) for m in re.finditer(r"\S+", s["text"])]
        total = sum(len(t) + 1 for t, _ in tokens)
        t, words = 0.15, []
        span = max(.1, s["duration"] - .3)
        for text, _ in tokens:
            d = span * (len(text) + 1) / total
            words.append({"w": text.strip('.,;:!?"()'), "s": round(t, 3), "e": round(t + d, 3)})
            t += d
        s["words"] = words


def duration(path):
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def assemble(segments):
    out = ROOT / "public" / "narration"
    out.mkdir(parents=True, exist_ok=True)
    frames, clock, prev = [], LEAD, None
    silence = lambda sec: b"\x00\x00" * int(round(sec * RATE))
    frames.append(silence(LEAD))
    for k, s in enumerate(segments):
        if k:
            gap = (SECTION_GAP if s["section"] != prev else GAP) + segments[k - 1]["hold"]
            frames.append(silence(gap))
            clock += gap
        with wave.open(str(s["clip"])) as w:
            if w.getframerate() != RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
                raise ValueError(f"{s['clip']} must be 24 kHz mono 16-bit")
            data = w.readframes(w.getnframes())
        s["start"] = round(clock, 3)
        frames.append(data)
        clock += len(data) / 2 / RATE
        prev = s["section"]
    clock += segments[-1]["hold"] + TAIL
    frames.append(silence(segments[-1]["hold"] + TAIL))
    master = out / "final-master.wav"
    with wave.open(str(master), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(b"".join(frames))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(master), "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                    "-ar", "48000", "-c:a", "aac", "-b:a", "160k", str(out / "final-master.m4a")], check=True)
    return round(clock, 3)


# ---------------------------------------------------------------------------------------------- edit
def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower().replace("’", "").replace("'", "")).split()


def cue_time(s, phrase):
    want = norm(phrase)
    toks = [(w, word) for word in s["words"] for w in norm(word["w"])]
    for i in range(len(toks)):
        if [t for t, _ in toks[i:i + len(want)]] == want:
            return s["start"] + toks[i][1]["s"]
    raise ValueError(f"cue phrase not found in {s['id']}: {phrase}")


def shots(segments, total):
    raw = []
    for k, s in enumerate(segments):
        end = segments[k + 1]["start"] if k + 1 < len(segments) else total
        times = [s["start"] if v["at"] is None else cue_time(s, v["at"]) for v in s["visuals"]]
        for j, v in enumerate(s["visuals"]):
            spec = {key: val for key, val in v.items() if key != "at"}
            raw.append({"start": round(times[j], 3), "end": round(times[j + 1] if j + 1 < len(times) else end, 3),
                        "visual": spec, "segment": s["id"]})
    merged = []
    for shot in raw:
        if merged and merged[-1]["visual"] == shot["visual"] and abs(merged[-1]["end"] - shot["start"]) < 1e-6:
            merged[-1]["end"] = shot["end"]
            merged[-1]["segments"].append(shot["segment"])
        else:
            merged.append({**{k: v for k, v in shot.items() if k != "segment"}, "segments": [shot["segment"]]})
    return merged


def captions(segments, limit=52):
    out = []
    for s in segments:
        line, words = [], s["words"]
        for k, word in enumerate(words):
            line.append(word)
            text = " ".join(w["w"] for w in line)
            nxt = words[k + 1]["w"] if k + 1 < len(words) else ""
            stop = k + 1 == len(words) or len(text) + 1 + len(nxt) > limit or (
                re.search(r"[.?!]$", word["w"]) and len(text) > 24)
            if stop:
                out.append({"start": round(s["start"] + line[0]["s"], 3), "end": round(s["start"] + line[-1]["e"] + .25, 3),
                            "text": text})
                line = []
    for a, b in zip(out, out[1:]):
        a["end"] = min(a["end"], b["start"])
    return out


def caption_words(s):
    """SAPI reports words without trailing punctuation; restore it from the text for captions."""
    pos = 0
    for word in s["words"]:
        i = s["text"].find(word["w"], pos)
        if i < 0:
            continue
        j = i + len(word["w"])
        while j < len(s["text"]) and s["text"][j] in ".,;:!?\"’'”)":
            j += 1
        word["w"] = s["text"][i:j]
        pos = j


def readable(segments, total):
    lines = ["# Final presentation: narration script", "",
             f"Runtime about {int(total // 60)} min {int(total % 60)} s with the draft voice. Each numbered block is one "
             "recording take; the suggested voice follows the proposal video's roles. Read it naturally: the timing "
             "follows whatever you record.", ""]
    section = None
    for k, s in enumerate(segments, 1):
        if s["section"] != section:
            section = s["section"]
            lines += [f"## {section}", ""]
        lines += [f"**{k}. `{s['id']}`** — {s.get('voice') or 'any'} · about {s['duration']:.0f} s", "", s["text"], ""]
    (ROOT / "script" / "narration.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draft", action="store_true", help="stand-in sentences for missing addendum results")
    ap.add_argument("--takes", help="folder of recorded takes named <segment-id>.<ext>")
    ap.add_argument("--voice", default="Microsoft David Desktop")
    ap.add_argument("--rate", type=int, default=0)
    a = ap.parse_args()
    segments = parse()
    fill(segments, a.draft)
    if a.takes:
        takes(segments, a.takes)
    else:
        speak(segments, a.voice, a.rate)
        for s in segments:
            caption_words(s)
    total = assemble(segments)
    sections = []
    for s in segments:
        if not sections or sections[-1]["title"] != s["section"]:
            sections.append({"title": s["section"], "start": s["start"]})
    edit = {"totalDuration": total, "audio": "narration/final-master.m4a", "voice": "recorded" if a.takes else a.voice,
            "draft": a.draft, "sections": sections,
            "segments": [{k: s[k] for k in ("id", "section", "voice", "text", "start", "duration", "words")} for s in segments],
            "shots": shots(segments, total), "captions": captions(segments)}
    (ROOT / "src" / "final-edit.json").write_text(json.dumps(edit, indent=1), encoding="utf-8")
    readable(segments, total)
    print(f"{len(segments)} segments, {len(edit['shots'])} shots, {len(edit['captions'])} captions, "
          f"{int(total // 60)}:{int(total % 60):02d} total")


if __name__ == "__main__":
    main()
