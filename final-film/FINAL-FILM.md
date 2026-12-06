# Final results video

A copy of the proposal video's Three.js app with a new film on top: `final.html` → `src/final-film.js`.

- It reuses the proposal's 3D scenes (labelled as illustrations).
- It replays real frozen test missions in `src/replay-world.js`.
- It draws every chart from the result files (`src/final-charts.js`, data in `src/final-data.json`).
- Captions are timed to the narration.

Everything is driven by `script/final-script.txt`: narration, suggested voices, and the visual for each take.

## Rebuild

Run from this folder (`final-film/`); `PY` is `../research/.venv/Scripts/python.exe`.

1. `PY scripts/build_data.py` collects the numbers: the main study, both addenda, behaviour statistics and replay curves.
2. `PY scripts/build_film.py` speaks the script and writes `src/final-edit.json` and `script/narration.md`. It uses a local Windows voice for timing only.
3. `node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5181`, then preview at `http://127.0.0.1:5181/prelim/final.html`. Space plays, arrows seek, Shift+arrows jump sections.
4. `node scripts/export-final-film.mjs` writes `output/final/lunar-mapping-final-results.mp4` (1080p, chapter markers). It uses the installed Chrome, because Playwright's bundled headless Chromium is broken on this machine.

## Recording your own voices

`script/narration.md` lists 72 numbered takes with their ids and suggested speakers. To use your own recordings:

1. Record each take as `<id>.wav` (or `.m4a`/`.mp3`), for example `open-1.wav`, and put them in one folder.
2. Run `PY scripts/build_film.py --takes <folder>`.
3. Re-export.

Pauses are trimmed and the visuals and captions follow your timing. Word times inside a take are estimated from word lengths, which is close enough for captions and cue phrases.

## Replayed missions

`research/lunar/film_traces.py` re-runs frozen test episodes exactly as the study did and checks them against the test CSVs and `replay_check`. Re-run with `.venv/Scripts/python.exe -m lunar.film_traces all` from `research/`.

`research/lunar/film_traces_long.py` does the same for the second addendum's 1,024-step episodes (one typical test map, the tuned heuristic and both learned rewards). Run `.venv/Scripts/python.exe -m lunar.film_traces_long` after `film_traces`, which rewrites `public/traces/index.json`, then rebuild the data.
