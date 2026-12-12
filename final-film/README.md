# Videos

A Three.js app with three pages:

| Page | Entry | What it is |
|---|---|---|
| `index.html` | `src/proposal-film.js` | Proposal video, with recorded narration |
| `final.html` | `src/final-film.js` | Final results video. Charts are drawn from the result files and it replays real frozen test missions. |
| `replay.html` | `src/replay-preview.js` | Stand-alone viewer for one replayed mission |

The 3D rule scenes are illustrations. The mission replays in `src/replay-world.js` are real test episodes from `public/traces/`.

## Run

```console
npm install
npm run dev
```

Open the printed address, then `/prelim/` for the proposal video or `/prelim/final.html` for the final video. Space plays and pauses, the left and right arrows seek, Shift + arrows jumps sections, C toggles captions and F goes fullscreen.

## Rebuild the final video

Run from this folder with the research environment (`PY` = `../research/.venv/Scripts/python.exe`):

1. `PY scripts/build_data.py` collects every number the charts show into `src/final-data.json`.
2. `PY scripts/build_film.py` turns `script/final-script.txt` into timed narration (`src/final-edit.json`, `script/narration.md`). Add `--takes <folder>` to use recorded takes named `<id>.wav`.
3. `node scripts/export-final-film.mjs` writes the 1080p MP4 to `output/final/`.

To regenerate the mission replays, run `python -m lunar.film_traces all`, then `python -m lunar.film_traces_long`, from `research/`.

## Rebuild the proposal video

Run `scripts/prepare-recorded-edit.py`, `scripts/build-recorded-audio.py` and `scripts/make-film-documents.py`, then `npm run check` and `node scripts/export-recorded-film.mjs`. The edit's cuts and word timings are in `src/proposal-edit.json`.

Photo and texture credits are in [ASSETS.md](ASSETS.md).
