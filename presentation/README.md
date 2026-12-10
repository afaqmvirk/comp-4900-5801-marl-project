# Lunar mapping proposal film

The current entry point is src/proposal-film.js. The finished cut uses the two
supplied video recordings and all nine edited takes from Afaq's Recording.m4a.
Runtime, source cuts, word times and per-speaker durations come from
src/proposal-edit.json. All narration is recorded. About 13 seconds of measured
internal pauses are removed; retained speech plays at natural speed.

The edit gives more time to motivation, setup, rover movement, internal map
memory and communication. Method and evaluation receive concise summaries.
Team responsibilities, course weeks 7–12 and the decision checkpoint are
omitted at the user's request, with a conclusion in their place.

The source of truth is proposal.pdf fetched from codex/lunar-mapping-proposal
at a79cc4f2c2e45920a7353e266b1e9bbc82991394. Its SHA256 is recorded in
src/proposal-edit.json and the script. public/proposal.pdf matches
../output/pdf/proposal.pdf. The older inconsistency log is superseded.

## Playback and deliverables

Run npm install and npm run dev, then open /prelim/. Click or Space starts
and pauses. Left/right seeks five seconds; Shift plus arrows changes chapter.
Captions are visible by default and burned into the exported MP4. In browser
playback, C toggles captions, A enables read-ahead and N advances to an action.
Home/End changes to the first/last chapter and F opens fullscreen. The media
clock drives every visual and caption, including after seeks and tab throttling.

Deliverables in ../output/narrated-edit/:

- lunar-mapping-final.mp4: finished 1080p film with recorded narration and
  burned captions.
- complete-script.pdf and .txt: actual edited narration, source timings and cues.
- afaq-recording-sheet.pdf: completed Afaq edited-take reference, at its existing
  filename.
- edit-decision-list.json and .csv: source cuts and timeline positions. The JSON
  also records retained audio spans, pause cuts and remapped source-word times.
- proposal-coverage-audit.txt: section coverage and discarded old claims.
- review-audio.m4a: the complete assembled narration used by the film.

Both supplied video tracks contain black frames; their speech is used with
rebuilt visuals. Ian is the speaker in Recording A, the opening recording. The
speaker in Recording B remains unconfirmed. Afaq's voice comes from
Recording.m4a. Originals remain intact. The restart near 02:15 in the previous
cut is replaced with the verified clean second take.

## Current rules and scope

The initial experiment is 64 x 64 with three rovers and a 512-step deadline.
Smaller 3D layouts are labelled illustrative rule close-ups. They use entire-map
messages, unlimited-distance clear-line radio, one-step sends, end-of-step
merging, next-step forwarding, and occupied-at-start movement blocking. There
is no wait policy action. A visual callout covers the clear 3 x 3 lander area.
The main baseline allows peer sends and uses flat new-cell reward; its peer
communication setting is also shown in a callout. Lander-only communication is
a separate comparison.

The film explains the lander's mapping goal and gives a short account of
reward terms, MAPPO, local actors and the training critic. It summarises the
flat-reward baseline, further comparisons and evaluation protocol. Detailed
equations, architecture, contingency plans, complete metric and component-study
tables, and generalisation settings remain in the written proposal. The script's
coverage appendix and proposal-coverage-audit.txt distinguish these summaries
from details omitted from the spoken edit.

The visuals favour rover actions, each rover's changing private map and map
handoffs, with sparse labels and visible captions. The opening stages moving
exploration and handoffs; the conclusion brings the rovers and their knowledge
together around the research question. These are scripted illustrations of the
proposal. They do not implement or validate the proposed exact counterfactual
computation. Map counts describe the scripted demonstration. The proposal PDF
is unedited.

## Source and rebuild

- scripts/rover-story.py: active editorial selections and visual cues. The older
  compact-story.py is historical.
- scripts/afaq-takes.json: selected source segments from Afaq's Recording.m4a.
- scripts/audio_editing.py: measured-silence detection, retained spans and
  source-word remapping through pause cuts.
- scripts/prepare-recorded-edit.py: combines source selections and actual word
  timings into the manifest and captions, and copies the authoritative proposal.
- src/proposal-content.js and proposal-timeline.js: manifest and timed cues.
- src/proposal-rules.js, proposal-simulation.js and proposal-storyboard.js:
  current semantics and scripted rule demonstrations.
- src/proposal-visuals.js: simulator-backed private maps, learning, evaluation
  and conclusion visuals. The older proposal-graphics.js is historical.
- scripts/build-recorded-audio.py: retains the measured audio spans at natural
  speed, joins quiet edges, matches loudness and concatenates exact sample counts.
- scripts/make-film-documents.py: final script and completed take-reference PDFs
  using ReportLab and bundled CMU Sans.
- scripts/review-recorded-edit.mjs: chapter sampling at 1080p and media-clock QA.
- scripts/export-recorded-film.mjs: deterministic 1080p MP4 with chapter metadata.

From presentation, run scripts/prepare-recorded-edit.py, then
scripts/build-recorded-audio.py and scripts/make-film-documents.py. The first
script loads rover-story.py and afaq-takes.json; run the preparer rather than
executing rover-story.py directly. It trims only measured pauses and remaps actual source-word times to the
retained audio spans. Then run npm run check and npm run build. Use the bundled
Python runtime for ReportLab. The browser scripts resolve Playwright/Sharp from
the Codex runtime on this Windows machine; start npm run dev before browser QA
or video export. Do not change timing or audio while an export is running.

npm run check validates current radio, packet and movement rules, relay timing,
POI rewards, duplicates, cue resolution and event bounds. npm run check:archive
retains older checks as historical regression material. Old content, timeline,
simulation and film modules are outside current playback.

## Publication

Vercel's comp5801 project historically builds this folder on
codex/prelim-explainer to dist/prelim at https://5801.afaq.mov/prelim.
This edit produces local video artifacts. Publishing requires pushing the
intended source state and verifying its deployment. The former private Sites
identity is historical. Photo and texture credits remain in ASSETS.md.
