# Cooperative lunar mapping film

A 5:00 browser film at **https://5801.afaq.mov/prelim**, built with Three.js
and plain JavaScript. It opens directly on one rover's return-versus-relay
decision. Eight chapters cover the world, controlled baseline, learning method,
experiment, fallback, component tests, and evaluation. The baseline begins at
1:00 and the learning explanation at 1:35. Separate rule walkthroughs, photo
introduction, protocol tutorials, and repeated recaps are outside the main cut.

The viewport is the picture. There are no slide titles, numbers, course labels,
transport bars, chapter menus, or speaker views. Map labels, short object callouts,
and timed spoken captions use locally bundled **CMU Sans Serif**, as does the
narration PDF. The primary composition is 1920 by 1080. Only the current
spoken line is shown by default; A optionally enables two read-ahead lines.
C hides or shows captions. The 3D world and diagrams reserve caption space.

## Run and control

```powershell
npm install
npm run dev
```

Open the printed URL. Click the picture or press Space to pause/resume.
Left/right arrows seek five seconds; Shift + arrows change chapters; N jumps to
the next action cue. Home opens the introduction, End opens evaluation, and F
or double-click toggles fullscreen. Reduced-motion preference starts paused.
The film pauses its clock while the browser tab is hidden. Skips within a scene
play the intervening motion quickly. Scene skips use a short camera glide and
dissolve, including when playback is paused.

Every visual is driven by the same seekable clock. A shot plays once and holds
its final state. Chapter changes dissolve across camera moves. Deep links such
as `/prelim#baseline@20` open a precise point inside a chapter. Clickable timings
are in the PDF, keeping the film free of navigation furniture.

## Narration

[Narration and optional speaking points](https://5801.afaq.mov/prelim/narration.pdf)
contains the new script, one chapter per page, camera cues, chapter timings,
source/image credits, and open proposal decisions. Read it separately from the
film, or follow the conversational captions on screen. There is no
recorded audio or text-to-speech track.

```powershell
npm run export-notes
python scripts/make_narration.py
Copy-Item ../output/pdf/lunar-mapping-narration.pdf public/narration.pdf
```

PDF generation uses ReportLab and `public/fonts/cmunss.ttf` / `cmunsx.ttf`.
`src/content.js` is the single source for narration and timing. Regenerate the
PDF after editing that file.

## Rendering and rule semantics

- `src/lunar-world.js`: full-screen perspective camera director, textured lunar
  terrain, soft contact shading, vehicle motion, sensing masks, fog of war,
  packet paths. Directional lunar light keeps the darker surface, with gentle
  fill and softer cast shadows to retain detail. The white grid dims during
  teaching close-ups so the sensing and packet highlights remain clear.
  Points of interest use floating warm-glowing beacons.
- `src/lunar-assets.js`: matching rover models, lander, terrain material,
  solar-cell material, subtle thermal-foil relief, bevelled body edges, decorative
  terrain relief, and reflected-ground lighting.
- `src/lunar-lines.js`: screen-space line widths for grid, sight rays, radio,
  movement outlines, turns, and packet paths. Dynamic strokes reuse GPU buffers.
- `src/annotations.js`: camera-anchored pen-style circles, curved arrows, and
  short CMU Sans callouts. Marks draw during playback and hold fully when paused.
- `src/storyboard.js`: once-only timed actions, computed through the rule simulator.
- `src/detail-content.js`: archived detailed rule narration used by regression
  checks. These excerpts do not lengthen the main film.
- `src/research-content.js`: archived 15-minute research cut, also outside main
  playback. Retired cues remain available for focused regression checks.
- `src/focus.js`: narration-selected subjects and actual peer-only reception
  highlights. Matching ground halos and subdued teammates resolve references
  such as "this rover" without extra explanatory text.
- `src/simulation.js` and `src/rules.js`: exact visibility and corner occlusion,
  square radio bounds, simultaneous movement conflicts, private maps,
  recipient-specific oldest-first packets, automatic reception, end-of-step
  delivery, next-step forwarding, and locked multi-step sends.
- `src/overlays.js`: photographs, actual private/lander map records, small action
  glyphs, training diagram, and clearly illustrative coverage curves.
- `src/communication.js`: real packet contents, separate peer and lander map
  updates, and a shared coordinate followed through consecutive deliveries.
- `src/research.js`: caption-aligned baseline, delayed-credit and PPO diagrams,
  scripted reference policies, matched budgets, fallback paths, component tests,
  and evaluation design. No diagram presents invented experimental results.

These are scripted demonstrations, not learned policies or research results.
The 16-by-16 assembly layout is illustrative, not an accepted generator output.
Some close-ups reposition vehicles or hide others to isolate a rule. The relay
uses the proposal's 12-by-8 example after Rover 1 has already uploaded its older
records. A POI can be seen before crossing; it earns ordinary mapping credit
only at first correct lander receipt. The duplicate example begins after
R2 has received the same packet; its later upload contains no fresh records.
Incoming packets in the actions and rover-view examples reveal genuinely new cells.

Shared starting records remain packet-eligible under the proposal's literal
unsent-history wording, while excluded from coverage. Unresolved protocol and
experiment choices remain in the proposal log and PDF. This explainer does not
silently change the research proposal.
The external IR² adaptation is explicitly a candidate to assess in pilots,
with sensing, action, protocol, and scoring differences still to reconcile;
it is not a replacement for the proposal's controlled main baseline.

## Check, build, and publish

```powershell
npm run check
npm run build
```

Checks cover the rules and the actual film choreography, including POI credit,
relay timing, receiving while moving, collision examples, radio obstruction,
story order, narration density, event bounds, and final-state holds. Lesson
checks also verify zero-credit duplicates, useful reception while moving,
caption-aligned row reveals, relay arrivals, and training/evaluation transitions.

Vercel's `comp5801` project builds from `presentation` on the production branch
`codex/prelim-explainer`. Build output is `dist/prelim`. The host root redirects
to `/prelim`; all asset paths use that base. Pushing this branch triggers the
connected Git deployment. Verify the target commit, custom-domain assets, PDF,
and rendered browser state after publishing.

Photograph credits and the generated material's complete prompt are in
[ASSETS.md](ASSETS.md). The previous private Sites identity is retained in
`.openai/hosting.json` only as historical configuration.
