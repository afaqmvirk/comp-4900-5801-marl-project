# Cooperative lunar mapping explainer

A 19:40 web explainer at https://5801.afaq.mov/prelim, built with Three.js
and plain JavaScript, with 35 timed chapters.
The first 14:15 covers the rover task, rules, communication, and scoring.
The final 5:25 covers learning, baselines, evaluation, and the plan.

## Run

```powershell
npm install
npm run dev
```

Open the printed localhost URL. Playback begins automatically. Space pauses,
arrows seek five seconds, Shift + arrows change chapters, and F opens fullscreen.
There are no on-screen controls, headers, or scene numbers. The PDF chapter index
contains clickable timestamps. Titles and diagrams dissolve between chapters.
Playback and seeking use the same clock, including movement and packets.

## Narration

Read `../output/pdf/lunar-mapping-narration.pdf` alongside the web player.
It contains a natural script, alternative speaking points, visual cues, and
matching timestamps. Rehearse and pause playback as needed for a human delivery.
There is no audio recording or embedded text-to-speech track.

```powershell
npm run export-notes
python scripts/make_narration.py
```

PDF generation requires reportlab and the local CMU font files in `public/fonts`.
All text comes from `src/content.js`. Update that file, then regenerate the PDF
so the timestamps stay in sync.

## Animation semantics

`src/simulation.js` is a small deterministic simulator used for the instructional
replays. It implements discrete movement, simultaneous conflicts and following,
forward visibility with corner occlusion, coordinate-wise radio bounds, local
maps, recipient-specific oldest-first packets, free reception, delayed forwarding,
and locked multi-step sends. `src/world.js` interpolates the states for display.

The replays use scripted actions. They are not trained-policy demonstrations,
research results, or a replacement for the proposed research environment.
Some close views show one rover as a rule excerpt. The relay uses the proposal's
12 by 8 figure and begins after R1's earlier direct upload, so its next outgoing
packet includes received records instead of its own older backlog.

The proposal's four initially shared cells remain eligible for packets under its
literal unsent-history rule. They are excluded from scored coverage. Open proposal
questions are documented in the narration PDF; the proposal itself is unchanged.

## Check and build

```powershell
npm run check
npm run build
```

Vercel builds from the `presentation` root directory and serves `dist`.
The explainer and its assets live under `/prelim`; the host root redirects there.
`vite.config.js` sets both the asset base and the nested output directory.
The earlier private Sites project identity remains in `.openai/hosting.json`
for reference. The custom-domain deployment uses Vercel.

The CMU fonts are bundled locally for playback without external font requests.
