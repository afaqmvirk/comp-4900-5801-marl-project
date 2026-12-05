// Charts, cards and map montages for the final film, drawn as SVG from src/final-data.json.
// Colour follows the reward (validated categorical set on the dark panel #071117, all pairs):
// blue = per-rover credit (the proposal's method), orange = one shared score, aqua = flat reward.
// Hand-written strategies are neutral references. Text always uses text tones, never series colours.
import data from './final-data.json' with { type: 'json' };

export const C = {method: '#3987e5', shared: '#d95926', flat: '#199e70', relay: '#8d99a1', best: '#c3ccd2',
  text: '#eef3f1', soft: '#aab9c2', muted: '#7d8b94', grid: '#1f2c35', zero: '#62727c', panel: '#071117'};
const W = 1600, H = 820;
const ease = (t, a, b) => { const p = Math.max(0, Math.min(1, (t - a) / Math.max(.001, b - a))); return p * p * (3 - 2 * p); };
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const fmt = (v, d = 1) => (Math.round(v * 10 ** d) / 10 ** d).toFixed(d);
const sign = (v, d = 1) => (v > 0 ? '+' : v < 0 ? '−' : '') + fmt(Math.abs(v), d);
const svg = body => `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img">${body}</svg>`;
const title = (t, text, sub) => `<g opacity="${ease(t, 0, .5)}"><text x="80" y="92" font-size="44" font-weight="700" fill="${C.text}">${esc(text)}</text>${sub ? `<text x="80" y="136" font-size="25" fill="${C.soft}">${esc(sub)}</text>` : ''}</g>`;
const hatch = (id, colour) => `<defs><pattern id="${id}" width="10" height="10" patternTransform="rotate(45)" patternUnits="userSpaceOnUse"><rect width="10" height="10" fill="${colour}"/><rect width="4" height="10" fill="#ffffff" opacity=".22"/></pattern></defs>`;

// Horizontal bars from zero; value labels at the bar end, names on the left.
function bars(t, {x = 80, y = 190, w = 1440, rowH = 74, max, unit = '', digits = 1, items, label = 420, delay = .4}) {
  const plot = w - label - 120, out = [];
  items.forEach((it, i) => {
    const p = ease(t, delay + .14 * i, delay + .14 * i + .9), yy = y + i * rowH, len = Math.max(4, plot * Math.min(1, it.value / max) * p);
    const fill = it.hatch ? `url(#h${i})` : it.colour;
    out.push(`${it.hatch ? hatch('h' + i, it.colour) : ''}<g opacity="${ease(t, delay + .14 * i, delay + .14 * i + .35)}">
      <text x="${x + label - 24}" y="${yy + rowH / 2 + 9}" font-size="27" text-anchor="end" fill="${C.text}">${esc(it.name)}</text>
      ${it.note ? `<text x="${x + label - 24}" y="${yy + rowH / 2 + 37}" font-size="19" text-anchor="end" fill="${C.muted}">${esc(it.note)}</text>` : ''}
      <rect x="${x + label}" y="${yy + 12}" width="${len}" height="${rowH - 24}" rx="4" fill="${fill}"/>
      <text x="${x + label + len + 16}" y="${yy + rowH / 2 + 10}" font-size="29" font-weight="700" fill="${C.text}">${fmt(it.value * p, digits)}${unit}</text></g>`);
  });
  return out.join('');
}

// Differences with 95% ranges around a zero line.
function diffs(t, {x = 80, y = 200, w = 1440, rowH = 70, lo, hi, items, label = 470, unit = '', digits = 1, delay = .4, zeroNote = ''}) {
  const left = x + label, plot = w - label - 40, X = v => left + plot * (v - lo) / (hi - lo), out = [];
  const z = X(0), bottom = y + items.length * rowH;
  out.push(`<g opacity="${ease(t, .2, .6)}"><line x1="${z}" y1="${y - 10}" x2="${z}" y2="${bottom}" stroke="${C.zero}" stroke-width="2"/>
    <text x="${z}" y="${bottom + 34}" font-size="21" text-anchor="middle" fill="${C.muted}">0${zeroNote ? ` · ${esc(zeroNote)}` : ''}</text></g>`);
  for (let v = Math.ceil(lo); v <= Math.floor(hi); v += Math.max(1, Math.round((hi - lo) / 8)))
    if (v !== 0) out.push(`<g opacity="${ease(t, .2, .6)}"><line x1="${X(v)}" y1="${y - 10}" x2="${X(v)}" y2="${bottom}" stroke="${C.grid}" stroke-width="1"/><text x="${X(v)}" y="${bottom + 34}" font-size="19" text-anchor="middle" fill="${C.muted}">${v > 0 ? '+' : ''}${v}</text></g>`);
  items.forEach((it, i) => {
    const a = delay + .18 * i, p = ease(t, a, a + .7), yy = y + i * rowH + rowH / 2, mid = X(0) + (X(it.d) - X(0)) * p;
    // Negative values are labelled left of their range so the label never sits on the zero line.
    const neg = it.d < 0, vx = neg ? X(0) + (X(it.lo) - X(0)) * p - 22 : X(0) + (X(it.hi) - X(0)) * p + 22;
    out.push(`<g opacity="${ease(t, a, a + .3)}"><text x="${left - 26}" y="${yy + 9}" font-size="26" text-anchor="end" fill="${C.text}">${esc(it.name)}</text>
      <line x1="${X(0) + (X(it.lo) - X(0)) * p}" y1="${yy}" x2="${X(0) + (X(it.hi) - X(0)) * p}" y2="${yy}" stroke="${it.colour}" stroke-width="6" stroke-linecap="round" opacity=".55"/>
      <circle cx="${mid}" cy="${yy}" r="11" fill="${it.colour}" stroke="${C.panel}" stroke-width="2"/>
      <text x="${vx}" y="${yy + 9}" font-size="25" font-weight="700" text-anchor="${neg ? 'end' : 'start'}" fill="${C.text}" opacity="${ease(t, a + .5, a + .8)}">${sign(it.d, digits)}${unit}</text></g>`);
  });
  return out.join('');
}

// Lines that draw themselves over time (x in ticks).
function lines(t, {x = 160, y = 190, w = 1130, h = 470, xmax, ymax = 100, series, drawn = 1, xlabel = '', ylabel = '', fill = null}) {
  const X = v => x + w * v / xmax, Y = v => y + h - h * v / ymax, out = [];
  for (let v = 0; v <= ymax; v += 25)
    out.push(`<line x1="${x}" y1="${Y(v)}" x2="${x + w}" y2="${Y(v)}" stroke="${C.grid}" stroke-width="1"/><text x="${x - 16}" y="${Y(v) + 7}" font-size="20" text-anchor="end" fill="${C.muted}">${v}%</text>`);
  out.push(`<text x="${x + w / 2}" y="${y + h + 56}" font-size="22" text-anchor="middle" fill="${C.soft}">${esc(xlabel)}</text>`);
  for (let v = 0; v <= xmax; v += 128) out.push(`<text x="${X(v)}" y="${y + h + 28}" font-size="19" text-anchor="middle" fill="${C.muted}">${v}</text>`);
  if (ylabel) out.push(`<text x="${x}" y="${y - 22}" font-size="22" fill="${C.soft}">${esc(ylabel)}</text>`);
  series.forEach((s, k) => {
    const n = Math.max(2, Math.round(s.points.length * Math.min(1, drawn))), pts = s.points.slice(0, n).map((v, i) => `${X(i)},${Y(100 * v)}`).join(' ');
    if (fill === k && n > 2) out.push(`<polygon points="${X(0)},${Y(0)} ${pts} ${X(n - 1)},${Y(0)}" fill="${s.colour}" opacity="${.22 * ease(t, 3, 4.5)}"/>`);
    const last = s.points[n - 1];
    out.push(`<polyline points="${pts}" fill="none" stroke="${s.colour}" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="${X(n - 1)}" cy="${Y(100 * last)}" r="8" fill="${s.colour}" stroke="${C.panel}" stroke-width="2"/>
      <text x="${X(n - 1) + 16}" y="${Y(100 * last) + (k ? 26 : -12)}" font-size="24" fill="${C.text}">${esc(s.name)}</text>`);
  });
  return out.join('');
}

function panels(t, items, {y = 230, h = 420} = {}) {
  const w = (W - 160 - 40 * (items.length - 1)) / items.length;
  return items.map((it, i) => {
    const a = .4 + .7 * i, x = 80 + i * (w + 40);
    return `<g opacity="${ease(t, a, a + .5)}"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="10" fill="#0b1820" stroke="${it.colour}" stroke-opacity=".55" stroke-width="2"/>
      <text x="${x + 34}" y="${y + 64}" font-size="27" fill="${C.soft}">${esc(it.head)}</text>
      <text x="${x + 34}" y="${y + 196}" font-size="98" font-weight="700" fill="${C.text}">${esc(it.big)}</text>
      <text x="${x + 34}" y="${y + 262}" font-size="26" fill="${C.text}">${esc(it.line1 || '')}</text>
      <text x="${x + 34}" y="${y + 302}" font-size="23" fill="${C.muted}">${esc(it.line2 || '')}</text></g>`;
  }).join('');
}

const D = data.contrasts, S = data.std64, M = data.std32, B = data.behaviour;
const curveFor = controller => Object.values(data.curves).find(c => c.controller === controller);
const ci = (cid, name, colour) => ({name, d: D[cid].d, lo: D[cid].lo, hi: D[cid].hi, colour});
const SETTINGS = {std64: 'Standard map', dense64: 'Crowded with rocks', sparse64: 'Nearly empty', grid48: 'Smaller map (48 × 48)',
  grid80: 'Bigger map (80 × 80)', team2: 'Two rovers', team4: 'Four rovers', team5: 'Five rovers'};

const CHARTS = {
  'area-explainer': t => {
    const relay = curveFor('hand:relay64'), learned = curveFor('F-full');
    if (!relay || !learned) return title(t, 'Score: the area under the curve', 'Replay traces not exported yet');
    const drawn = ease(t, .6, 9);
    return title(t, 'Score: the area under the delivered-map curve', 'Share of the map the lander has, tick by tick, in one real test mission') +
      lines(t, {xmax: 512, series: [{name: 'Learned team', colour: C.method, points: learned.coverage}, {name: 'Relay strategy', colour: C.relay, points: relay.coverage}],
        drawn, fill: 0, xlabel: 'Tick of the mission', ylabel: 'Map at the lander'}) +
      `<g opacity="${ease(t, 9.5, 10.5)}"><text x="1290" y="215" font-size="28" text-anchor="end" fill="${C.text}">Shaded area = the score</text></g>`;
  },
  'range-explainer': t => title(t, 'Every result comes with a range', '95% range: where the difference could land with other maps or other training runs') +
    diffs(t, {y: 260, rowH: 150, lo: -4, hi: 3, label: 560, items: [
      {...ci('M1-coverage_auc', 'Range excludes zero: a real difference', C.method)},
      {...ci('S2-coverage_auc', 'Range includes zero: too close to call', C.flat)}]}),
  'vs-relay': t => title(t, 'Learned team vs the hand-written relay strategy', 'Real test missions: 256 maps (64 × 64) and 256 small maps (32 × 32)') +
    bars(t, {y: 200, w: 760, label: 300, max: 60, items: [{name: 'Relay strategy', value: S['hand:relay64'].coverage_auc, colour: C.relay},
      {name: 'Learned team', value: S['F-full'].coverage_auc, colour: C.method}], rowH: 96}) +
    `<text x="80" y="420" font-size="24" fill="${C.soft}" opacity="${ease(t, .3, .8)}">Score on the full-size map</text>` +
    bars(t, {x: 840, y: 200, w: 700, label: 260, max: 100, unit: '%', delay: 1.6, items: [{name: 'Relay strategy', value: M['hand:relay32'].complete, colour: C.relay},
      {name: 'Learned team', value: M['S-full'].complete, colour: C.method}], rowH: 96}) +
    `<text x="840" y="420" font-size="24" fill="${C.soft}" opacity="${ease(t, 1.5, 2)}">Small maps finished</text>`,
  'generalization-relay': t => title(t, 'Learned team minus relay strategy, everywhere we looked', 'Score difference with its 95% range') +
    diffs(t, {y: 170, rowH: 64, lo: 0, hi: 20, items: [ci('M3', SETTINGS.std64, C.method), ...data.generalization.map(s => ci(`G-${s}-relay`, SETTINGS[s], C.method))]}),
  'lander-only': t => title(t, 'Relaying through teammates vs sending only to the lander', 'Per-rover credit, 256 full-size test maps, five training runs each') +
    bars(t, {y: 200, w: 760, label: 330, max: 60, items: [{name: 'Relays allowed', value: S['F-full'].coverage_auc, colour: C.method},
      {name: 'Lander only', value: S['F-lander'].coverage_auc, colour: C.method, hatch: true}], rowH: 96}) +
    `<text x="80" y="420" font-size="24" fill="${C.soft}" opacity="${ease(t, .3, .8)}">Score</text>` +
    bars(t, {x: 860, y: 200, w: 680, label: 260, max: 100, unit: '%', delay: 1.8, items: [{name: 'Relays allowed', value: S['F-full'].overlap, colour: C.method},
      {name: 'Lander only', value: S['F-lander'].overlap, colour: C.method, hatch: true}], rowH: 96}) +
    `<text x="860" y="420" font-size="24" fill="${C.soft}" opacity="${ease(t, 1.7, 2.2)}">Ground seen by more than one rover</text>` +
    `<text x="80" y="560" font-size="27" fill="${C.text}" opacity="${ease(t, 3, 3.6)}">Score difference ${sign(D.M4.d, 2)} (range ${sign(D.M4.lo, 2)} to ${sign(D.M4.hi, 2)}), ${D.M4.higher === D.M4.seeds ? `all ${D.M4.seeds}` : `${D.M4.higher} of ${D.M4.seeds}`} training runs higher with relays</text>`,
  'behaviour-sends': t => title(t, 'Sends per mission', 'Average over 256 test missions') +
    bars(t, {max: 160, digits: 0, items: [{name: 'Relay strategy', value: B.relay64.sends, colour: C.relay, note: `${fmt(B.relay64.useful, 0)}% carry something new`},
      {name: 'Best hand-written rule', value: B.best64.sends, colour: C.best, note: `${fmt(B.best64.useful, 0)}% carry something new`},
      {name: 'Learned: flat reward', value: B['F-flat'].sends, colour: C.flat, note: `${fmt(B['F-flat'].useful, 0)}% carry something new`},
      {name: 'Learned: shared score', value: B['F-shared'].sends, colour: C.shared, note: `${fmt(B['F-shared'].useful, 0)}% carry something new`},
      {name: 'Learned: per-rover credit', value: B['F-full'].sends, colour: C.method, note: `${fmt(B['F-full'].useful, 0)}% carry something new`},
      {name: 'Per-rover credit, CNN', value: B['F-cnn'].sends, colour: C.method, hatch: true, note: `${fmt(B['F-cnn'].useful, 0)}% carry something new`}], rowH: 92}),
  'behaviour-relay': t => title(t, 'Share of the delivered map that came through a teammate relay', 'Average over 256 test missions') +
    bars(t, {max: 60, unit: '%', items: [{name: 'Relay strategy', value: B.relay64.relay_share, colour: C.relay},
      {name: 'Best hand-written rule', value: B.best64.relay_share, colour: C.best},
      {name: 'Learned: shared score', value: B['F-shared'].relay_share, colour: C.shared},
      {name: 'Learned: per-rover credit', value: B['F-full'].relay_share, colour: C.method},
      {name: 'Per-rover credit, CNN', value: B['F-cnn'].relay_share, colour: C.method, hatch: true},
      {name: 'Lander-only radio', value: B['F-lander'].relay_share, colour: C.method, note: 'relaying switched off in training'}], rowH: 92}),
  'behaviour-overlap': t => title(t, 'Ground seen by more than one rover', 'Share of all ground the team saw · lower means less doubled-up work') +
    bars(t, {max: 80, unit: '%', items: [{name: 'Best hand-written rule', value: B.best64.overlap, colour: C.best},
      {name: 'Relay strategy', value: B.relay64.overlap, colour: C.relay},
      {name: 'Learned: shared score', value: B['F-shared'].overlap, colour: C.shared},
      {name: 'Learned: per-rover credit', value: B['F-full'].overlap, colour: C.method},
      {name: 'Per-rover credit, CNN', value: B['F-cnn'].overlap, colour: C.method, hatch: true},
      {name: 'Lander-only radio', value: B['F-lander'].overlap, colour: C.method, note: 'relaying switched off in training'}], rowH: 92}),
  'main-bars': t => title(t, 'The research question: does per-rover credit help?', 'Score on 256 fresh full-size test maps, five training runs each') +
    bars(t, {y: 210, max: 60, items: [{name: 'One shared team score', value: S['F-shared'].coverage_auc, colour: C.shared},
      {name: 'Flat point per tile', value: S['F-flat'].coverage_auc, colour: C.flat},
      {name: 'Per-rover credit + discovery bonus', note: 'the method we proposed', value: S['F-full'].coverage_auc, colour: C.method}], rowH: 110}) +
    `<g opacity="${ease(t, 2.2, 2.8)}"><text x="80" y="620" font-size="27" fill="${C.text}">Our method minus shared score: ${sign(D['M1-coverage_auc'].d, 2)} (range ${sign(D['M1-coverage_auc'].lo, 2)} to ${sign(D['M1-coverage_auc'].hi, 2)})</text>
      <text x="80" y="664" font-size="27" fill="${C.text}">Our method minus flat reward: ${sign(D['M2-coverage_auc'].d, 2)} (range ${sign(D['M2-coverage_auc'].lo, 2)} to ${sign(D['M2-coverage_auc'].hi, 2)})</text>
      <text x="80" y="708" font-size="23" fill="${C.muted}">${D['M1-coverage_auc'].higher || D['M2-coverage_auc'].higher ? `${Math.max(D['M1-coverage_auc'].higher, D['M2-coverage_auc'].higher)} of ${D['M1-coverage_auc'].seeds}` : `None of the ${D['M1-coverage_auc'].seeds}`} training runs of our method scored above either average</text></g>`,
  'small-map': t => title(t, 'On the small map, where teams finish', '256 test maps, 32 × 32, five training runs each') +
    bars(t, {y: 200, w: 760, label: 330, max: 100, unit: '%', items: [{name: 'Shared score', value: M['S-shared'].complete, colour: C.shared},
      {name: 'Flat reward', value: M['S-flat'].complete, colour: C.flat}, {name: 'Per-rover credit', value: M['S-full'].complete, colour: C.method}], rowH: 96}) +
    `<text x="80" y="520" font-size="24" fill="${C.soft}" opacity="${ease(t, .3, .8)}">Maps finished</text>` +
    bars(t, {x: 860, y: 200, w: 680, label: 230, max: 420, digits: 0, delay: 1.6, items: [{name: 'Shared score', value: M['S-shared'].steps, colour: C.shared},
      {name: 'Flat reward', value: M['S-flat'].steps, colour: C.flat}, {name: 'Per-rover credit', value: M['S-full'].steps, colour: C.method}], rowH: 96}) +
    `<text x="860" y="520" font-size="24" fill="${C.soft}" opacity="${ease(t, 1.5, 2)}">Average mission length, ticks (shorter is better)</text>`,
  factorial: t => {
    const cell = (x, y, arm, head, a) => `<g opacity="${ease(t, a, a + .5)}"><rect x="${x}" y="${y}" width="520" height="210" rx="10" fill="#0b1820" stroke="${C.grid}" stroke-width="2"/>
      <text x="${x + 30}" y="${y + 50}" font-size="23" fill="${C.soft}">${esc(head)}</text>
      <text x="${x + 30}" y="${y + 130}" font-size="64" font-weight="700" fill="${C.text}">${fmt(M[arm].complete, 1)}%</text>
      <text x="${x + 290}" y="${y + 130}" font-size="40" fill="${C.text}">${fmt(M[arm].steps, 0)} ticks</text>
      <text x="${x + 30}" y="${y + 178}" font-size="21" fill="${C.muted}">maps finished · average length</text></g>`;
    const f = name => data.factorial.find(x => x.metric === name.split(':')[0] && x.effect === name.split(':')[1]);
    const dc = f('complete:difference main effect'), ds = f('steps:difference main effect'), sc = f('complete:shaping main effect');
    return title(t, 'All four combinations, small map', 'Rows: personal credit off / on · Columns: discovery bonus off / on') +
      `<text x="390" y="215" font-size="24" text-anchor="middle" fill="${C.soft}" opacity="${ease(t, .3, .7)}">No discovery bonus</text><text x="950" y="215" font-size="24" text-anchor="middle" fill="${C.soft}" opacity="${ease(t, .3, .7)}">Discovery bonus</text>` +
      cell(130, 240, 'S-shared', 'No personal credit', .5) + cell(690, 240, 'S-shaping', 'No personal credit', .8) +
      cell(130, 480, 'S-difference', 'Personal credit', 1.1) + cell(690, 480, 'S-full', 'Personal credit', 1.4) +
      `<g opacity="${ease(t, 2.5, 3.1)}"><text x="1250" y="300" font-size="26" fill="${C.text}">Discovery bonus:</text><text x="1250" y="338" font-size="24" fill="${C.soft}">${sign(sc.d)} points finished</text><text x="1250" y="372" font-size="24" fill="${C.soft}">range includes zero</text>
      <text x="1250" y="560" font-size="26" fill="${C.text}">Personal credit:</text><text x="1250" y="598" font-size="24" fill="${C.soft}">${sign(dc.d)} points finished</text><text x="1250" y="632" font-size="24" fill="${C.soft}">${sign(ds.d, 0)} ticks per mission</text></g>`;
  },
  'team-size': t => title(t, 'Per-rover credit minus shared score, by team size', 'Score difference with its 95% range · trained with three rovers') +
    diffs(t, {y: 220, rowH: 105, lo: -5, hi: 2, items: [ci('G-team2-shared', 'Two rovers', C.method), ci('M1-coverage_auc', 'Three rovers', C.method),
      ci('G-team4-shared', 'Four rovers', C.method), ci('G-team5-shared', 'Five rovers', C.method)]}),
  pilot: t => title(t, 'A short pilot pointed the wrong way', 'Per-rover credit minus shared score, full-size map') +
    diffs(t, {y: 270, rowH: 160, lo: -4, hi: 6, label: 600, digits: 2, items: [
      {name: 'Earlier pilot: 1 million steps, simpler setup', d: data.pilot.d, lo: data.pilot.lo, hi: data.pilot.hi, colour: C.method},
      {...ci('M1-coverage_auc', 'Final study: 8.4 million steps', C.method)}]}),
  listening: t => title(t, 'Do the learned rovers use what they hear?', 'Score lost at test time, with its 95% range') +
    diffs(t, {y: 210, rowH: 100, lo: 0, hi: 8, label: 640, items: [
      ci('L-F-full-blackout', 'Received maps hidden · per-rover credit', C.method), ci('L-F-shared-blackout', 'Received maps hidden · shared score', C.shared),
      ci('L-F-full-nopeer', 'Relays switched off · per-rover credit', C.method), ci('L-F-shared-nopeer', 'Relays switched off · shared score', C.shared)]}),
  components: t => title(t, 'What each piece is worth', 'Small map, five training runs each') + panels(t, [
    {head: 'Shared map memory', big: `${sign(D['S6-coverage_auc'].d)}`, line1: 'score vs a short-term memory', line2: 'of what the rover sees now', colour: C.method},
    {head: 'The practice coach', big: `${fmt(M['S-full'].useful_send_fraction, 0)}%`, line1: `of sends useful (${fmt(M['S-ippo'].useful_send_fraction, 0)}% without)`, line2: 'score about the same', colour: C.method},
    {head: 'Free automatic sending', big: `${sign(D['S5-steps'].d, 0)}`, line1: 'ticks per mission', line2: 'an upper bound on send timing', colour: C.method}]),
  cnn: t => title(t, 'How the rover reads its map', 'Per-rover credit, full-size map: score difference, image-reading (CNN) minus simple brain') +
    diffs(t, {y: 180, rowH: 66, lo: 0, hi: 7, items: [ci('M5', SETTINGS.std64, C.method), ...data.generalization.map(s => ci(`G-${s}-cnn`, SETTINGS[s], C.method))]}) +
    `<text x="80" y="790" font-size="25" fill="${C.text}" opacity="${ease(t, 2.4, 3)}">Simple brain ${fmt(S['F-full'].coverage_auc)} → image-reading brain ${fmt(S['F-cnn'].coverage_auc)} on the standard map</text>`,
  'hand-vs-learned': t => {
    const A = data.addendum?.means?.std64 || {}, flat = A['F-cnn-flat'];
    const teams = [{name: 'Best hand-written rule', key: 'hand:best64', src: S, colour: C.best},
      ...(flat ? [{name: 'CNN, flat reward', src: {x: flat}, key: 'x', colour: C.flat, hatch: true}] : []),
      {name: 'CNN, per-rover credit', key: 'F-cnn', src: S, colour: C.method, hatch: true}];
    return title(t, 'Best learned teams vs best hand-written rule', 'Averages over 256 test maps · not a pre-registered comparison') +
      bars(t, {y: 200, w: 760, label: 330, max: 100, items: teams.map(m => ({name: m.name, value: m.src[m.key].coverage_auc, colour: m.colour, hatch: m.hatch})), rowH: 96}) +
      `<text x="80" y="520" font-size="24" fill="${C.soft}" opacity="${ease(t, .3, .8)}">Score: how much gets home, how soon</text>` +
      bars(t, {x: 840, y: 200, w: 700, label: 300, max: 100, unit: '%', delay: 2.4, items: teams.map(m => ({name: m.name, value: m.src[m.key].coverage, colour: m.colour, hatch: m.hatch})), rowH: 96}) +
      `<text x="840" y="520" font-size="24" fill="${C.soft}" opacity="${ease(t, 2.3, 2.8)}">Map delivered by the end</text>`;
  },
};

function addendumChart(name, t) {
  const A = data.addendum;
  if (!A) return title(t, 'Second round of tests', 'Results pending');
  const AD = A.contrasts, ci2 = (cid, nm, colour) => ({name: nm, d: AD[cid].d, lo: AD[cid].lo, hi: AD[cid].hi, colour});
  if (name === 'addendum-w') {
    const best = A.selection.mean_best_validation_area;
    return title(t, 'How much personal credit to mix in', `Chosen on check maps: ${A.selection.chosen_w} · then compared on the test maps`) +
      bars(t, {y: 190, w: 720, label: 280, max: 60, items: ['0.5', '0.75', '1.0'].map(w => ({name: `Mix ${w === '1.0' ? 'all' : w}`, value: 100 * best[w], colour: C.method, note: 'check maps'}))}) +
      diffs(t, {x: 820, y: 220, w: 720, label: 330, rowH: 120, lo: -5, hi: 2, delay: 2, items: [ci2('T1-coverage_auc', 'vs shared score', C.shared), ci2('T2-coverage_auc', 'vs flat reward', C.flat)]});
  }
  if (name === 'addendum-cnn')
    return title(t, 'The same image-reading brain on every side', 'Per-rover credit minus the other reward, full-size test maps') +
      diffs(t, {y: 200, rowH: 64, lo: -6, hi: 6, items: [ci2('C1-coverage_auc', 'vs shared score · standard map', C.shared), ci2('C2-coverage_auc', 'vs flat reward · standard map', C.flat),
        ...['dense64', 'sparse64', 'grid48', 'grid80', 'team2', 'team4', 'team5'].map(s => ci2(`GC-${s}`, `vs shared · ${SETTINGS[s]}`, C.shared))]});
  return title(t, 'Trained with five rovers from the start', 'Per-rover credit minus shared score, 256 test maps') +
    diffs(t, {y: 230, rowH: 115, lo: -6, hi: 4, items: [ci2('P1-coverage_auc', 'Score difference with five rovers', C.method),
      ci2('P1-overlap', 'Ground seen twice, five rovers', C.method),
      {name: 'Score gap change from three rovers', d: AD.P2.d, lo: AD.P2.lo, hi: AD.P2.hi, colour: C.method}]});
}

export function chart(name, t) {
  if (name.startsWith('addendum')) return svg(addendumChart(name, t));
  const f = CHARTS[name];
  return svg(f ? f(t) : title(t, `Missing chart: ${name}`));
}

export function card(spec, t, previous) {
  const known = previous && previous.title === spec.title ? previous.lines.length : 0;
  const lines = spec.lines.map((line, i) => {
    const a = i < known ? -1 : .5 + .45 * (i - known);
    return `<text x="80" y="${330 + i * 70}" font-size="38" fill="${C.text}" opacity="${a < 0 ? 1 : ease(t, a, a + .5)}">${esc(line)}</text>`;
  }).join('');
  const head = previous && previous.title === spec.title ? 1 : ease(t, 0, .5);
  return svg(`<text x="80" y="230" font-size="${spec.title.length > 60 ? 46 : 58}" font-weight="700" fill="${C.text}" opacity="${head}">${esc(spec.title)}</text>${lines}`);
}

export function montage(t) {
  const size = 230, gap = 28, cols = 6, x0 = (W - cols * size - (cols - 1) * gap) / 2, colour = ['#33424b', '#9aa7ae', '#e5c18f', '#87cfc8'];
  const tiles = data.maps.map((m, k) => {
    const side = Math.round(Math.sqrt(m.length)), px = size / side, x = x0 + (k % cols) * (size + gap), y = 170 + Math.floor(k / cols) * (size + gap);
    let rects = '';
    for (let i = 0; i < m.length; i++) if (m[i] !== '0') rects += `<rect x="${x + (i % side) * px}" y="${y + Math.floor(i / side) * px}" width="${px + .2}" height="${px + .2}" fill="${colour[+m[i]]}"/>`;
    return `<g opacity="${ease(t, .3 + .12 * k, .8 + .12 * k)}"><rect x="${x}" y="${y}" width="${size}" height="${size}" fill="#1a252c"/>${rects}</g>`;
  }).join('');
  return svg(`<text x="80" y="92" font-size="44" font-weight="700" fill="${C.text}" opacity="${ease(t, 0, .5)}">Fresh test maps, made after the plan was locked</text>` + tiles +
    `<text x="80" y="${170 + 2 * (size + gap) + 50}" font-size="24" fill="${C.soft}" opacity="${ease(t, 2, 2.5)}">The first 12 of 256 · rocks in grey, points of interest in sand, the lander in teal</text>`);
}
