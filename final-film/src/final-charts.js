// Charts, cards and map montages for the final film, drawn as SVG from src/final-data.json.
// Colour follows the reward (validated categorical set on the dark panel #071117, all pairs):
// blue = difference rewards + shaping (the proposal's method), orange = shared team reward, aqua = flat reward.
// Hand-coded heuristics are neutral references. Text always uses text tones, never series colours.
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

// Before and after on one scale: an open circle at the first value, a filled circle at the second.
function shifts(t, {x = 80, y = 230, w = 760, rowH = 150, lo, hi, step = 2, items, delay = .4, axis = '', before = '', after = ''}) {
  const X = v => x + w * (v - lo) / (hi - lo), bottom = y + items.length * rowH, out = [];
  for (let v = lo; v <= hi; v += step)
    out.push(`<g opacity="${ease(t, .2, .6)}"><line x1="${X(v)}" y1="${y}" x2="${X(v)}" y2="${bottom}" stroke="${C.grid}" stroke-width="1"/><text x="${X(v)}" y="${bottom + 30}" font-size="19" text-anchor="middle" fill="${C.muted}">${v}</text></g>`);
  out.push(`<g opacity="${ease(t, .2, .6)}"><text x="${x + w / 2}" y="${bottom + 64}" font-size="22" text-anchor="middle" fill="${C.soft}">${esc(axis)}</text>
    <circle cx="${x + 10}" cy="${y - 28}" r="9" fill="${C.panel}" stroke="${C.soft}" stroke-width="3"/><text x="${x + 30}" y="${y - 20}" font-size="22" fill="${C.soft}">${esc(before)}</text>
    <circle cx="${x + 330}" cy="${y - 28}" r="10" fill="${C.soft}"/><text x="${x + 350}" y="${y - 20}" font-size="22" fill="${C.soft}">${esc(after)}</text></g>`);
  items.forEach((it, i) => {
    const a = delay + .6 * i, p = ease(t, a + .5, a + 1.5), yy = y + i * rowH + rowH / 2 + 14, x1 = X(it.from), x2 = x1 + (X(it.to) - x1) * p;
    out.push(`<g opacity="${ease(t, a, a + .4)}"><text x="${x}" y="${yy - 36}" font-size="27" fill="${C.text}">${esc(it.name)}</text>
      <line x1="${x1}" y1="${yy}" x2="${x2}" y2="${yy}" stroke="${it.colour}" stroke-width="5"/>
      <circle cx="${x1}" cy="${yy}" r="11" fill="${C.panel}" stroke="${it.colour}" stroke-width="4"/>
      <circle cx="${x2}" cy="${yy}" r="12" fill="${it.colour}" stroke="${C.panel}" stroke-width="2" opacity="${p}"/>
      <text x="${x1 - 18}" y="${yy + 8}" font-size="23" text-anchor="end" fill="${C.soft}">${fmt(it.from)}</text>
      <text x="${X(it.to) + 22}" y="${yy + 9}" font-size="26" font-weight="700" fill="${C.text}" opacity="${ease(t, a + 1.3, a + 1.7)}">${fmt(it.to)} (${sign(it.to - it.from)})</text></g>`);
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
const SETTINGS = {std64: 'Standard (64 × 64)', dense64: 'Dense hazards (25%)', sparse64: 'Sparse hazards (8%)', grid48: 'Smaller map (48 × 48)',
  grid80: 'Larger map (80 × 80)', team2: 'Two rovers', team4: 'Four rovers', team5: 'Five rovers'};

// Inline maths: x_{i} and x^{2} become sub/superscripts.
const math = s => esc(s).replace(/_\{([^}]*)\}/g, '<tspan baseline-shift="sub" font-size="68%">$1</tspan>')
  .replace(/\^\{([^}]*)\}/g, '<tspan baseline-shift="super" font-size="68%">$1</tspan>');

// A titled box with rows of text: rows are strings, or {text, muted}.
function box(t, {x, y, w, h, colour, a, head, rows, size = 26, gap = 50}) {
  return `<g opacity="${ease(t, a, a + .5)}"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="12" fill="#0b1820" stroke="${colour}" stroke-opacity=".7" stroke-width="2"/>
    <text x="${x + 32}" y="${y + 56}" font-size="30" font-weight="700" fill="${C.text}">${esc(head)}</text>
    ${rows.map((r, i) => `<text x="${x + 32}" y="${y + 112 + i * gap}" font-size="${size}" fill="${r.muted ? C.muted : C.text}">${math(r.text ?? r)}</text>`).join('')}</g>`;
}

// Validation learning curves: mean across seeds with ±1 SD bands, drawn over time.
function trainingCurves(t) {
  const V = data.validation_curves, every = 524288;
  const series = [{key: 'F-shared', name: 'Shared team reward', colour: C.shared}, {key: 'F-flat', name: 'Flat reward', colour: C.flat},
    {key: 'F-full', name: 'Difference rewards + shaping (ours)', colour: C.method}].filter(s => V[s.key]);
  const n = Math.min(...series.map(s => V[s.key].mean.length)), xmax = (n - 1) * every, ymin = 25, ymax = 55;
  const x0 = 170, y0 = 220, w = 1150, h = 450, X = s => x0 + w * s / xmax, Y = v => y0 + h - h * (v - ymin) / (ymax - ymin);
  const drawn = ease(t, .8, 8), k = Math.max(2, Math.round(1 + (n - 1) * drawn)), out = [];
  for (let v = ymin; v <= ymax; v += 5)
    out.push(`<line x1="${x0}" y1="${Y(v)}" x2="${x0 + w}" y2="${Y(v)}" stroke="${C.grid}" stroke-width="1"/><text x="${x0 - 16}" y="${Y(v) + 7}" font-size="20" text-anchor="end" fill="${C.muted}">${v}%</text>`);
  for (let m = 0; m <= 8; m += 2) out.push(`<text x="${X(m * 1e6)}" y="${y0 + h + 30}" font-size="20" text-anchor="middle" fill="${C.muted}">${m} M</text>`);
  out.push(`<text x="${x0 + w / 2}" y="${y0 + h + 66}" font-size="22" text-anchor="middle" fill="${C.soft}">Environment steps of training</text>`,
    `<text x="${x0}" y="${y0 - 22}" font-size="22" fill="${C.soft}">Coverage AUC on validation maps</text>`);
  series.forEach((s, i) => out.push(`<g opacity="${ease(t, .2 + .15 * i, .6 + .15 * i)}">
    <line x1="${x0 + 420 + [0, 260, 470][i]}" y1="${y0 - 30}" x2="${x0 + 452 + [0, 260, 470][i]}" y2="${y0 - 30}" stroke="${s.colour}" stroke-width="5"/>
    <text x="${x0 + 462 + [0, 260, 470][i]}" y="${y0 - 22}" font-size="22" fill="${C.text}">${esc(s.name)}</text></g>`));
  const ends = [];
  for (const s of series) {
    const m = V[s.key].mean.slice(0, k), sd = V[s.key].sd.slice(0, k);
    const upper = m.map((v, i) => `${X(i * every)},${Y(v + sd[i])}`), lower = m.map((v, i) => `${X(i * every)},${Y(v - sd[i])}`).reverse();
    out.push(`<polygon points="${upper.join(' ')} ${lower.join(' ')}" fill="${s.colour}" opacity=".2"/>`,
      `<polyline points="${m.map((v, i) => `${X(i * every)},${Y(v)}`).join(' ')}" fill="none" stroke="${s.colour}" stroke-width="4" stroke-linejoin="round"/>`,
      `<circle cx="${X((k - 1) * every)}" cy="${Y(m[k - 1])}" r="7" fill="${s.colour}" stroke="${C.panel}" stroke-width="2"/>`);
    ends.push({y: Y(m[k - 1]), v: m[k - 1], colour: s.colour});
  }
  ends.sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 30);
  out.push(`<g opacity="${ease(t, 7.6, 8.4)}">${ends.map(e => `<text x="${x0 + w + 20}" y="${e.y + 8}" font-size="26" font-weight="700" fill="${C.text}">${fmt(e.v)}</text>
    <rect x="${x0 + w + 84}" y="${e.y - 4}" width="18" height="8" rx="2" fill="${e.colour}"/>`).join('')}</g>`);
  const u = V['F-full'].mean[0];
  out.push(`<g opacity="${ease(t, 1.2, 1.8)}"><text x="${X(0) + 22}" y="${Y(u) - 10}" font-size="22" fill="${C.soft}">Untrained policy: ${fmt(u, 0)}%</text></g>`);
  return title(t, 'Training curves', `Mean of 5 seeds, ±1 SD shaded · evaluated every ${every.toLocaleString('en-US')} steps · 64 × 64`) + out.join('');
}

const CHARTS = {
  // Course and authors from proposal.tex.
  'title-card': t => `<g opacity="${ease(t, .2, .9)}"><text x="80" y="250" font-size="30" fill="${C.soft}">COMP 4900 / COMP 5801 · Final results</text>
    <text x="80" y="350" font-size="62" font-weight="700" fill="${C.text}">Difference-Reward MAPPO</text>
    <text x="80" y="428" font-size="62" font-weight="700" fill="${C.text}">for Credit Assignment in Cooperative Lunar Mapping</text></g>
    <g opacity="${ease(t, 1, 1.7)}"><line x1="80" y1="486" x2="380" y2="486" stroke="${C.method}" stroke-width="4"/>
    <text x="80" y="560" font-size="36" fill="${C.text}">Afaq Virk · Ian Abcarius · Raiqah Islam</text>
    <text x="80" y="612" font-size="26" fill="${C.muted}">Carleton University · December 2026</text></g>`,
  // Settings from the runs' run.json (lunar.proposal_train / advised2 / mapnet) and METHODS.md.
  methods: t => title(t, 'MAPPO: centralized training, decentralized execution', 'One actor shared by every rover · the critic is used only during training') +
    box(t, {x: 80, y: 180, w: 700, h: 360, colour: C.method, a: .4, head: 'Actor (policy) · shared weights, no rover ID', rows: [
      'Input: 96 features of the rover’s own map', '+ suggested actions from 3 frontier planners', 'MLP: 2 layers × 64 units, tanh',
      'Output: left · right · forward · broadcast', {text: 'Runs on each rover at test time', muted: true}]}) +
    box(t, {x: 820, y: 180, w: 700, h: 360, colour: C.soft, a: 1.2, head: 'Centralized critic · training only', rows: [
      'Input: actor inputs + 46 privileged features', {text: 'true map, all rover positions, team knowledge', muted: true},
      'MLP: 2 layers × 128 units, tanh', 'Output: value estimate V(s)', {text: 'Used to compute advantages (GAE)', muted: true}]}) +
    box(t, {x: 80, y: 575, w: 1440, h: 215, colour: C.grid, a: 2, head: 'Training', size: 24, gap: 44, rows: [
      'PPO, clip 0.2 · GAE γ = 0.99, λ = 0.95 · Adam, learning rate 5×10^{−4} decayed to 0 · entropy 0.01 → 0.001',
      '64 parallel episodes × 32-step rollouts · 4 epochs · minibatch 1,024 · 8.4 M environment steps per run · 5 seeds',
      {text: 'CNN variant: two 3-layer conv encoders (17 × 17 local crop, 16 × 16 whole-map summary) replace the 96 features', muted: true}]}),
  // Reward definitions from METHODS.md and native/sim.cpp; weights from run.json (weight 0.75, gamma 0.99).
  'reward-formulas': t => {
    const row = (y, a, label, formula, note, colour) => `<g opacity="${ease(t, a, a + .5)}"><rect x="80" y="${y - 40}" width="8" height="${note ? 78 : 52}" rx="3" fill="${colour}"/>
      <text x="112" y="${y}" font-size="27" fill="${C.soft}">${esc(label)}</text>
      <text x="520" y="${y}" font-size="31" fill="${C.text}">${math(formula)}</text>
      ${note ? `<text x="520" y="${y + 34}" font-size="21" fill="${C.muted}">${math(note)}</text>` : ''}</g>`;
    return title(t, 'The rewards we compared', 'C = cells that reach the lander at this step · T = 512 steps · U = all reachable cells') +
      row(220, .4, 'Shared team reward', 'r_{t} = Σ_{c ∈ C} [1 + 0.05(1 − t/T) + 5·POI(c)] + 0.1|U| on completion', 'one point per delivered cell, an early-delivery bonus, extra for points of interest', C.shared) +
      row(335, 1, 'Flat reward', 'r_{t} = |C|', '', C.flat) +
      row(430, 1.6, 'Difference reward', 'D_{i,t} = G(z) − G(z^{−i})', 'z^{−i}: the same episode with rover i’s observations and messages removed', C.method) +
      row(545, 2.2, 'Potential-based shaping', 'F_{i,t} = γ Φ_{i}(s_{t}) − Φ_{i}(s_{t−1}),   γ = 0.99', 'Φ_{i} = 0.25 × value of cells rover i knows that the lander does not', C.method) +
      `<g opacity="${ease(t, 2.9, 3.4)}"><rect x="80" y="630" width="1440" height="120" rx="12" fill="#0b1820" stroke="${C.method}" stroke-width="2"/>
      <text x="112" y="702" font-size="27" fill="${C.soft}">Our method, rover i</text>
      <text x="520" y="704" font-size="36" font-weight="700" fill="${C.text}">${math('r_{i,t} = 0.25 r_{t} + 0.75 D_{i,t} + F_{i,t}')}</text></g>`;
  },
  'training-curves': trainingCurves,
  'area-explainer': t => {
    const relay = curveFor('hand:relay64'), learned = curveFor('F-full');
    if (!relay || !learned) return title(t, 'Coverage AUC', 'Replay traces not exported yet');
    const drawn = ease(t, .6, 9);
    return title(t, 'Coverage AUC: area under the delivered-coverage curve', 'Fraction of the map at the lander at each step, in one real test episode') +
      lines(t, {xmax: 512, series: [{name: 'MAPPO (ours)', colour: C.method, points: learned.coverage}, {name: 'Relay heuristic', colour: C.relay, points: relay.coverage}],
        drawn, fill: 0, xlabel: 'Time step', ylabel: 'Map at the lander'}) +
      `<g opacity="${ease(t, 9.5, 10.5)}"><text x="1290" y="215" font-size="28" text-anchor="end" fill="${C.text}">Shaded area = coverage AUC</text></g>`;
  },
  'range-explainer': t => title(t, 'Every comparison has a 95% confidence interval', 'Bootstrapped over test maps and training seeds') +
    diffs(t, {y: 260, rowH: 150, lo: -4, hi: 3, label: 560, items: [
      {...ci('M1-coverage_auc', 'Interval excludes zero: a real difference', C.method)},
      {...ci('S2-coverage_auc', 'Interval includes zero: inconclusive', C.flat)}]}),
  'vs-relay': t => title(t, 'MAPPO vs the relay heuristic', 'Test episodes: 256 maps at 64 × 64 and 256 maps at 32 × 32') +
    bars(t, {y: 200, w: 760, label: 300, max: 60, items: [{name: 'Relay heuristic', value: S['hand:relay64'].coverage_auc, colour: C.relay},
      {name: 'MAPPO (ours)', value: S['F-full'].coverage_auc, colour: C.method}], rowH: 96}) +
    `<text x="80" y="420" font-size="24" fill="${C.soft}" opacity="${ease(t, .3, .8)}">Coverage AUC, 64 × 64</text>` +
    bars(t, {x: 840, y: 200, w: 700, label: 260, max: 100, unit: '%', delay: 1.6, items: [{name: 'Relay heuristic', value: M['hand:relay32'].complete, colour: C.relay},
      {name: 'MAPPO (ours)', value: M['S-full'].complete, colour: C.method}], rowH: 96}) +
    `<text x="840" y="420" font-size="24" fill="${C.soft}" opacity="${ease(t, 1.5, 2)}">Completion rate, 32 × 32</text>`,
  'generalization-relay': t => title(t, 'MAPPO minus relay heuristic, by test setting', 'Coverage AUC difference with 95% confidence interval') +
    diffs(t, {y: 170, rowH: 64, lo: 0, hi: 20, items: [ci('M3', SETTINGS.std64, C.method), ...data.generalization.map(s => ci(`G-${s}-relay`, SETTINGS[s], C.method))]}),
  'lander-only': t => title(t, 'Relays through teammates vs lander-only communication', 'Difference rewards + shaping · 256 test maps (64 × 64) · 5 seeds each') +
    bars(t, {y: 200, w: 760, label: 330, max: 60, items: [{name: 'With relays', value: S['F-full'].coverage_auc, colour: C.method},
      {name: 'Lander only', value: S['F-lander'].coverage_auc, colour: C.method, hatch: true}], rowH: 96}) +
    `<text x="80" y="420" font-size="24" fill="${C.soft}" opacity="${ease(t, .3, .8)}">Coverage AUC</text>` +
    bars(t, {x: 860, y: 200, w: 680, label: 260, max: 100, unit: '%', delay: 1.8, items: [{name: 'With relays', value: S['F-full'].overlap, colour: C.method},
      {name: 'Lander only', value: S['F-lander'].overlap, colour: C.method, hatch: true}], rowH: 96}) +
    `<text x="860" y="420" font-size="24" fill="${C.soft}" opacity="${ease(t, 1.7, 2.2)}">Overlap: cells seen by 2+ rovers</text>` +
    `<text x="80" y="560" font-size="27" fill="${C.text}" opacity="${ease(t, 3, 3.6)}">Coverage AUC difference ${sign(D.M4.d, 2)} (95% CI ${sign(D.M4.lo, 2)} to ${sign(D.M4.hi, 2)}), ${D.M4.higher === D.M4.seeds ? `all ${D.M4.seeds}` : `${D.M4.higher} of ${D.M4.seeds}`} seeds higher with relays</text>`,
  'behaviour-sends': t => title(t, 'Broadcasts per episode', 'Mean over 256 test episodes (64 × 64)') +
    bars(t, {max: 160, digits: 0, items: [{name: 'Relay heuristic', value: B.relay64.sends, colour: C.relay, note: `${fmt(B.relay64.useful, 0)}% carry new cells`},
      {name: 'Tuned heuristic', value: B.best64.sends, colour: C.best, note: `${fmt(B.best64.useful, 0)}% carry new cells`},
      {name: 'MAPPO · flat reward', value: B['F-flat'].sends, colour: C.flat, note: `${fmt(B['F-flat'].useful, 0)}% carry new cells`},
      {name: 'MAPPO · shared reward', value: B['F-shared'].sends, colour: C.shared, note: `${fmt(B['F-shared'].useful, 0)}% carry new cells`},
      {name: 'MAPPO · difference + shaping', value: B['F-full'].sends, colour: C.method, note: `${fmt(B['F-full'].useful, 0)}% carry new cells`},
      {name: 'CNN · difference + shaping', value: B['F-cnn'].sends, colour: C.method, hatch: true, note: `${fmt(B['F-cnn'].useful, 0)}% carry new cells`}], rowH: 92}),
  'behaviour-relay': t => title(t, 'Share of delivered cells that arrived through a teammate relay', 'Mean over 256 test episodes (64 × 64)') +
    bars(t, {max: 60, unit: '%', items: [{name: 'Relay heuristic', value: B.relay64.relay_share, colour: C.relay},
      {name: 'Tuned heuristic', value: B.best64.relay_share, colour: C.best},
      {name: 'MAPPO · shared reward', value: B['F-shared'].relay_share, colour: C.shared},
      {name: 'MAPPO · difference + shaping', value: B['F-full'].relay_share, colour: C.method},
      {name: 'CNN · difference + shaping', value: B['F-cnn'].relay_share, colour: C.method, hatch: true},
      {name: 'Lander-only communication', value: B['F-lander'].relay_share, colour: C.method, note: 'relays disabled in training'}], rowH: 92}),
  'behaviour-overlap': t => title(t, 'Overlap: share of observed cells seen by more than one rover', 'Mean over 256 test episodes (64 × 64) · lower means less redundant exploration') +
    bars(t, {max: 80, unit: '%', items: [{name: 'Tuned heuristic', value: B.best64.overlap, colour: C.best},
      {name: 'Relay heuristic', value: B.relay64.overlap, colour: C.relay},
      {name: 'MAPPO · shared reward', value: B['F-shared'].overlap, colour: C.shared},
      {name: 'MAPPO · difference + shaping', value: B['F-full'].overlap, colour: C.method},
      {name: 'CNN · difference + shaping', value: B['F-cnn'].overlap, colour: C.method, hatch: true},
      {name: 'Lander-only communication', value: B['F-lander'].overlap, colour: C.method, note: 'relays disabled in training'}], rowH: 92}),
  'main-bars': t => title(t, 'Research question: do difference rewards + shaping help?', 'Coverage AUC on 256 test maps (64 × 64) · 5 seeds each') +
    bars(t, {y: 210, max: 60, items: [{name: 'Shared team reward', value: S['F-shared'].coverage_auc, colour: C.shared},
      {name: 'Flat reward', value: S['F-flat'].coverage_auc, colour: C.flat},
      {name: 'Difference rewards + shaping', note: 'our proposed method', value: S['F-full'].coverage_auc, colour: C.method}], rowH: 110}) +
    `<g opacity="${ease(t, 2.2, 2.8)}"><text x="80" y="620" font-size="27" fill="${C.text}">Ours minus shared reward: ${sign(D['M1-coverage_auc'].d, 2)} (95% CI ${sign(D['M1-coverage_auc'].lo, 2)} to ${sign(D['M1-coverage_auc'].hi, 2)})</text>
      <text x="80" y="664" font-size="27" fill="${C.text}">Ours minus flat reward: ${sign(D['M2-coverage_auc'].d, 2)} (95% CI ${sign(D['M2-coverage_auc'].lo, 2)} to ${sign(D['M2-coverage_auc'].hi, 2)})</text>
      <text x="80" y="708" font-size="23" fill="${C.muted}">${D['M1-coverage_auc'].higher || D['M2-coverage_auc'].higher ? `${Math.max(D['M1-coverage_auc'].higher, D['M2-coverage_auc'].higher)} of ${D['M1-coverage_auc'].seeds}` : `None of the ${D['M1-coverage_auc'].seeds}`} seeds of our method scored above either baseline mean</text></g>`,
  'small-map': t => title(t, '32 × 32 maps, where episodes can complete', '256 test maps · 5 seeds each') +
    bars(t, {y: 200, w: 760, label: 330, max: 100, unit: '%', items: [{name: 'Shared reward', value: M['S-shared'].complete, colour: C.shared},
      {name: 'Flat reward', value: M['S-flat'].complete, colour: C.flat}, {name: 'Difference + shaping', value: M['S-full'].complete, colour: C.method}], rowH: 96}) +
    `<text x="80" y="520" font-size="24" fill="${C.soft}" opacity="${ease(t, .3, .8)}">Completion rate</text>` +
    bars(t, {x: 860, y: 200, w: 680, label: 230, max: 420, digits: 0, delay: 1.6, items: [{name: 'Shared reward', value: M['S-shared'].steps, colour: C.shared},
      {name: 'Flat reward', value: M['S-flat'].steps, colour: C.flat}, {name: 'Difference + shaping', value: M['S-full'].steps, colour: C.method}], rowH: 96}) +
    `<text x="860" y="520" font-size="24" fill="${C.soft}" opacity="${ease(t, 1.5, 2)}">Mean episode length in steps (lower is better)</text>`,
  factorial: t => {
    const cell = (x, y, arm, head, a) => `<g opacity="${ease(t, a, a + .5)}"><rect x="${x}" y="${y}" width="520" height="210" rx="10" fill="#0b1820" stroke="${C.grid}" stroke-width="2"/>
      <text x="${x + 30}" y="${y + 50}" font-size="23" fill="${C.soft}">${esc(head)}</text>
      <text x="${x + 30}" y="${y + 130}" font-size="64" font-weight="700" fill="${C.text}">${fmt(M[arm].complete, 1)}%</text>
      <text x="${x + 290}" y="${y + 130}" font-size="40" fill="${C.text}">${fmt(M[arm].steps, 0)} steps</text>
      <text x="${x + 30}" y="${y + 178}" font-size="21" fill="${C.muted}">completion rate · mean episode length</text></g>`;
    const f = name => data.factorial.find(x => x.metric === name.split(':')[0] && x.effect === name.split(':')[1]);
    const dc = f('complete:difference main effect'), ds = f('steps:difference main effect'), sc = f('complete:shaping main effect');
    return title(t, '2 × 2 ablation on 32 × 32 maps', 'Rows: difference rewards off / on · Columns: shaping off / on') +
      `<text x="390" y="215" font-size="24" text-anchor="middle" fill="${C.soft}" opacity="${ease(t, .3, .7)}">No shaping</text><text x="950" y="215" font-size="24" text-anchor="middle" fill="${C.soft}" opacity="${ease(t, .3, .7)}">Shaping</text>` +
      cell(130, 240, 'S-shared', 'Shared reward', .5) + cell(690, 240, 'S-shaping', 'Shared reward + shaping', .8) +
      cell(130, 480, 'S-difference', 'Difference rewards', 1.1) + cell(690, 480, 'S-full', 'Difference rewards + shaping', 1.4) +
      `<g opacity="${ease(t, 2.5, 3.1)}"><text x="1250" y="300" font-size="26" fill="${C.text}">Shaping:</text><text x="1250" y="338" font-size="24" fill="${C.soft}">${sign(sc.d)} pts completion</text><text x="1250" y="372" font-size="24" fill="${C.soft}">CI includes zero</text>
      <text x="1250" y="560" font-size="26" fill="${C.text}">Difference rewards:</text><text x="1250" y="598" font-size="24" fill="${C.soft}">${sign(dc.d)} pts completion</text><text x="1250" y="632" font-size="24" fill="${C.soft}">${sign(ds.d, 0)} steps per episode</text></g>`;
  },
  'team-size': t => title(t, 'Difference + shaping minus shared reward, by team size', 'Coverage AUC difference with 95% CI · trained with three rovers') +
    diffs(t, {y: 220, rowH: 105, lo: -5, hi: 2, items: [ci('G-team2-shared', 'Two rovers', C.method), ci('M1-coverage_auc', 'Three rovers', C.method),
      ci('G-team4-shared', 'Four rovers', C.method), ci('G-team5-shared', 'Five rovers', C.method)]}),
  pilot: t => title(t, 'The pilot pointed the wrong way', 'Difference + shaping minus shared reward · coverage AUC, 64 × 64') +
    diffs(t, {y: 270, rowH: 160, lo: -4, hi: 6, label: 600, digits: 2, items: [
      {name: 'Pilot: 1 M steps, earlier training setup', d: data.pilot.d, lo: data.pilot.lo, hi: data.pilot.hi, colour: C.method},
      {...ci('M1-coverage_auc', 'Final study: 8.4 M steps', C.method)}]}),
  listening: t => title(t, 'Do the policies use received messages?', 'Coverage AUC lost at test time, with 95% CI') +
    diffs(t, {y: 210, rowH: 100, lo: 0, hi: 8, label: 640, items: [
      ci('L-F-full-blackout', 'Received maps hidden · difference + shaping', C.method), ci('L-F-shared-blackout', 'Received maps hidden · shared reward', C.shared),
      ci('L-F-full-nopeer', 'Relays disabled · difference + shaping', C.method), ci('L-F-shared-nopeer', 'Relays disabled · shared reward', C.shared)]}),
  components: t => title(t, 'Ablations on 32 × 32 maps', '5 seeds each') + panels(t, [
    {head: 'Accumulated map as input', big: `${sign(D['S6-coverage_auc'].d)}`, line1: 'coverage AUC vs current view', line2: 'plus a GRU memory', colour: C.method},
    {head: 'Centralized critic', big: `${fmt(M['S-full'].useful_send_fraction, 0)}%`, line1: `useful broadcasts (IPPO: ${fmt(M['S-ippo'].useful_send_fraction, 0)}%)`, line2: 'coverage AUC about the same', colour: C.method},
    {head: 'Automatic broadcast every step', big: `${sign(D['S5-steps'].d, 0)}`, line1: 'steps per episode', line2: 'upper bound on broadcast timing', colour: C.method}]),
  cnn: t => title(t, 'CNN actor vs MLP actor', 'Difference + shaping · coverage AUC difference (CNN minus MLP) with 95% CI') +
    diffs(t, {y: 180, rowH: 66, lo: 0, hi: 7, items: [ci('M5', SETTINGS.std64, C.method), ...data.generalization.map(s => ci(`G-${s}-cnn`, SETTINGS[s], C.method))]}) +
    `<text x="80" y="790" font-size="25" fill="${C.text}" opacity="${ease(t, 2.4, 3)}">MLP ${fmt(S['F-full'].coverage_auc)} → CNN ${fmt(S['F-cnn'].coverage_auc)} coverage AUC on the standard test set</text>`,
  'hand-vs-learned': t => {
    const A = data.addendum?.means?.std64 || {}, flat = A['F-cnn-flat'];
    const teams = [{name: 'Tuned heuristic', key: 'hand:best64', src: S, colour: C.best},
      ...(flat ? [{name: 'CNN · flat reward', src: {x: flat}, key: 'x', colour: C.flat, hatch: true}] : []),
      {name: 'CNN · difference + shaping', key: 'F-cnn', src: S, colour: C.method, hatch: true}];
    return title(t, 'Best MAPPO policies vs the tuned heuristic', 'Means over 256 test maps (64 × 64) · not a pre-registered comparison') +
      bars(t, {y: 200, w: 760, label: 330, max: 100, items: teams.map(m => ({name: m.name, value: m.src[m.key].coverage_auc, colour: m.colour, hatch: m.hatch})), rowH: 96}) +
      `<text x="80" y="520" font-size="24" fill="${C.soft}" opacity="${ease(t, .3, .8)}">Coverage AUC</text>` +
      bars(t, {x: 840, y: 200, w: 700, label: 300, max: 100, unit: '%', delay: 2.4, items: teams.map(m => ({name: m.name, value: m.src[m.key].coverage, colour: m.colour, hatch: m.hatch})), rowH: 96}) +
      `<text x="840" y="520" font-size="24" fill="${C.soft}" opacity="${ease(t, 2.3, 2.8)}">Final coverage</text>`;
  },
};

function addendumChart(name, t) {
  const A = data.addendum;
  if (!A) return title(t, 'Follow-up experiments', 'Results pending');
  const AD = A.contrasts, ci2 = (cid, nm, colour) => ({name: nm, d: AD[cid].d, lo: AD[cid].lo, hi: AD[cid].hi, colour});
  if (name === 'addendum-w') {
    const best = A.selection.mean_best_validation_area;
    return title(t, 'Tuning the difference-reward weight w', `Reward = (1 − w) × team reward + w × difference reward · chosen on validation maps: w = ${A.selection.chosen_w}`) +
      bars(t, {y: 190, w: 720, label: 280, max: 60, items: ['0.5', '0.75', '1.0'].map(w => ({name: `w = ${w}`, value: 100 * best[w], colour: C.method, note: 'validation AUC'}))}) +
      diffs(t, {x: 820, y: 220, w: 720, label: 330, rowH: 120, lo: -5, hi: 2, delay: 2, items: [ci2('T1-coverage_auc', 'w = 0.5 vs shared reward', C.shared), ci2('T2-coverage_auc', 'w = 0.5 vs flat reward', C.flat)]});
  }
  if (name === 'addendum-cnn')
    return title(t, 'Same CNN actor for every reward', 'Difference + shaping minus the other reward · coverage AUC with 95% CI') +
      diffs(t, {y: 200, rowH: 64, lo: -6, hi: 6, items: [ci2('C1-coverage_auc', 'vs shared · standard map', C.shared), ci2('C2-coverage_auc', 'vs flat · standard map', C.flat),
        ...['dense64', 'sparse64', 'grid48', 'grid80', 'team2', 'team4', 'team5'].map(s => ci2(`GC-${s}`, `vs shared · ${SETTINGS[s]}`, C.shared))]});
  return title(t, 'Trained with five rovers', 'Difference + shaping minus shared reward · 256 test maps, 95% CI') +
    diffs(t, {y: 230, rowH: 115, lo: -6, hi: 4, items: [ci2('P1-coverage_auc', 'Coverage AUC, five rovers', C.method),
      ci2('P1-overlap', 'Overlap, five rovers', C.method),
      {name: 'Change in AUC gap vs three rovers', d: AD.P2.d, lo: AD.P2.lo, hi: AD.P2.hi, colour: C.method}]});
}

// Second follow-up study: three times the training, and 1,024-step episodes.
function longChart(name, t) {
  const A = data.addendum2;
  if (!A) return title(t, 'Longer training and longer episodes', 'Results pending');
  const AD = A.contrasts, ci2 = (cid, nm, colour) => ({name: nm, d: AD[cid].d, lo: AD[cid].lo, hi: AD[cid].hi, colour});
  const range = r => `${sign(r.d, 2)} (95% CI ${sign(r.lo, 2)} to ${sign(r.hi, 2)})`;
  if (name === 'longer-training') {
    const M = A.means.std64, s = A.seed_auc, apart = Math.max(...s['L-full']) < Math.min(...s['L-shared']);
    return title(t, 'Three times the training', 'Coverage AUC on 256 test maps (64 × 64, 512 steps) · 5 seeds each') +
      shifts(t, {x: 80, y: 250, w: 720, lo: 48, hi: 58, axis: 'Coverage AUC', before: '8.4 M steps', after: '25.2 M steps', items: [
        {name: 'Shared team reward', from: M['main:F-shared'].coverage_auc, to: M['L-shared'].coverage_auc, colour: C.shared},
        {name: 'Difference rewards + shaping', from: M['main:F-full'].coverage_auc, to: M['L-full'].coverage_auc, colour: C.method}]}) +
      `<text x="900" y="222" font-size="25" fill="${C.soft}" opacity="${ease(t, 2, 2.4)}">Ours minus shared reward, with 95% CI</text>` +
      diffs(t, {x: 900, y: 260, w: 640, label: 230, rowH: 120, lo: -5, hi: 1, digits: 2, delay: 2.2, items: [
        {...ci('M1-coverage_auc', '8.4 M steps', C.method)}, ci2('LT-coverage_auc', '25.2 M steps', C.method)]}) +
      (apart ? `<text x="900" y="600" font-size="25" fill="${C.text}" opacity="${ease(t, 3.4, 4)}">Every seed of ours below every seed of the shared reward</text>` : '');
  }
  if (name === 'longer-episodes') {
    const L = A.means.std64long, F = A.finished;
    const rows = [{name: 'Tuned heuristic', key: 'hand:best64', colour: C.best}, {name: 'Relay heuristic', key: 'hand:relay64', colour: C.relay},
      {name: 'Shared team reward', key: 'H-shared', colour: C.shared}, {name: 'Difference + shaping', key: 'H-full', colour: C.method}];
    return title(t, `Episodes twice as long: ${A.long_horizon.toLocaleString('en-US')} steps`, 'Test episodes on 256 maps (64 × 64) · MAPPO: 5 seeds each') +
      bars(t, {y: 200, w: 760, label: 300, max: 100, unit: '%', rowH: 92, items: rows.map(r => ({name: r.name, value: 100 * F[r.key][0] / F[r.key][1], colour: r.colour}))}) +
      `<text x="80" y="600" font-size="24" fill="${C.soft}" opacity="${ease(t, .3, .8)}">Maps finished</text>` +
      bars(t, {x: 860, y: 200, w: 680, label: 300, max: 100, rowH: 92, delay: 2.2, items: rows.map(r => ({name: r.name, value: L[r.key].coverage_auc, colour: r.colour}))}) +
      `<text x="860" y="600" font-size="24" fill="${C.soft}" opacity="${ease(t, 2.1, 2.6)}">Coverage AUC</text>` +
      `<text x="80" y="700" font-size="27" fill="${C.text}" opacity="${ease(t, 3.6, 4.2)}">Ours minus shared reward: ${range(AD['LM-coverage_auc'])}</text>`;
  }
  // missed-cells: the replay map with the cells the shared-reward team never saw, and the share over all test maps.
  const R = A.replay, find = c => Object.values(R).find(v => v.controller === c), team = find('H-shared'), hand = find('hand:best64');
  const size = 560, side = Math.round(Math.sqrt(R.terrain.length)), px = size / side, x0 = 80, y0 = 180, colour = {1: '#33424b', 3: '#87cfc8'};
  let cells = '', missed = '';
  for (let i = 0; i < R.terrain.length; i++) if (colour[R.terrain[i]]) cells += `<rect x="${x0 + (i % side) * px}" y="${y0 + Math.floor(i / side) * px}" width="${px + .2}" height="${px + .2}" fill="${colour[R.terrain[i]]}"/>`;
  for (const i of team.never_seen) missed += `<rect x="${x0 + (i % side) * px - 1}" y="${y0 + Math.floor(i / side) * px - 1}" width="${px + 2}" height="${px + 2}" fill="${C.shared}"/>`;
  const steps = (x, head, value, a) => `<g opacity="${ease(t, a, a + .5)}"><text x="${x}" y="622" font-size="25" fill="${C.text}">${esc(head)}</text>
    <text x="${x}" y="704" font-size="76" font-weight="700" fill="${C.text}">${value.toLocaleString('en-US')}</text></g>`;
  return title(t, 'Why the learned teams never finish', `Diagnostic, not pre-registered · ${A.long_horizon.toLocaleString('en-US')}-step test episodes (64 × 64)`) +
    `<g opacity="${ease(t, .3, .9)}"><rect x="${x0}" y="${y0}" width="${size}" height="${size}" fill="#1a252c"/>${cells}</g>
    <g opacity="${ease(t, 1.4, 2.2)}">${missed}<rect x="${x0}" y="${y0 + size + 26}" width="18" height="18" fill="${C.shared}"/>
    <text x="${x0 + 30}" y="${y0 + size + 43}" font-size="22" fill="${C.soft}">Never seen by the shared-reward team: ${team.never_seen.length} of ${team.targets.toLocaleString('en-US')} cells</text></g>` +
    `<g opacity="${ease(t, 3, 3.6)}"><text x="740" y="330" font-size="120" font-weight="700" fill="${C.text}">${fmt(A.never_seen_share, 0)}%</text>
    <text x="740" y="388" font-size="27" fill="${C.text}">of the cells the learned teams miss</text><text x="740" y="426" font-size="27" fill="${C.text}">were never seen by any rover</text>
    <text x="740" y="466" font-size="22" fill="${C.muted}">All 256 test maps · both rewards</text></g>` +
    `<text x="740" y="566" font-size="24" fill="${C.soft}" opacity="${ease(t, 4.2, 4.7)}">This map: step at which each team last saw a new cell</text>` +
    steps(740, 'Tuned heuristic', hand.last_new_cell, 4.4) + steps(1140, 'Shared team reward', team.last_new_cell, 5);
}

export function chart(name, t) {
  if (name.startsWith('addendum')) return svg(addendumChart(name, t));
  if (['longer-training', 'longer-episodes', 'missed-cells'].includes(name)) return svg(longChart(name, t));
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
  return svg(`<text x="80" y="92" font-size="44" font-weight="700" fill="${C.text}" opacity="${ease(t, 0, .5)}">Test maps, generated after pre-registration</text>` + tiles +
    `<text x="80" y="${170 + 2 * (size + gap) + 50}" font-size="24" fill="${C.soft}" opacity="${ease(t, 2, 2.5)}">First 12 of 256 · hazards in grey, points of interest in sand, lander in teal</text>`);
}
