// Final results film. One clock (the narration audio, or renderFrame(t) when exporting) drives every layer:
// reused proposal scenes (LunarCinema + its side panels), real test-mission replays (ReplayWorld),
// photos, charts and cards (final-charts.js), section titles and captions. The edit comes from
// src/final-edit.json, built by scripts/build_film.py from script/final-script.txt.
import './film.css';
import './final.css';
import edit from './final-edit.json' with { type: 'json' };
import proposal from './proposal-edit.json' with { type: 'json' };
import {LunarCinema} from './lunar-world.js';
import {memoryPanel, compactVisual} from './proposal-visuals.js';
import {chart, card, montage} from './final-charts.js';

const base = import.meta.env.BASE_URL, params = new URLSearchParams(location.search), exporting = params.has('export');
const PHOTOS = {cadre: {file: 'cadre-rovers.jpg', credit: 'CADRE rovers and hardware in a JPL clean room · NASA/JPL-Caltech'},
  apollo: {file: 'apollo-terrain.jpg', credit: 'Apollo 17 · NASA/JSC'}};
document.querySelector('#app').innerHTML = `<main id="film" class="film final" aria-label="Lunar mapping final results. Space plays and pauses; arrow keys seek.">
 <div id="world" role="img" aria-label="Illustrative lunar rule scene"></div>
 <div id="replay-host" role="img" aria-label="Replay of a real test mission"></div>
 <div id="photo">${Object.entries(PHOTOS).map(([k, p]) => `<img data-name="${k}" src="${base}images/${p.file}" alt="${p.credit}"/>`).join('')}<p id="photo-credit"></p></div>
 <div id="panel" role="img"></div>
 <aside id="memory-sidebar" aria-label="Stored map records"></aside><div id="subject-labels" aria-hidden="true"></div>
 <div id="section-title"><span></span></div><div id="shot-note"></div>
 <div id="captions" aria-label="Narration"><p id="caption-current"></p></div>
 <button id="start-film">Play the final presentation<span>Captions included</span></button>
 <audio id="narration" preload="auto" src="${base}${edit.audio}"></audio>
</main>`;
const $ = s => document.querySelector(s), film = $('#film'), audio = $('#narration');
const ease = (t, a, b) => { const p = Math.max(0, Math.min(1, (t - a) / Math.max(.001, b - a))); return p * p * (3 - 2 * p); };

let world = null;
try { world = new LunarCinema($('#world')); } catch (error) { console.error(error); }

// Replays: one ReplayWorld, reloaded when the shot's trace set changes.
let replay = null, replayKey = '', traceIndex = null;
const traceCache = new Map();
// On-screen names for the replayed controllers, in the film's standard terms (the trace files keep their own labels).
const LABELS = {'hand:relay64': 'Relay heuristic', 'hand:best64': 'Tuned heuristic', 'F-full': 'MAPPO · difference rewards + shaping',
  'F-shared': 'MAPPO · shared team reward', 'F-cnn': 'MAPPO, CNN actor · difference rewards + shaping', 'F-lander': 'MAPPO · lander-only communication',
  'hand:relay32': 'Relay heuristic (32 × 32)', 'S-full': 'MAPPO · difference rewards + shaping (32 × 32)', 'S-shared': 'MAPPO · shared team reward (32 × 32)',
  'H-full': 'MAPPO · difference rewards + shaping', 'H-shared': 'MAPPO · shared team reward'};
async function traces(names) {
  if (!traceIndex) { const listing = await (await fetch(`${base}traces/index.json`)).json(); traceIndex = listing.traces || listing; }
  return Promise.all(names.map(async name => {
    const item = traceIndex.find(x => x.controller === name || x.controller === `hand:${name}` || x.id === name);
    if (!item) throw Error(`No trace for ${name}`);
    if (!traceCache.has(item.file)) {
      const trace = await (await fetch(`${base}traces/${item.file}`)).json();
      trace.label = LABELS[item.controller] || trace.label;
      traceCache.set(item.file, trace);
    }
    return traceCache.get(item.file);
  }));
}
async function ensureReplay(v) {
  const key = v.traces.join(',');
  if (!replay) {
    const module = './replay-world.js';
    const {ReplayWorld} = await import(/* @vite-ignore */ module);
    replay = new ReplayWorld($('#replay-host'));
  }
  if (key !== replayKey) {
    const list = await traces(v.traces);
    await replay.load(list);
    await replay.ready;
    replayKey = key;
  }
}

const shotAt = t => edit.shots.find(s => t >= s.start && t < s.end) || edit.shots.at(-1);
const shotIndex = shot => edit.shots.indexOf(shot);
const chapterFor = id => proposal.chapters.find(c => c.id === id);
let clock = +(params.get('t') || 0), playing = false, started = exporting, lastChapter = null, lastPanel = '';

function labels(chapter, t) {
  const w = $('#world').clientWidth, h = $('#world').clientHeight;
  const entities = world.rovers.map((r, j) => ({root: r.root, label: `R${j + 1}`, colour: ['#e5c18f', '#87cfc8', '#bdafe4'][j]}));
  entities.push({root: world.lander, label: 'Lander', colour: '#e5c18f'});
  const text = entities.filter(e => e.root.visible).map(e => {
    const p = e.root.position.clone(); p.y += 1.05; p.project(world.camera);
    const x = (p.x * .5 + .5) * w, y = (-p.y * .5 + .5) * h - 15;
    return x > 25 && x < w - 25 && y > 35 && y < h - 25 ? `<text x="${x}" y="${y}" fill="${e.colour}">${e.label}</text>` : '';
  }).join('');
  return `<svg viewBox="0 0 ${w} ${h}">${text}</svg>`;
}

async function draw() {
  const shot = shotAt(clock), v = shot.visual, local = clock - shot.start, span = Math.max(.001, shot.end - shot.start);
  film.dataset.shot = String(shotIndex(shot)); film.dataset.kind = v.type;
  for (const id of ['world', 'replay-host', 'photo', 'panel']) $(`#${id}`).classList.remove('on');
  $('#memory-sidebar').hidden = true; $('#subject-labels').innerHTML = ''; film.classList.remove('has-memory-sidebar');
  if (v.type === 'proposal' && world) {
    const chapter = chapterFor(v.chapter);
    if (chapter !== lastChapter) { world.setChapter(chapter, true); lastChapter = chapter; }
    const t = v.from + (v.to - v.from) * Math.min(1, local / span);
    film.classList.toggle('has-memory-sidebar', !!(chapter.memoryLayout || chapter.visualMode));
    world.resize();
    const info = world.render(t, 1);
    if (info) info.story = world.story;
    const panel = info ? (compactVisual(info, chapter, t) || memoryPanel(info, chapter, t)) : '';
    if ($('#memory-sidebar').innerHTML !== panel) $('#memory-sidebar').innerHTML = panel;
    $('#memory-sidebar').hidden = !panel;
    $('#subject-labels').innerHTML = labels(chapter, t);
    $('#world').classList.add('on');
  } else if (v.type === 'replay') {
    try {
      await ensureReplay(v);
      const usable = Math.max(.001, span - 2.5), p = Math.max(0, Math.min(1, (local - 1) / usable));
      replay.resize?.();
      replay.render(v.from + (v.to - v.from) * p);
      $('#replay-host').classList.add('on');
    } catch (error) {
      console.error(error);
      $('#panel').innerHTML = card({title: `Replay: ${v.traces.join(' vs ')}`, lines: ['(replay scene not available yet)']}, 9);
      $('#panel').classList.add('on');
    }
  } else if (v.type === 'photo') {
    [...$('#photo').children].forEach(img => { if (img.tagName !== 'IMG') return;
      const on = img.dataset.name === v.name; img.style.opacity = on ? ease(local, 0, .8) : 0; img.style.transform = `scale(${1.02 + local * .004})`; });
    $('#photo-credit').textContent = PHOTOS[v.name]?.credit || '';
    $('#photo').classList.add('on');
  } else {
    const prev = edit.shots[shotIndex(shot) - 1]?.visual;
    const markup = v.type === 'chart' ? chart(v.name, local) : v.type === 'maps' ? montage(local) : card(v, local, prev?.type === 'card' ? prev : null);
    if (markup !== lastPanel) { $('#panel').innerHTML = markup; lastPanel = markup; }
    $('#panel').classList.add('on');
  }
  $('#shot-note').textContent = v.type === 'proposal' ? 'Illustration from our proposal · not a real run' :
    v.type === 'replay' ? 'Real test episode, replayed step by step' : '';
  const section = [...edit.sections].reverse().find(s => clock >= s.start - .05);
  const st = clock - (section?.start ?? 0), show = section && section !== edit.sections[0];
  $('#section-title span').textContent = show ? section.title : '';
  $('#section-title').style.opacity = show ? Math.min(ease(st, 0, .6), 1 - ease(st, 3.6, 4.4)) : 0;
  const cap = edit.captions.find(c => clock >= c.start - .04 && clock < c.end + .12);
  $('#caption-current').textContent = cap?.text || '';
  $('#captions').style.visibility = cap ? 'visible' : 'hidden';
  $('#start-film').hidden = started;
  film.dataset.time = clock.toFixed(3); film.dataset.ready = 'true';
}

let busy = Promise.resolve();
const queueDraw = () => (busy = busy.then(draw, draw));
function seek(t) { clock = Math.max(0, Math.min(edit.totalDuration, t)); audio.currentTime = clock; queueDraw(); }
async function toggle() {
  started = true;
  if (playing) { audio.pause(); playing = false; } else { audio.currentTime = clock; try { await audio.play(); playing = true; } catch (e) { console.error(e); } }
  queueDraw();
}
document.addEventListener('keydown', e => {
  if (e.code === 'Space') { e.preventDefault(); toggle(); }
  if (e.key === 'ArrowRight') seek(e.shiftKey ? (edit.sections.find(s => s.start > clock + .5)?.start ?? clock) : clock + 5);
  if (e.key === 'ArrowLeft') seek(e.shiftKey ? ([...edit.sections].reverse().find(s => s.start < clock - .5)?.start ?? 0) : clock - 5);
  if (e.key.toLowerCase() === 'f') (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.());
});
film.addEventListener('click', toggle);
audio.addEventListener('ended', () => { playing = false; });
let previous = 0;
function tick(now) { requestAnimationFrame(tick); if (now - previous < 32) return; previous = now; if (playing) { clock = audio.currentTime; queueDraw(); } }
window.renderFrame = async t => { playing = false; audio.pause(); started = true; clock = Math.max(0, Math.min(edit.totalDuration, t)); await queueDraw(); return {time: clock, shot: film.dataset.shot, kind: film.dataset.kind}; };
window.finalFilm = {edit, seek, toggle, get time() { return clock; }};
window.addEventListener('resize', () => { world?.resize(); replay?.resize?.(); queueDraw(); });
queueDraw(); requestAnimationFrame(tick);
