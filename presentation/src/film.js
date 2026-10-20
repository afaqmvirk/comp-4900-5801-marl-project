import './film.css';
import { chapters, totalDuration, chapterStart } from './content.js';
import { LunarWorld } from './world.js';
import { diagram, worldFallback } from './diagrams.js';
import { ruleDiagram, animateDiagram } from './rule-diagrams.js';
const worldScenes = ['mission', 'rovers', 'grid', 'terrain', 'start', 'assumptions', 'forward', 'turns', 'view', 'occlusion', 'radio', 'contacts', 'knowledge', 'actions', 'collisions', 'receiving', 'step-order', 'relay', 'long-sends', 'confirmation', 'coverage'];
const initial = Math.max(0, chapters.findIndex(c => c.id === location.hash.slice(1)));
let clock = chapterStart(initial), index = -1, playing = true, switching = false, desired = initial;
let previous = performance.now(), lastFrame = 0, transitionTimer, lastMapState = '';
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
document.querySelector('#app').innerHTML = `
<main class="film" id="film">
  <section class="stage" aria-label="Cooperative lunar mapping explainer">
    <div class="heading"><h1 id="title"></h1><p id="rule-label"></p></div>
    <div id="world" role="img" aria-label="Animated rover rule demonstration"></div><div id="diagram"></div>
    <div id="map-inset" aria-label="Map records"></div>
    <div class="step-caption"><span id="step-label"></span><span id="step-action"></span></div>
    <div id="scene-summary" class="sr-only"></div>
  </section>

</main>`;
const $ = s => document.querySelector(s), film = $('#film');
// Playback is intentionally free of on-screen controls. Keyboard shortcuts and
// direct chapter URLs remain available, and the PDF carries the chapter index.
let world;
try { world = new LunarWorld($('#world')); } catch (e) { console.warn('Using 2D fallback:', e.message); }
const rules = { grid: '16 × 16', forward: 'One tile', turns: '90°', view: '90° · 4 cells', radio: '6 cells in each coordinate', 'long-sends': 'Two-step example' };
function render(i) {
  index = i; const c = chapters[i];
  $('#title').textContent = c.title; $('#rule-label').textContent = rules[c.scene] || '';
  $('#scene-summary').textContent = c.points.join(' '); film.dataset.scene = c.scene;
  const isWorld = worldScenes.includes(c.scene);
  $('#world').hidden = !isWorld || !world; $('#diagram').hidden = isWorld && !!world;
  $('#map-inset').hidden = !['knowledge', 'receiving', 'relay', 'confirmation', 'coverage'].includes(c.scene);
  if (isWorld && world) world.setScene(c.scene);
  else $('#diagram').innerHTML = isWorld ? worldFallback(c.scene) : ruleDiagram(c.scene) || diagram(c.scene);
  $('#world').setAttribute('aria-label', `${c.title}. ${c.points.join(' ')}`);
  history.replaceState(null, '', `${location.pathname}${location.search}#${c.id}`);
}
function changeChapter(i, instant = false) {
  desired = Math.max(0, Math.min(chapters.length - 1, i));
  if (desired === index) return;
  if (instant || reduced || index < 0) { clearTimeout(transitionTimer); render(desired); film.classList.remove('changing'); switching = false; return; }
  if (switching) return;
  switching = true; film.classList.add('changing');
  transitionTimer = setTimeout(() => { render(desired); requestAnimationFrame(() => film.classList.remove('changing')); switching = false; }, 330);
}
function currentChapter() { const found = chapters.findIndex((c, i) => clock < chapterStart(i) + c.duration); return found < 0 ? chapters.length - 1 : found; }
function seek(time) { clock = Math.max(0, Math.min(totalDuration, time)); changeChapter(currentChapter()); updateTransport(); }
function go(i) { seek(chapterStart(Math.max(0, Math.min(chapters.length - 1, i)))); }
function setPlaying(value) {
  if (value && clock >= totalDuration) seek(0);
  playing = value; film.classList.toggle('paused', !playing);
}
function updateTransport() {
  film.dataset.time = clock.toFixed(2);
}
function smallMap(map, known, color) {
  return `<svg viewBox="0 0 ${map.width * 9} ${map.height * 9}" aria-hidden="true">${Array.from({ length: map.height }, (_, y) => Array.from({ length: map.width }, (_, x) => `<rect x="${x * 9}" y="${(map.height - 1 - y) * 9}" width="7.5" height="7.5" fill="${known.has(`${x},${y}`) ? color : '#d7d8ce'}"/>`).join('')).join('')}</svg>`;
}
function updateScene(localTime) {
  const c = chapters[index];
  if (worldScenes.includes(c.scene) && world) {
    const info = world.render(localTime);
    $('#step-label').textContent = c.scene === 'knowledge' || c.scene === 'contacts' ? '' : `Step ${info.step}`;
    const actions = info.frame.actions.map((a, i) => {
      const result = info.frame.after.rovers[i].result;
      return result && result !== 'moved' ? `R${i + 1}: ${result}` : a.startsWith('send:') ? `R${i + 1} sends to ${a.slice(5) === 'L' ? 'L' : `R${Number(a.slice(5)) + 1}`}` : a === 'forward' ? `R${i + 1} moves` : a === 'continue' ? `R${i + 1} keeps sending` : a === 'left' || a === 'right' ? `R${i + 1} turns ${a}` : '';
    }).filter(Boolean);
    $('#step-action').textContent = c.scene === 'step-order' ? info.stage : c.scene === 'relay' ? info.step === 1 ? 'R2 sends. R1 receives at the end.' : info.step === 2 ? 'R1 forwards. L receives at the end.' : 'The lander keeps the records.' : actions.slice(0, 2).join(' · ');
    if (!$('#map-inset').hidden) {
      const signature = `${index}/${info.step}/${info.fraction > .94}/${info.shown.lander.size}`;
      if (signature !== lastMapState) { lastMapState = signature; $('#map-inset').innerHTML = `<div><span>R1 map</span>${smallMap(world.map, info.shown.rovers[0].known, '#6d9f96')}</div><div><span>Lander map</span>${smallMap(world.map, info.shown.lander, '#cc8a5d')}</div>`; }
    }
  } else { $('#step-label').textContent = ''; $('#step-action').textContent = ''; animateDiagram($('#diagram'), c.scene, localTime); }
}
function fullscreen() { (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.())?.catch(() => {}); }
$('.stage').ondblclick = fullscreen;
document.addEventListener('keydown', e => {
  if (e.ctrlKey || e.metaKey || e.altKey || /INPUT/.test(e.target.tagName)) return;
  if (e.code === 'Space') { e.preventDefault(); setPlaying(!playing); }
  if (e.key === 'ArrowRight') { e.preventDefault(); e.shiftKey ? go(index + 1) : seek(clock + 5); }
  if (e.key === 'ArrowLeft') { e.preventDefault(); e.shiftKey ? go(index - 1) : seek(clock - 5); }
  if (e.key.toLowerCase() === 'f') fullscreen();
});
window.addEventListener('hashchange', () => { const i = chapters.findIndex(c => c.id === location.hash.slice(1)); if (i >= 0) go(i); });
document.addEventListener('visibilitychange', () => { previous = performance.now(); });
render(initial); updateTransport(); updateScene(clock - chapterStart(initial));
function tick(now) {
  requestAnimationFrame(tick); if (now - lastFrame < 32) return;
  const delta = Math.min((now - previous) / 1000, .2); previous = now; lastFrame = now;
  if (document.hidden) return;
  if (playing) { clock = Math.min(totalDuration, clock + delta); if (clock >= totalDuration) setPlaying(false); }
  if (currentChapter() !== index) changeChapter(currentChapter());
  if (!switching) updateScene(Math.max(0, clock - chapterStart(index))); updateTransport();
}
requestAnimationFrame(tick);
