// Preview for ReplayWorld: /replay.html?traces=<file1>,<file2>&tick=<n>&speed=<ticks per second>
// Files are relative to public/traces. Arrow keys step a tick (Shift: 16), Space plays,
// Home/End jump. window.renderReplay(tick) renders one frame for automation.
import { ReplayWorld } from './replay-world.js';

const params = new URLSearchParams(location.search), base = import.meta.env.BASE_URL, host = document.querySelector('#replay');
const speed = Number(params.get('speed')) || 12.8;

async function main() {
  let files = (params.get('traces') || '').split(',').map(s => s.trim()).filter(Boolean);
  if (!files.length) {
    const index = await (await fetch(`${base}traces/index.json`)).json();
    files = [(index.traces || index)[0].file];
  }
  const traces = await Promise.all(files.map(async file => {
    const response = await fetch(`${base}traces/${file}`);
    if (!response.ok) throw new Error(`${file}: HTTP ${response.status}`);
    return response.json();
  }));
  const world = new ReplayWorld(host), info = await world.load(traces);
  const clampTick = t => Math.max(0, Math.min(world.ticks, Number(t) || 0));
  let tick = clampTick(params.get('tick')), playing = false, previous = 0;
  const draw = () => world.render(tick);
  window.replayWorld = world;
  window.replayInfo = info;
  window.renderReplay = t => {
    playing = false; tick = clampTick(t);
    const start = performance.now(), result = world.render(tick);
    // Reading one pixel waits for the GPU, so `ms` is the full frame cost.
    const gl = world.renderer.getContext();
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
    return { ...result, ms: performance.now() - start };
  };
  draw();
  await world.ready;
  draw();
  const loop = now => {
    if (!playing) return;
    tick = clampTick(tick + Math.min(.1, (now - previous) / 1000) * speed); previous = now;
    if (tick >= world.ticks) playing = false;
    draw(); requestAnimationFrame(loop);
  };
  document.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const step = e.shiftKey ? 16 : 1;
    if (e.key === 'ArrowRight') { e.preventDefault(); playing = false; tick = clampTick(Math.floor(tick) + step); draw(); }
    if (e.key === 'ArrowLeft') { e.preventDefault(); playing = false; tick = clampTick(Math.ceil(tick) - step); draw(); }
    if (e.key === 'Home') { playing = false; tick = 0; draw(); }
    if (e.key === 'End') { playing = false; tick = world.ticks; draw(); }
    if (e.code === 'Space') {
      e.preventDefault(); playing = !playing;
      if (playing) { if (tick >= world.ticks) tick = 0; previous = performance.now(); requestAnimationFrame(loop); }
    }
  });
  host.dataset.ready = 'true';
  return info;
}

window.replayReady = main().catch(error => {
  console.error(error);
  host.dataset.error = error.message;
  throw error;
});
