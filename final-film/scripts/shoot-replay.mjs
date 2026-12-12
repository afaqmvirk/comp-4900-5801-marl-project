// Still frames of the replay world from an already running Vite dev server.
// It starts no server. One headless Chromium, one page, closed when done.
//
//   node scripts/shoot-replay.mjs [--url http://127.0.0.1:5181/prelim/]
//        [--traces a.json,b.json] (repeatable; files relative to public/traces)
//        [--ticks 0,64,256,511] [--out output/replay-shots] [--bench 32] [--channel chrome]
//
// --bench N also renders N evenly spaced ticks without screenshots and reports
// the per-frame render time, measured in the page with a GPU sync.
import { createRequire } from 'node:module';
import fs from 'node:fs/promises';
import path from 'node:path';

const require = createRequire('C:/Users/afaqv/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/package.json');
const { chromium } = require('playwright');

const args = process.argv.slice(2), sets = [];
const option = (name, fallback) => { const i = args.lastIndexOf(name); return i >= 0 ? args[i + 1] : fallback; };
args.forEach((a, i) => { if (a === '--traces') sets.push(args[i + 1]); });
if (!sets.length) sets.push('std64-m233-F-full-4774786.json');
let url = option('--url', 'http://127.0.0.1:5181/prelim/');
if (!url.endsWith('/')) url += '/';
const ticks = option('--ticks', '0,64,256,511').split(',').map(Number);
const out = path.resolve(option('--out', 'output/replay-shots'));
const bench = Number(option('--bench', 0));
await fs.mkdir(out, { recursive: true });

const stem = set => set.split(',').map(f => path.basename(f, '.json').replace(/^std\d+-m\d+-/, '')).join('+');
const errors = [];
// The bundled headless shell is preferred; if it cannot start, the installed
// Chrome runs headless with a temporary profile. --channel chrome forces it.
async function launch() {
  const options = { headless: true, args: ['--use-angle=d3d11', '--enable-webgl', '--ignore-gpu-blocklist'] }, channel = option('--channel', null);
  if (channel) return chromium.launch({ ...options, channel });
  try { return await chromium.launch(options); }
  catch (error) {
    console.warn(`Bundled Chromium did not start (${error.message.split('\n')[0]}); using the installed Chrome.`);
    return chromium.launch({ ...options, channel: 'chrome' });
  }
}
const browser = await launch();
try {
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (['error', 'warning'].includes(m.type())) console.log(`[page ${m.type()}] ${m.text()}`); });
  for (const set of sets) {
    await page.goto(`${url}replay.html?traces=${encodeURIComponent(set)}`);
    await page.waitForFunction(() => window.replayReady);
    const info = await page.evaluate(() => window.replayReady);
    const gpu = await page.evaluate(() => {
      const gl = window.replayWorld.renderer.getContext(), ext = gl.getExtension('WEBGL_debug_renderer_info');
      return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    });
    console.log(`${set}: ${info.labels.join(' vs ')} · ${info.ticks} ticks · ${gpu}`);
    await page.evaluate(() => window.renderReplay(0));
    for (const tick of ticks) {
      const result = await page.evaluate(t => window.renderReplay(t), tick);
      const file = path.join(out, `${stem(set)}-t${String(tick).padStart(3, '0')}.png`);
      await page.screenshot({ path: file });
      console.log(`  tick ${tick} -> ${path.relative(process.cwd(), file)} (${result.ms.toFixed(1)} ms; delivered ${result.coverage.map(c => (c * 100).toFixed(1) + '%').join(' / ')})`);
    }
    if (bench > 0) {
      const times = await page.evaluate(n => {
        const T = window.replayWorld.ticks, list = [];
        for (let i = 0; i < n; i++) list.push(window.renderReplay((i + .37) * T / n).ms);
        return list;
      }, bench);
      times.sort((a, b) => a - b);
      const mean = times.reduce((a, b) => a + b, 0) / times.length;
      console.log(`  render time over ${times.length} ticks: mean ${mean.toFixed(1)} ms, median ${times[times.length >> 1].toFixed(1)} ms, max ${times.at(-1).toFixed(1)} ms`);
      // Same tick, reached from different earlier ticks, must give the same pixels.
      const same = await page.evaluate(() => {
        const gl = window.replayWorld.renderer.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, px = new Uint8Array(w * h * 4);
        const hash = t => { window.renderReplay(t); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px); let x = 2166136261; for (let i = 0; i < px.length; i += 7) x = Math.imul(x ^ px[i], 16777619); return x >>> 0; };
        const T = window.replayWorld.ticks, probes = [T * .41 + .25, T * .73 + .5];
        return probes.map(t => { const a = hash(t); hash(T); hash(0); hash(t * .5); return a === hash(t); });
      });
      console.log(`  deterministic re-render after seeking: ${same.every(Boolean) ? 'yes' : 'NO'} (${same.join(', ')})`);
    }
  }
  await page.close();
} finally {
  await browser.close();
}
if (errors.length) { console.error(errors.join('\n')); process.exitCode = 1; }
