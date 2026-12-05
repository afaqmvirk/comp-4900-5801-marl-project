// Export the final film to output/final/lunar-mapping-final-results.mp4.
// Needs the dev server running (npm run dev -- --port 5181) and Playwright from the Codex runtime, as the proposal
// exporter does. Moving shots (replays, 3D scenes, photos) are sampled at FPS; charts and cards densely while they
// animate in, then sparsely; every caption and section-title change gets its own exact frame.
// Usage: node scripts/export-final-film.mjs [--url http://127.0.0.1:5181/prelim/final.html] [--pages 2] [--fps 24]
import {createRequire} from 'node:module';
import fs from 'node:fs/promises';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import edit from '../src/final-edit.json' with { type: 'json' };

const arg = (name, fallback) => { const i = process.argv.indexOf(`--${name}`); return i > 0 ? process.argv[i + 1] : fallback; };
const url = arg('url', 'http://127.0.0.1:5181/prelim/final.html'), pages = +arg('pages', 2), fps = +arg('fps', 24);
const require = createRequire('C:/Users/afaqv/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/package.json');
const {chromium} = require('playwright');
const out = path.resolve('output/final'), frames = path.join(out, 'frames');
await fs.rm(frames, {recursive: true, force: true});
await fs.mkdir(frames, {recursive: true});

const times = new Set([0, edit.totalDuration - .01]);
for (const shot of edit.shots) {
  const moving = ['replay', 'proposal', 'photo'].includes(shot.visual.type);
  times.add(shot.start);
  for (let t = shot.start; t < shot.end; t += moving ? 1 / fps : (t - shot.start < 6 ? 1 / 12 : .5)) times.add(+t.toFixed(4));
}
for (const c of edit.captions) { times.add(Math.max(0, c.start - .04)); times.add(Math.min(edit.totalDuration - .01, c.end + .12)); }
for (const s of edit.sections) for (let t = s.start; t < s.start + 4.6; t += 1 / 12) times.add(+t.toFixed(4));
const samples = [...times].filter(t => t >= 0 && t < edit.totalDuration).sort((a, b) => a - b)
  .map((time, i) => ({time, file: path.join(frames, `${String(i).padStart(6, '0')}.jpg`)}));
console.log(`${samples.length} frames for ${edit.totalDuration.toFixed(1)} s`);

const errors = [], chunk = Math.ceil(samples.length / pages);
// Playwright's bundled headless shell is broken on this machine (missing icudtl.dat and ANGLE DLLs), so fall back
// to the installed Chrome, headless with a temporary profile.
const options = {headless: true, args: ['--use-angle=d3d11', '--enable-webgl', '--ignore-gpu-blocklist']};
const browser = await chromium.launch(options).catch(() => chromium.launch({...options, channel: 'chrome'}));
let done = 0;
try {
  await Promise.all([...Array(pages).keys()].map(async k => {
    const page = await browser.newPage({viewport: {width: 1920, height: 1080}, deviceScaleFactor: 1});
    page.on('pageerror', e => errors.push(e.message));
    page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
    await page.goto(`${url}?export=1`);
    await page.waitForFunction(() => window.renderFrame && document.querySelector('#film').dataset.ready === 'true');
    await page.evaluate(() => document.fonts.ready);
    await page.evaluate(() => Promise.all([...document.images].map(img => img.complete ? 0 : new Promise(r => { img.onload = img.onerror = r; }))));
    for (const s of samples.slice(k * chunk, (k + 1) * chunk)) {
      await page.evaluate(t => window.renderFrame(t), s.time);
      await page.screenshot({path: s.file, type: 'jpeg', quality: 90});
      if (++done % 500 === 0) console.log(`${done}/${samples.length} frames`);
    }
    await page.close();
  }));
} finally { await browser.close(); }
if (errors.length) { await fs.writeFile(path.join(out, 'page-errors.txt'), errors.join('\n')); console.warn(`${errors.length} page errors, see page-errors.txt`); }

const list = path.join(frames, 'frames.ffconcat');
await fs.writeFile(list, samples.map((s, i) => `file '${s.file.replaceAll('\\', '/')}'\nduration ${((samples[i + 1]?.time ?? edit.totalDuration) - s.time).toFixed(6)}`).join('\n') +
  `\nfile '${samples.at(-1).file.replaceAll('\\', '/')}'\n`);
const meta = path.join(out, 'chapters.ffmeta');
const ms = t => Math.round(t * 1000);
await fs.writeFile(meta, `;FFMETADATA1\ntitle=Lunar mapping - final results\ncomment=Narration: ${edit.voice}. Replays are real frozen test missions.\n` +
  edit.sections.map((s, i) => `[CHAPTER]\nTIMEBASE=1/1000\nSTART=${ms(s.start)}\nEND=${ms(edit.sections[i + 1]?.start ?? edit.totalDuration)}\ntitle=${s.title}\n`).join(''));
const target = path.join(out, 'lunar-mapping-final-results.mp4');
const ff = spawn('ffmpeg', ['-hide_banner', '-loglevel', 'warning', '-y', '-f', 'concat', '-safe', '0', '-i', list,
  '-i', path.resolve('public', edit.audio), '-i', meta, '-map', '0:v', '-map', '1:a', '-map_metadata', '2', '-map_chapters', '2',
  '-c:v', 'libx264', '-preset', 'medium', '-crf', '22', '-pix_fmt', 'yuv420p', '-r', String(fps), '-fps_mode', 'cfr',
  '-c:a', 'copy', '-movflags', '+faststart', target], {stdio: ['ignore', 'inherit', 'inherit']});
const [code] = await once(ff, 'exit');
if (code !== 0) throw Error(`ffmpeg exited with ${code}`);
await fs.writeFile(path.join(out, 'export-report.json'), JSON.stringify({target, frames: samples.length, duration: edit.totalDuration,
  voice: edit.voice, draft: edit.draft, errors: errors.length}, null, 1));
console.log('wrote', target);
