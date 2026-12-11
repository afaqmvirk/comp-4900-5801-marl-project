// Render chosen moments of the final film to PNG at 1920x1080 for checking.
// Usage: node scripts/shoot-final.mjs <shot name or seconds> ...   (dev server on 5181)
// A name picks the first shot whose chart/chapter/title matches, 8 s in.
import {createRequire} from 'node:module';
import fs from 'node:fs/promises';
import path from 'node:path';
import edit from '../src/final-edit.json' with { type: 'json' };

const require = createRequire('C:/Users/afaqv/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/package.json');
const {chromium} = require('playwright');
const out = path.resolve('output/final-shots');
await fs.mkdir(out, {recursive: true});
const times = process.argv.slice(2).map(a => {
  if (!Number.isNaN(+a)) return {name: `t${a}`, t: +a};
  const shot = edit.shots.find(s => [s.visual.name, s.visual.chapter, s.visual.title, s.visual.traces?.join('+')].includes(a));
  if (!shot) throw Error(`no shot ${a}`);
  return {name: a, t: Math.min(shot.end - .1, shot.start + 8)};
});
const options = {headless: true, args: ['--use-angle=d3d11', '--enable-webgl', '--ignore-gpu-blocklist']};
const browser = await chromium.launch(options).catch(() => chromium.launch({...options, channel: 'chrome'}));
const page = await browser.newPage({viewport: {width: 1920, height: 1080}});
await page.goto('http://127.0.0.1:5181/prelim/final.html?export=1');
await page.waitForFunction(() => window.renderFrame && document.querySelector('#film').dataset.ready === 'true');
await page.evaluate(() => document.fonts.ready);
for (const {name, t} of times) {
  await page.evaluate(x => window.renderFrame(x), t);
  await page.screenshot({path: path.join(out, `${name}.png`)});
  console.log('wrote', `${name}.png`, t.toFixed(1));
}
await browser.close();
