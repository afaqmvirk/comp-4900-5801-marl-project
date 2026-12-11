import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { chromium } = require('C:/Users/afaqv/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const browser = await chromium.launch({ headless: true, channel: 'chrome' });
const baseURL = process.argv[2] || 'http://127.0.0.1:5173';
try {
  for (const [name, viewport] of [['desktop', { width: 1440, height: 1000 }], ['mobile', { width: 390, height: 844 }]]) {
    const page = await browser.newPage({ viewport });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.addInitScript(() => {
      window.__testVideos = [];
      window.addEventListener('crt-caption-change', event => { window.__caption = event.detail.text; });
      const create = document.createElement.bind(document);
      document.createElement = function (tag, options) {
        const element = create(tag, options);
        if (tag.toLowerCase() === 'video') window.__testVideos.push(element);
        return element;
      };
    });
    await page.goto(baseURL);
    const guide = page.getByRole('button', { name: 'Show TV channel guide' });
    await guide.waitFor({ timeout: 60000 });
    await guide.click();
    await page.getByRole('dialog', { name: 'TV channels' }).getByRole('button', { name: /COMP5801 seminar lecture/ }).focus();
    await page.keyboard.press('Enter');
    const response = await page.request.get(new URL('/captions/comp5801-seminar-lecture.json', baseURL).href);
    if (!response.ok()) throw new Error('Caption track unavailable: ' + response.status());
    const { cues } = await response.json();
    await page.waitForFunction(() => window.__testVideos.some(v => v.src.includes('comp5801-seminar-lecture.mp4') && v.readyState >= 2), null, { timeout: 60000 });
    const status = page.locator('.crt-stage span[aria-live="off"]');
    for (const index of [0, 10, 25, 40, 55, cues.length - 1]) {
      const cue = cues[index];
      await page.evaluate(time => { const video = window.__testVideos.findLast(v => v.src.includes('comp5801-seminar-lecture.mp4')); video.pause(); video.currentTime = time; }, (cue.start + cue.end) / 2);
      await page.waitForFunction(text => window.__caption === text, cue.text, { timeout: 10000 });
      if (await status.textContent() !== cue.text) throw new Error('Accessible caption mismatch');
      if (index === 25) await page.screenshot({ path: `tmp/comp5801-captions-${name}-${baseURL.includes('127.0.0.1') ? 'local' : 'live'}.png` });
    }
    await page.evaluate(() => { const v = window.__testVideos.findLast(v => v.src.includes('comp5801-seminar-lecture.mp4')); v.currentTime = 179.6; v.play(); });
    await page.waitForFunction(text => window.__caption === text, cues[0].text, { timeout: 10000 });
    await guide.click();
    await page.getByRole('dialog', { name: 'TV channels' }).getByRole('button', { name: /homepage/ }).focus();
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => window.__caption === '');
    if (errors.length) throw new Error(errors.join('\n'));
    console.log(JSON.stringify({ viewport: name, cues: cues.length, sampledCues: 6, loopReset: true, clearedOnChannelChange: true, pageErrors: errors }));
    await page.close();
  }
} finally { await browser.close(); }
