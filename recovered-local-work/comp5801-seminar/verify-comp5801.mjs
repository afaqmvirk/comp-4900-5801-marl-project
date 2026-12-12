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
    const dialog = page.getByRole('dialog', { name: 'TV channels' });
    const channel = dialog.getByRole('button', { name: /COMP5801 seminar lecture/ });
    await channel.focus();
    await page.keyboard.press('Enter');
    await dialog.waitFor({ state: 'detached' });
    await page.getByRole('button', { name: /Channel 33: COMP5801 seminar lecture/ }).waitFor();
    await page.waitForFunction(() => window.__testVideos.some(v => v.src.includes('comp5801-seminar-lecture.mp4') && v.readyState >= 2 && v.currentTime > 0), null, { timeout: 60000 });
    const readVideo = () => page.evaluate(() => {
      const v = window.__testVideos.findLast(v => v.src.includes('comp5801-seminar-lecture.mp4'));
      return { src: v.src, duration: v.duration, time: v.currentTime, paused: v.paused, loop: v.loop, error: v.error?.message || null, width: v.videoWidth, height: v.videoHeight };
    });
    const before = await readVideo();
    await page.waitForTimeout(1500);
    const after = await readVideo();
    if (after.time <= before.time || after.paused || after.error) throw new Error('Video playback failed: ' + JSON.stringify(after));
    if (after.duration !== 180 || after.width !== 1920 || !after.loop) throw new Error('Unexpected clip properties: ' + JSON.stringify(after));
    if (await page.locator('.crt-screen-link').count()) throw new Error('Seminar channel has an outbound link');
    await page.screenshot({ path: `tmp/comp5801-${name}-${baseURL.includes('127.0.0.1') ? 'local' : 'live'}.png` });
    await page.evaluate(() => { window.__testVideos.findLast(v => v.src.includes('comp5801-seminar-lecture.mp4')).currentTime = 179.5; });
    await page.waitForFunction(() => window.__testVideos.findLast(v => v.src.includes('comp5801-seminar-lecture.mp4')).currentTime < 5, null, { timeout: 15000 });
    if (errors.length) throw new Error(errors.join('\n'));
    console.log(JSON.stringify({ viewport: name, channel: 33, video: after, noOutboundLink: true, loopVerified: true, pageErrors: errors }));
    await page.close();
  }
} finally { await browser.close(); }
