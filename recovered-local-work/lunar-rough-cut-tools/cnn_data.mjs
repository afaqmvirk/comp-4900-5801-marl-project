// The CNN actor's two input pictures, from the real F-cnn test mission: one rover's own map at one step.
// Writes src/cnn-view-data.json in the rough-cut copy. Usage: node cnn_data.mjs [rover tick]  (no args: survey)
import {readFileSync, writeFileSync} from 'node:fs';
const ROOT = 'C:/Users/afaqv/Carleton/COMP5801/lunar-rough-cut/final-film/';
const tr = JSON.parse(readFileSync(ROOT + 'public/traces/std64-m233-F-cnn-2745135.json', 'utf8'));
const side = tr.side, N = side * side, terrain = tr.terrain.flat();
const common = [tr.lander[1] * side + tr.lander[0], ...tr.start.pos.map(([x, y]) => y * side + x)];
function known(r, k) {  // after k steps
  const m = new Uint8Array(N);
  common.forEach(c => { m[c] = 1; });
  tr.initial_seen[r].forEach(c => { m[c] = 1; });
  for (let i = 0; i < k; i++) { tr.frames[i].seen[r].forEach(c => { m[c] = 1; }); tr.frames[i].received[r].forEach(c => { m[c] = 1; }); }
  return m;
}
const pos = (r, k) => k ? tr.frames[k - 1].pos[r] : tr.start.pos[r];
function crop(m, [x, y]) { let n = 0, t = 0; for (let dy = -8; dy <= 8; dy++) for (let dx = -8; dx <= 8; dx++) { const X = x + dx, Y = y + dy; if (X < 0 || Y < 0 || X >= side || Y >= side) continue; t++; n += m[Y * side + X]; } return n / t; }
const [R, K] = process.argv.slice(2).map(Number);
if (Number.isNaN(R) || R === undefined || process.argv.length < 4) {
  for (const k of [120, 160, 200, 240, 280]) for (let r = 0; r < 3; r++) {
    const m = known(r, k), p = pos(r, k), cov = m.reduce((a, b) => a + b, 0) / N;
    console.log(`tick ${k} R${r + 1} at ${p} map ${(100 * cov).toFixed(0)}% known, crop ${(100 * crop(m, p)).toFixed(0)}% known`);
  }
} else {
  const m = known(R, K);
  const out = {episode: tr.id, label: 'MAPPO, CNN actor · difference rewards + shaping', side, tick: K, rover: R, pos: pos(R, K), heading: K ? tr.frames[K - 1].heading[R] : tr.start.heading[R],
    lander: tr.lander, terrain: terrain.join(''), known: Array.from(m).join('')};
  writeFileSync(ROOT + 'src/cnn-view-data.json', JSON.stringify(out));
  console.log('wrote cnn-view-data.json', out.pos, 'known', m.reduce((a, b) => a + b, 0));
}
