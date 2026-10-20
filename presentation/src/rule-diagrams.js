const svg = (body, label) => `<svg viewBox="0 0 900 550" role="img" aria-label="${label}" xmlns="http://www.w3.org/2000/svg">${body}</svg>`;
const label = (x, y, t, size = 26, color = '#34484c') => `<text x="${x}" y="${y}" text-anchor="middle" font-size="${size}" fill="${color}">${t}</text>`;
const cell = (x, y, color, extra = '') => `<rect x="${x}" y="${y}" width="35" height="35" rx="2" fill="${color}" ${extra}/>`;
export function ruleDiagram(scene) {
  if (scene === 'maps') return svg(`<g id="open-map">${label(450, 75, 'Open map')}${Array.from({ length: 144 }, (_, i) => cell(220 + i % 12 * 39, 110 + Math.floor(i / 12) * 30, i === 78 ? '#34484c' : '#c1ccbf')).join('')}</g><g id="hazard-map">${label(450, 75, 'Hazard map')}${Array.from({ length: 144 }, (_, i) => cell(220 + i % 12 * 39, 110 + Math.floor(i / 12) * 30, i === 121 ? '#34484c' : [28, 29, 41, 74, 75, 86, 112, 113].includes(i) ? '#62736e' : '#c1ccbf')).join('')}</g>`, 'Map layouts alternate between an open map and a map with hazards.');
  if (scene === 'packet') return svg(`${label(245, 80, '16 tile records')}${Array.from({ length: 16 }, (_, i) => cell(140 + i % 4 * 54, 135 + Math.floor(i / 4) * 54, '#438b88', `data-record="${i}"`)).join('')}${label(245, 440, '(x, y, label)', 24)}<path d="M400 255H710" stroke="#9cae9d" stroke-width="2"/><circle id="packet-dot" cy="255" r="9" fill="#dc744e"/><rect x="710" y="210" width="120" height="90" rx="8" fill="#34484c"/>${label(770, 263, 'R1', 28, '#fff')}`, 'A fixed packet fills sixteen record slots in order, then travels to one recipient.');
  if (scene === 'history') return svg(`${[150, 280, 410].map((y, row) => `<g>${label(115, y + 24, ['R1', 'R2', 'L'][row], 28)}${Array.from({ length: 10 }, (_, i) => cell(220 + i * 45, y, row === 0 ? '#dc744e' : '#438b88', `data-queue="${row}" data-slot="${i}"`)).join('')}</g>`).join('')}`, 'A separate queue of unsent records for each recipient. Sending to R1 leaves the R2 and lander queues unchanged.');
  if (scene === 'duplicates') return svg(`${label(255, 100, 'Incoming record')}${label(680, 100, 'Already known')}${cell(235, 225, '#438b88', 'id="duplicate"')}${Array.from({ length: 16 }, (_, i) => cell(580 + i % 4 * 48, 180 + Math.floor(i / 4) * 48, '#b3c8ba')).join('')}${label(680, 455, 'No new tile', 27)}`, 'A duplicate record moves into a map that already contains its tile and does not add another cell.');
  return '';
}
export function animateDiagram(host, scene, time) {
  const phase = (time % 10) / 10;
  if (scene === 'maps') {
    const open = host.querySelector('#open-map'), hazard = host.querySelector('#hazard-map');
    if (open) { const mix = Math.max(0, Math.min(1, (phase - .4) * 6)); open.style.opacity = 1 - mix; hazard.style.opacity = mix; }
  }
  if (scene === 'packet') {
    host.querySelectorAll('[data-record]').forEach((r, i) => r.style.opacity = phase * 32 >= i ? '1' : '.12');
    const dot = host.querySelector('#packet-dot'); if (dot) { dot.setAttribute('cx', String(400 + Math.max(0, Math.min(1, (phase - .55) * 3)) * 310)); dot.style.opacity = phase > .5 ? '1' : '0'; }
  }
  if (scene === 'history') host.querySelectorAll('[data-queue="0"]').forEach((r, i) => r.style.opacity = phase > .3 && i < Math.floor((phase - .3) * 18) ? '.1' : '1');
  if (scene === 'duplicates') { const d = host.querySelector('#duplicate'); if (d) { d.setAttribute('x', String(235 + Math.min(1, phase * 2) * 345)); d.style.opacity = phase < .8 ? '1' : '.12'; } }
  // Reveal explanatory diagrams in reading order, then hold the whole diagram.
  if (!['maps', 'packet', 'history', 'duplicates'].includes(scene)) {
    const elements = host.querySelector('svg')?.children;
    if (elements) [...elements].forEach((element, i) => { const appear = Math.min(1, Math.max(0, (time - i * .16) * 2)); element.style.opacity = String(.14 + .86 * appear); });
  }
}
