const ink = '#34484c', orange = '#dc744e', teal = '#438b88', gold = '#baa05b', muted = '#9ba49c', line = '#bdc2b8';
const text = (x, y, value, size = 25, color = ink, anchor = 'middle') => `<text x="${x}" y="${y}" text-anchor="${anchor}" fill="${color}" font-size="${size}" font-family="Arial, sans-serif">${value}</text>`;
const path = (d, color = line, width = 2, dash = '') => `<path d="${d}" fill="none" stroke="${color}" stroke-width="${width}" ${dash ? `stroke-dasharray="${dash}"` : ''}/>`;
const node = (x, y, label, color = ink, radius = 40) => `<circle cx="${x}" cy="${y}" r="${radius}" fill="${color}"/>${text(x, y + 8, label, 24, '#fff')}`;
const rect = (x, y, w, h, fill, radius = 8) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${radius}" fill="${fill}"/>`;
function grid(x, y, cols = 8, rows = 6, cell = 25, fill = teal, count = 14, skip = 0) {
  let out = '';
  for (let i = 0; i < cols * rows; i++) out += rect(x + (i % cols) * cell, y + Math.floor(i / cols) * cell, cell - 2, cell - 2, i >= skip && i < count + skip ? fill : '#d8d8ce', 2);
  return out;
}
const arrow = (x1, y1, x2, y2, color = line, dashed = false) => `${path(`M${x1} ${y1} L${x2} ${y2}`, color, 2, dashed ? '5 6' : '')}<circle cx="${x2}" cy="${y2}" r="4" fill="${color}"/>`;
const boxLabel = (x, y, w, label, color = ink) => `${rect(x, y, w, 62, color)}${text(x + w / 2, y + 39, label, 23, '#fff')}`;
const svg = (body, label) => `<svg viewBox="0 0 900 550" role="img" aria-label="${label}" xmlns="http://www.w3.org/2000/svg">${body}</svg>`;

export function diagram(scene) {
  switch (scene) {
    case 'world': return svg(
      grid(85, 130, 12, 12, 24, '#bcc8bf', 144) + grid(525, 130, 12, 12, 24, '#bcc8bf', 144) +
      rect(85 + 6 * 24, 130 + 6 * 24, 22, 22, ink, 2) + rect(549, 370, 22, 22, ink, 2) +
      [[8, 2], [8, 3], [7, 3], [4, 6], [4, 7], [5, 7], [9, 9], [10, 9]].map(([x, y]) => rect(525 + x * 24, 130 + y * 24, 22, 22, '#62736e', 2)).join('') +
      text(228, 95, 'Open') + text(668, 95, 'Hazards') + text(228, 462, 'Centred lander', 21) + text(668, 462, 'Corner lander', 21), 'Two schematic map families: an open grid with a centred lander and a hazard grid with a corner lander.');
    case 'packet': return svg(
      grid(100, 155, 4, 4, 58, teal, 16) + text(214, 125, '16 records', 26) +
      arrow(365, 270, 515, 270, teal) + boxLabel(555, 228, 220, 'One recipient') +
      text(213, 444, '(x, y, label)', 25) + text(665, 350, 'Merge by coordinate', 21) +
      text(450, 510, 'Oldest unsent records, per recipient', 24), 'A fixed sixteen-record packet travels to one recipient. Records contain coordinates and a label.');
    case 'coverage': return svg(
      grid(100, 160, 8, 8, 31, teal, 40) + grid(560, 160, 8, 8, 31, orange, 15) +
      text(223, 110, 'Rover map', 27) + text(683, 110, 'Lander map', 27) +
      `<g class="arrival">${rect(560 + 7 * 31, 160 + 1 * 31, 29, 29, orange, 2)}</g>` +
      arrow(380, 280, 520, 280, orange, true) + text(450, 462, 'Only arrival at L earns credit', 26), 'Separate illustrative rover and lander maps. A new tile becomes credited only when it arrives at the lander.');
    case 'reward': return svg(
      path('M130 100 V430 H800', ink, 2) +
      `<path d="M130 430 H220 V365 H310 V300 H415 V235 H530 V170 H670 V120 H800 V430 Z" fill="${teal}" opacity=".1"/>` +
      path('M130 430 H220 V365 H310 V300 H415 V235 H530 V170 H670 V120 H800', teal, 5) +
      path('M130 430 H330 V385 H470 V330 H600 V230 H700 V120 H800', orange, 4, '7 6') +
      text(130, 73, 'Coverage', 21, ink, 'start') + text(800, 473, 'Time', 21) +
      text(450, 530, 'C_T + 0.05 A_T', 34) + text(800, 90, 'Same final coverage', 20, ink, 'end'), 'Illustrative coverage curves with equal final coverage. Earlier arrival increases average coverage and its small reward bonus.');
    case 'actor': return svg(
      grid(60, 100, 6, 6, 24, teal, 22) + text(130, 292, 'Local map', 22) +
      boxLabel(45, 345, 180, 'Local inputs', teal) +
      arrow(242, 182, 330, 182) + boxLabel(340, 151, 125, 'CNN') +
      arrow(465, 182, 540, 257) + arrow(225, 376, 540, 290) +
      boxLabel(545, 238, 155, 'Actor', ink) + arrow(705, 270, 775, 270) + text(820, 278, 'Action', 23) +
      path('M610 300 V386 H690 V305', orange, 3) + text(650, 430, 'Private memory', 23, orange) +
      text(450, 510, 'Same parameters, separate local histories', 24), 'A local map encoder and local inputs feed a recurrent actor. Each rover has separate memory.');
    case 'training': return svg(
      text(450, 70, 'Training', 25) + boxLabel(295, 105, 310, 'Full-state critic') +
      [190, 450, 710].map((x, i) => arrow(450, 168, x, 240, line, true) + boxLabel(x - 80, 250, 160, `Actor ${i + 1}`, [orange, teal, gold][i])).join('') +
      path('M65 350 H835', line, 2, '5 7') + text(450, 389, 'Execution', 25) +
      [190, 450, 710].map((x, i) => node(x, 460, `R${i + 1}`, [orange, teal, gold][i], 34)).join(''), 'A central critic helps train three local actors. During execution only the local rover actors remain.');
    case 'comparison': return svg(
      text(235, 100, 'Direct only', 29) + text(675, 100, 'Peer enabled', 29) +
      [0, 440].map((offset) => {
        const a = [155 + offset, 345], b = [310 + offset, 345], l = [235 + offset, 205];
        return arrow(...a, ...l, orange) + arrow(...b, ...l, teal) + (offset ? arrow(...a, ...b, teal, true) : '') + node(...l, 'L', ink, 30) + node(...a, 'R1', orange, 30) + node(...b, 'R2', teal, 30);
      }).join('') + text(450, 485, 'Matched observations, network, and budget', 25), 'The learned direct-only condition allows only lander sends. The peer-enabled condition also allows rover-to-rover sends.');
    case 'scripts': return svg(
      node(450, 130, 'L', ink, 34) + node(200, 380, 'R', orange, 35) + node(590, 260, 'R', teal, 35) + node(740, 410, 'R', gold, 35) +
      arrow(230, 355, 425, 160, orange, true) + arrow(235, 370, 550, 275, teal) + arrow(565, 230, 480, 160, teal) +
      text(235, 275, 'Return', 22, orange) + text(445, 350, 'Closer peer', 22, teal) +
      text(450, 505, 'Q = B, 2B, or 4B', 29), 'Scripted direct return and a fixed relay through a visible reachable peer closer to the lander.');
    case 'curriculum': return svg(
      grid(70, 220, 4, 4, 24, teal, 16) + grid(280, 172, 8, 8, 24, teal, 40) + grid(600, 125, 12, 12, 24, teal, 65) +
      arrow(190, 268, 245, 268) + arrow(495, 268, 560, 268) +
      text(120, 360, 'Verify', 23) + text(377, 410, 'Short relay', 23) + text(742, 465, 'Main runs', 23) +
      text(450, 80, '2M × 2 × 5 = 20M steps', 32), 'Progress from verified small cases to a short-relay curriculum and larger main runs. Main comparison budget is twenty million synchronous steps.');
    case 'evaluation': return svg(
      grid(75, 150, 5, 5, 24, gold, 25) + grid(340, 150, 5, 5, 24, teal, 25) + grid(635, 150, 5, 5, 24, orange, 25) +
      text(135, 110, 'Train', 26) + text(400, 110, 'Validate', 26) + text(695, 110, 'Test', 26) +
      text(400, 310, '50 maps', 22) + text(695, 310, '100 maps', 22) +
      path('M545 95 V335', line, 2, '5 8') +
      [290, 370, 450, 530, 610].map((x, i) => node(x, 420, String(i + 1), ink, 20)).join('') + text(450, 490, 'Independent training runs', 24), 'Separate training, validation, and test seeds. Fifty validation maps and one hundred common test maps, with five independent runs in each main condition.');
    case 'metrics': return svg(
      [130, 400, 710].map((x, i) => node(x, 250, ['R2', 'R1', 'L'][i], [teal, orange, ink][i], 40)).join('') +
      arrow(180, 250, 350, 250, teal) + arrow(450, 250, 660, 250, orange) +
      text(265, 200, 'Observed', 22) + text(565, 200, 'Delivered', 22) +
      text(450, 370, 'Useful records / send', 30) + text(450, 425, 'Duplicates · delay · routes', 24) +
      text(450, 490, 'Exploration and delivery measured separately', 23), 'Trace observation through peer handoff to lander delivery. Measure useful records, duplication, delivery delay, and routes.');
    case 'components': return svg(
      ['Recipient', 'Forwarding', 'Time bonus', 'Critic', 'Memory'].map((label, i) => {
        const x = 100 + i * 175;
        return `<circle cx="${x}" cy="250" r="52" fill="none" stroke="${[orange, teal, gold, ink, muted][i]}" stroke-width="3"/>` +
          text(x, 263, ['↻', '↗', 'β', 'V', 'h'][i], 38, [orange, teal, gold, ink, muted][i]) + text(x, 345, label, 22);
      }).join('') + text(450, 450, 'One component at a time', 29), 'Five proposed component comparisons: fixed recipient cycle, restricting forwarding, removing the time bonus, local critics, and removing recurrence.');
    case 'fallback': return svg(
      [{ x: 160, y: 125, w: 580, t: 'Verify the environment' }, { x: 215, y: 235, w: 470, t: 'MAPPO, then IPPO' }, { x: 270, y: 345, w: 360, t: 'Learn sending only' }].map((b, i) => boxLabel(b.x, b.y, b.w, b.t, [ink, teal, orange][i]) + (i < 2 ? arrow(450, b.y + 65, 450, b.y + 100) : '')).join('') + text(450, 480, 'Task changes apply equally', 25), 'Contingency sequence: verify simulator, attempt MAPPO then IPPO, and if needed retain scripted movement while learning sending decisions.');
    case 'team': return svg(
      [{ x: 150, name: 'Ian', task: 'Environment', color: orange }, { x: 450, name: 'Afaq', task: 'Learning', color: teal }, { x: 750, name: 'Raiqah', task: 'Evaluation', color: gold }].map((p, i) => node(p.x, 240, p.name[0], p.color, 54) + text(p.x, 350, p.name, 28) + text(p.x, 390, p.task, 22) + (i < 2 ? path(`M${p.x + 60} 240 H${p.x + 240}`, line, 2) : '')).join('') + text(450, 485, 'Shared interfaces and mission traces', 24), 'Ian owns environment and communication. Afaq owns learning and integration. Raiqah owns baselines and empirical analysis.');
    case 'timeline': {
      const names = ['Rules and tests', 'Environment and scripts', 'Learning pilots', 'Main comparison', 'Components and analysis', 'Report and recording'];
      const spans = [[0, 1], [0, 2], [1, 2], [2, 2], [3, 2], [4, 2]];
      return svg([7, 8, 9, 10, 11, 12].map((w, i) => text(350 + i * 90, 80, `W${w}`, 22) + path(`M${350 + i * 90} 105 V440`, '#d2d3c8', 1)).join('') +
        names.map((label, i) => text(260, 145 + i * 53, label, 19, ink, 'end') + rect(322 + spans[i][0] * 90, 123 + i * 53, spans[i][1] * 90 - 10, 29, [ink, ink, teal, teal, orange, orange][i], 3)).join('') +
        text(450, 500, 'W8: verified scripts     W9: pilot decision', 24), 'Course weeks seven through twelve. Verified direct and relay scripts by week eight and learning pilot and fallback decisions by week nine.');
    }
    default: return '';
  }
}

// Accessible, network-free fallback for systems without WebGL.
export function worldFallback(scene) {
  return svg(grid(185, 75, 12, 8, 44, '#c3c9be', 96) +
    [[7, 6], [8, 6], [8, 5]].map(([x, y]) => rect(185 + x * 44, 75 + (7 - y) * 44, 42, 42, ink, 2)).join('') +
    node(185 + 1.5 * 44, 75 + 6.5 * 44, 'L', ink, 20) + node(185 + 5.5 * 44, 75 + 6.5 * 44, 'R1', orange, 20) + node(185 + 9.5 * 44, 75 + 3.5 * 44, 'R2', teal, 20) + node(185 + 2.5 * 44, 75 + 2.5 * 44, 'R3', gold, 20) +
    arrow(185 + 9.5 * 44, 75 + 3.5 * 44, 185 + 5.5 * 44, 75 + 6.5 * 44, teal, true) + arrow(185 + 5.5 * 44, 75 + 6.5 * 44, 185 + 1.5 * 44, 75 + 6.5 * 44, orange, true), `Two-dimensional rover and lander illustration for ${scene}.`);
}
