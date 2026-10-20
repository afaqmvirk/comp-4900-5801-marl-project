import assert from 'node:assert/strict';
import { chartSVG, comparisonSVG, riskSVG } from '../src/overlays.js';
import { cue, visualState } from '../src/timeline.js';
import { storyboard } from '../src/storyboard.js';
import { canContact } from '../src/rules.js';

// A final marker must never float ahead of a trace that is still drawing.
const finalOpacity = svg => Number(svg.match(/data-coverage-final="true" opacity="([^"]+)"/)[1]);
for (const progress of [0, .5, .9, .99, .9999]) {
  assert.equal(finalOpacity(chartSVG(0, 'evaluation', { progress, final: 1 })), 0);
}
assert.equal(finalOpacity(chartSVG(0, 'evaluation', { progress: 1, final: 1 })), 1);
const measurements = cue('evaluation', 'Our main measurements');
assert.equal(finalOpacity(chartSVG(measurements + 2.4, 'evaluation', visualState('evaluation', measurements + 2.4))), 0);
assert.equal(finalOpacity(chartSVG(measurements + 3.01, 'evaluation', visualState('evaluation', measurements + 3.01))), 1);

// Complete the second hop and hold its delivered record before the critic cut.
const landerFill = svg => svg.match(/<rect x="963" y="448"[^>]*fill="([^"]+)"/)[1];
const relayStart = cue('risks', 'During training'), criticStart = cue('risks', 'If MAPPO stalls');
const relayTime = fraction => relayStart + (criticStart - relayStart) * fraction;
const beforeArrival = relayTime(.6);
assert.equal(landerFill(riskSVG(beforeArrival, visualState('risks', beforeArrival))), '#1e3038');
for (const time of [relayTime(.82), relayTime(.9), criticStart - .01]) {
  assert.equal(landerFill(riskSVG(time, visualState('risks', time))), '#e6c58d');
}
assert.match(riskSVG(criticStart + .01, visualState('risks', criticStart + .01)), /Local critics/);

// The direct reporter turns on its current tile, moves along the facing
// cardinal direction, then remains still for its final radio transmission.
const directPose = progress => comparisonSVG(0, { directProgress: progress })
  .match(/data-comparison-rover="direct" transform="translate\(([-\d.]+) ([-\d.]+)\) rotate\(([-\d.]+)\)/)
  .slice(1).map(Number);
const close = (actual, expected) => assert(Math.abs(actual - expected) < 1e-7, `${actual} != ${expected}`);
for (let action = 0; action < 9; action++) {
  const start = directPose(.8 * action / 9), end = directPose(.8 * (action + 1) / 9);
  const middle = directPose(.8 * (action + .5) / 9);
  if ([0, 1, 5].includes(action)) {
    close(start[0], end[0]); close(start[1], end[1]);
    close(end[2] - start[2], 90); close(middle[2] - start[2], 45);
  } else {
    close(start[2], end[2]); close(middle[2], start[2]);
    if (action < 5) {
      close(end[0], start[0]); close(end[1] - start[1], 50); close(start[2], 180);
    } else {
      close(end[1], start[1]); close(end[0] - start[0], -50); close(start[2], 270);
    }
  }
}
assert.deepEqual(directPose(.8), directPose(.9));
assert.deepEqual(directPose(.9), directPose(1));

// "Now a teammate comes into radio contact" needs a real contact transition.
// The subsequent report must still teach reception beyond the local camera.
const perspective = storyboard('perspective'), contact = perspective.events[4];
const linked = state => {
  const [a, b] = state.rovers;
  return canContact([a.x, a.y], [b.x, b.y], perspective.map.hazards);
};
assert(!linked(perspective.initial), 'The peer starts outside radio contact');
perspective.events.slice(0, 4).forEach(event => assert(!linked(event.frame.after), 'Contact cannot happen before its cue'));
assert(!linked(contact.frame.before) && linked(contact.frame.after), 'The narrated peer move creates contact');
assert(contact.at >= cue('perspective', 'Now a teammate'));
assert(contact.at + contact.length <= cue('perspective', 'Now a teammate', 'end'));
const incoming = perspective.events[6];
const newNorthernRecords = incoming.frame.transfers.flatMap(transfer => transfer.packet)
  .filter(record => record.y === 10 && !incoming.frame.before.rovers[0].known.has(`${record.x},${record.y}`));
assert(newNorthernRecords.length > 0, 'The packet includes new northern cells');
assert(newNorthernRecords.every(record => incoming.frame.after.rovers[0].known.get(`${record.x},${record.y}`).self === false), 'Northern cells arrive through radio, not local sight');

console.log('Diagram checks passed: endpoint reveal, completed delivery hold, cardinal turns, and cue-aligned radio contact with unseen received records.');
