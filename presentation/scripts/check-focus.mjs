import assert from 'node:assert/strict';
import { storyboard } from '../src/storyboard.js';
import { canContact, key } from '../src/rules.js';
import { cue } from '../src/timeline.js';
import { focusState, attentionLevels, receivedRecords, receptionEmphasis } from '../src/focus.js';

const position = rover => [rover.x, rover.y];
const sees = (rover, peer) => rover.visible.some(cell => key(cell) === key(position(peer)));

// Turning can remove a peer from the camera without changing radio contact.
// The contact indicator must therefore be justified by a genuinely hidden peer.
const peers = storyboard('peers'), firstTurn = peers.events[0].frame;
assert(sees(firstTurn.before.rovers[0], firstTurn.before.rovers[1]), 'R2 is visible before the first turn');
assert(!sees(firstTurn.after.rovers[0], firstTurn.after.rovers[1]), 'R2 leaves the sensing footprint when R1 turns east');
for (const state of [firstTurn.before, firstTurn.after, peers.events.at(-1).frame.after]) {
  assert(canContact(position(state.rovers[0]), position(state.rovers[1]), peers.map.hazards), 'Heading changes preserve the eligible R2 radio link');
}
assert.deepEqual(position(firstTurn.before.rovers[0]), position(firstTurn.after.rovers[0]), 'The visibility change comes from turning in place');
assert.deepEqual(position(firstTurn.before.rovers[1]), position(firstTurn.after.rovers[1]), 'The teammate does not move out of view');

// The private-map demonstration first grows through exploration, then gains
// actual peer-only knowledge. A packet cannot merely duplicate cells revealed
// by the receiver's own simultaneous move and still teach this distinction.
const privateMap = storyboard('private-map'), exploring = privateMap.events[5];
assert.equal(exploring.frame.actions[0], 'forward');
assert.equal(exploring.frame.after.rovers[0].result, 'moved');
assert(!exploring.frame.transfers.some(transfer => transfer.sender === 0), 'Exploration does not spend R1\'s action sending');
const selfDiscoveries = [...exploring.frame.after.rovers[0].known].filter(([cell, record]) => record.self && !exploring.frame.before.rovers[0].known.has(cell));
assert(selfDiscoveries.length > 0, 'The narrated exploration move adds newly sensed cells');
assert(exploring.at >= cue('private-map', 'Watch the map grow') - .1);
assert(exploring.at + exploring.length <= cue('private-map', 'Watch the map grow', 'end') + .1);

const receiving = privateMap.events[6].frame, incoming = receiving.transfers.find(transfer => transfer.sender === 1 && transfer.recipient === '0');
assert(incoming && incoming.fresh > 0, 'R2 sends useful records to R1');
assert.equal(receiving.after.rovers[0].result, 'moved', 'R1 receives while continuing to explore');
assert(canContact(position(receiving.before.rovers[0]), position(receiving.before.rovers[1]), privateMap.map.hazards), 'The peer upload has a valid pre-movement link');
const peerOnly = incoming.packet.filter(record => {
  const cell = `${record.x},${record.y}`, learned = receiving.after.rovers[0].known.get(cell);
  return !receiving.before.rovers[0].known.has(cell) && learned && learned.self === false;
});
assert(peerOnly.length > 0, 'Some received records remain outside R1\'s own observations after movement');
for (const record of peerOnly) {
  const cell = `${record.x},${record.y}`;
  assert(!receiving.after.rovers[0].visible.some(candidate => key(candidate) === cell), 'Peer-only records are outside the current sensing footprint');
  assert(privateMap.events.at(-1).frame.after.rovers[0].known.has(cell), 'Peer records persist in memory');
}

const boundaries = storyboard('boundaries'), attempt = boundaries.events[0].frame;
assert.equal(attempt.after.rovers[0].result, 'blocked', 'The rover cannot enter the lander tile');
assert.deepEqual(position(attempt.before.rovers[0]), position(attempt.after.rovers[0]), 'The failed attempt leaves the rover in place');
assert.equal(attempt.after.time, attempt.before.time + 1, 'A failed attempt consumes one simulator step');
assert(boundaries.events[0].at >= cue('boundaries', 'Watch this attempt'), 'The failed attempt begins after the viewer is asked to watch');
assert(boundaries.events[0].at + boundaries.events[0].length <= cue('boundaries', 'Watch this attempt', 'end'), 'The failed attempt ends within its narrated sentence');
assert(boundaries.events[1].at >= cue('boundaries', 'Watch this attempt', 'end'), 'Turning away cannot occur while the caption still describes the failed attempt');

// Subject IDs alone do not resolve "this rover": the opening must visibly
// select the actual explorer, then transfer attention with the narration.
const opening = focusState('question', .5), openingLevels = attentionLevels(opening);
assert.equal(opening.target, 1, 'The opening phrase selects teal R2, the rover outside lander contact');
assert.equal(opening.strength, 1);
assert(openingLevels[1] > openingLevels[0] && openingLevels[1] > openingLevels[2], 'The selected explorer is more prominent than both teammates');
assert.equal(focusState('question', cue('question', 'That teammate') + .1).target, 0, 'Attention transfers to the forwarding teammate as it is named');
assert.equal(focusState('relay', cue('relay', "Now the lander's map changes") + .1).target, 'L', 'The lander receives attention when its map updates');
assert.equal(focusState('question', cue('question', 'Each send occupies') + .1).secondary, 0, 'Both senders stay identifiable while the action cost is explained');
assert.equal(focusState('world', 0).target, null, 'The initial world overview gives the three rovers equal attention');
assert.equal(focusState('world', cue('world', 'Each rover has') + .1).target, 0, 'The local-view explanation selects its actual rover');
assert.equal(focusState('world', cue('world', 'Rovers move') + .1).target, 0, 'The compact action demonstration selects the actual moving rover');
assert.equal(focusState('boundaries', cue('boundaries', 'Watch this attempt') + .1).target, 0, 'The attempted move selects the actual moving rover');

const received = receivedRecords(privateMap), arrival = privateMap.events[6].at + privateMap.events[6].length;
assert.equal(received.event, privateMap.events[6], 'Received-record emphasis uses the actual incoming event');
for (const record of peerOnly) assert(received.records.some(candidate => `${candidate.x},${candidate.y}` === `${record.x},${record.y}`), 'Received-record emphasis includes the genuinely unseen coordinates');
assert.equal(receptionEmphasis('private-map', arrival - .01, privateMap).strength, 0, 'Remote records cannot be highlighted before arrival');
assert(receptionEmphasis('private-map', arrival, privateMap).strength > 0, 'Remote records are highlighted at the actual arrival');
assert.equal(receptionEmphasis('private-map', arrival + 5, privateMap).strength, 0, 'The arrival highlight settles after the explanation');
for (const name of ['private-map','perspective']) {
  const incoming = receivedRecords(storyboard(name));
  assert(incoming.records.length > 0, `${name}: reception emphasis has peer-only cells to show`);
  for (const record of incoming.records) {
    const cell = `${record.x},${record.y}`;
    assert.equal(incoming.event.frame.after.rovers[0].known.get(cell).self, false, `${name}: reception emphasis excludes cells sensed during the receiver's simultaneous move`);
    assert(!incoming.event.frame.after.rovers[0].visible.some(candidate => key(candidate) === cell), `${name}: highlighted remote cells remain outside the receiver's view`);
  }
}

console.log(`Focus choreography checks passed: a visible peer becomes radio-only, exploration adds ${selfDiscoveries.length} cells, and ${peerOnly.length} received cells remain peer-only.`);
