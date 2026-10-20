import assert from 'node:assert/strict';
import { chapters, detailChapters } from '../src/content.js';
import { storyboard, sampleStory } from '../src/storyboard.js';
import { canContact } from '../src/rules.js';
import { cue, visualState } from '../src/timeline.js';
import { packetLesson, packetSVG, relayLesson, relaySVG } from '../src/communication.js';

const sameTime = (actual, expected, message) => assert(Math.abs(actual - expected) < 1e-8, message);
const recordKey = record => `${record.x},${record.y}`;
const midpoint = (id, fragment) => (cue(id, fragment) + cue(id, fragment, 'end')) / 2;
const infoAt = (story, time) => ({ ...sampleStory(story, time), map: story.map, story });

// These are narrative promises about real state transitions, including the
// important counterexample: a duplicate packet must not increase coverage.
for (const name of ['credit', 'reward']) {
  const story = storyboard(name), [crossing, first, duplicate] = story.events;
  assert(story.initial.rovers[0].known.has('4,2'), `${name}: the rover sees the POI before crossing`);
  assert(!story.initial.lander.has('4,2'), `${name}: local sensing cannot update the lander`);
  assert.equal(crossing.frame.after.lander.size, story.initial.lander.size, `${name}: crossing earns no coverage`);
  assert(first.frame.transfers[0].fresh > 0, `${name}: the first upload must add records`);
  assert(first.frame.after.lander.has('4,2'), `${name}: the first upload delivers the tracked POI`);
  assert(duplicate.frame.transfers[0].packet.some(record => recordKey(record) === '4,2'), `${name}: the repeated packet includes the same POI`);
  assert.equal(duplicate.frame.transfers[0].fresh, 0, `${name}: the second packet contains only duplicates`);
  assert.equal(duplicate.frame.before.lander.size, duplicate.frame.after.lander.size, `${name}: duplicates leave coverage unchanged`);
}

for (const name of ['actions', 'perspective']) {
  const story = storyboard(name);
  const receiving = story.events.find(event => event.frame.transfers.some(transfer => transfer.recipient === '0'));
  assert(receiving, `${name}: an incoming packet must actually exist`);
  assert.equal(receiving.frame.after.rovers[0].result, 'moved', `${name}: reception happens while the receiver moves`);
  assert(receiving.frame.after.rovers[0].inbox[0].fresh > 0, `${name}: reception reveals genuinely new cells`);
}
const actions = storyboard('actions');
assert.equal(actions.events[4].frame.actions[0], 'send:1');
assert.deepEqual(
  [actions.events[4].frame.before.rovers[0].x, actions.events[4].frame.before.rovers[0].y],
  [actions.events[4].frame.after.rovers[0].x, actions.events[4].frame.after.rovers[0].y],
  'The sender spends the action in place',
);

// Real protocol eligibility and packet contents must still underlie every
// teaching animation after the scenario changes.
for (const chapter of new Map([...detailChapters, ...chapters].map(chapter => [chapter.id, chapter])).values()) {
  const story = storyboard(chapter.id);
  for (const event of story.events) for (const transfer of event.frame.transfers) {
    const sender = event.frame.before.rovers[transfer.sender];
    const recipient = transfer.recipient === 'L' ? story.map.lander : event.frame.before.rovers[Number(transfer.recipient)];
    const recipientPosition = Array.isArray(recipient) ? recipient : [recipient.x, recipient.y];
    assert(canContact([sender.x, sender.y], recipientPosition, story.map.hazards), `${chapter.id}: each displayed send needs a valid link`);
    assert(transfer.packet.length <= 16, `${chapter.id}: packets respect capacity`);
    assert(transfer.packet.every(record => sender.known.has(recordKey(record))), `${chapter.id}: outgoing records predate reception`);
  }
}

// Sentence boundaries control the demonstration. Moving the prose must not
// silently put a reveal or arrival ahead of the explanation.
const firstRow = cue('view', 'One cell ahead'), secondRow = cue('view', 'Two cells ahead'), finalRows = cue('view', 'The next rows');
assert.equal(visualState('view', firstRow - .01).rows, 0);
assert.equal(visualState('view', firstRow + .01).rows, 1);
assert.equal(visualState('view', secondRow + .01).rows, 2);
assert.equal(visualState('view', finalRows + .01).rows, 3);
assert.equal(visualState('view', cue('view', 'The next rows', 'end') - .01).rows, 4);
sameTime(storyboard('view').events[0].at, cue('view', 'Now turn the rover'), 'The footprint turns with its narration cue');

const relay = storyboard('relay'), peer = relay.events[0], upload = relay.events[1];
assert(peer.at >= cue('relay', 'In the first step'), 'The peer send begins within its narrated step');
assert(peer.at + peer.length < cue('relay', "The teammate's map changes"), 'The teammate map is filled before the narration points to its change');
assert(upload.at >= cue('relay', 'On the next step'), 'Forwarding waits for the next narrated step');
assert(upload.at + upload.length < cue('relay', "Now the lander's map changes"), 'The lander is filled before the narration points to its change');
assert.equal(peer.frame.before.lander.size, peer.frame.after.lander.size, 'The first handoff cannot alter the lander');
assert(upload.frame.after.lander.size > upload.frame.before.lander.size, 'The subsequent upload changes the lander');

assert(visualState('training', midpoint('training', 'During training')).critic > 0, 'The critic appears during training');
assert.equal(visualState('training', cue('training', 'At execution time')).critic, 0, 'The critic is absent as execution begins');
assert.equal(visualState('training', midpoint('training', 'At execution time')).update, 0, 'Execution has no central training update');
const gap = visualState('evaluation', midpoint('evaluation', 'To explain the difference'));
assert(gap.maps && !gap.chart, 'Show received versus known maps during the information-gap explanation');
const paths = visualState('evaluation', midpoint('evaluation', 'Average coverage over time'));
assert(paths.chart && !paths.maps && paths.second > .9, 'Show both illustrative curves during the coverage-over-time explanation');

// Packet and relay panels derive their concrete coordinates, duplicates, and
// arrival states from the same snapshots that drive the 3D demonstration.
const packetStory = storyboard('packet'), packet = packetLesson({ story: packetStory });
assert(packet && packet.duplicate && packet.fresh.length > 0, 'The packet lesson contains both a real duplicate and new records');
assert.deepEqual(packet.queue.slice(0, 16).map(recordKey), packet.transfer.packet.map(recordKey), 'Show the protocol-selected oldest-first packet');
assert.equal(packet.fresh.length, packet.transfer.fresh);
assert(packet.before.has(recordKey(packet.duplicate)), 'The duplicate already exists before arrival');
const packetMarkup = packetSVG(infoAt(packetStory, packet.event.at + packet.event.length + 3), packet.event.at + packet.event.length + 3);
assert(!/NaN|undefined/.test(packetMarkup), 'Packet panel has valid coordinates and labels');

const relayDetail = relayLesson({ story: relay });
assert(relayDetail?.spotlight, 'The relay follows one genuinely new record through both sends');
const tracked = recordKey(relayDetail.spotlight);
const peerArrival = infoAt(relay, peer.at + peer.length);
assert(peerArrival.shown.rovers[relayDetail.relay].known.has(tracked), 'The addressed peer learns the tracked record at arrival');
assert(!peerArrival.shown.lander.has(tracked), 'The lander still lacks that record after the peer arrival');
assert(infoAt(relay, upload.at + upload.length).shown.lander.has(tracked), 'The same record reaches the lander on the following send');
assert(!/NaN|undefined/.test(relaySVG(peerArrival, peer.at + peer.length)), 'Relay panel has valid coordinates and labels');

console.log('Lesson checks passed: duplicate coverage, useful reception while moving, valid links, cue timing, and snapshot-based packet/relay panels.');
