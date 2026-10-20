import assert from 'node:assert/strict';
import { chapters, detailChapters } from '../src/content.js';
import { storyboard, sampleStory } from '../src/storyboard.js';
import { packetLesson, packetSVG, relayLesson, relaySVG, missionMemoryLesson, missionMemorySVG, recordMemorySVG } from '../src/communication.js';

const infoAt = (story, time) => ({ map: story.map, story, ...sampleStory(story, time) });
const key = record => `${record.x},${record.y}`;

const memory = storyboard('mission-memory');
const initial = missionMemoryLesson(infoAt(memory, 0));
assert(initial, 'Mission memory needs a real two-send provenance chain');
assert(!memory.initial.lander.has(initial.recordKey), 'The spotlight must not be an initially shared or previously uploaded tile');
assert(!memory.initial.rovers[initial.relay].known.has(initial.recordKey), 'The receiving teammate must actually learn the spotlight record');
assert(initial.handoff.packet.some(record => key(record) === initial.recordKey));
assert(initial.forward.packet.some(record => key(record) === initial.recordKey));

const peerArrival = initial.peer.at + initial.peer.length;
const landerArrival = initial.lander.at + initial.lander.length;
for (const [time, expectedPeer, expectedLander] of [[0, false, false], [peerArrival, true, false], [landerArrival, true, true]]) {
  const info = infoAt(memory, time), lesson = missionMemoryLesson(info), svg = missionMemorySVG(info, time);
  assert.equal(lesson.peerKnown.has(lesson.recordKey), expectedPeer, `Teammate state at ${time}`);
  assert.equal(lesson.landerKnown.has(lesson.recordKey), expectedLander, `Lander state at ${time}`);
  assert(svg.includes(`data-map-owner="R${lesson.relay + 1}" data-record="${lesson.recordKey}" data-record-known="${expectedPeer}"`));
  assert(svg.includes(`data-map-owner="L" data-record="${lesson.recordKey}" data-record-known="${expectedLander}"`));
}
assert.deepEqual(initial.peer.frame.before.lander, initial.peer.frame.after.lander, 'A peer handoff must leave every lander record unchanged');

const packet = storyboard('packet'), outgoing = packetLesson(infoAt(packet, 0));
assert(outgoing.transfer.packet.length <= 16);
assert.deepEqual(outgoing.queue.slice(0, 16), outgoing.transfer.packet, 'The preview must match the simulator selection, including tie breaking');
assert(outgoing.duplicate && outgoing.before.has(key(outgoing.duplicate)), 'A depicted duplicate must already exist before delivery');
assert(outgoing.fresh.every(record => !outgoing.before.has(key(record)) && outgoing.after.has(key(record))));

const relay = storyboard('relay'), relayExample = relayLesson(infoAt(relay, 0));
assert(relayExample.spotlight, 'The relay must follow the same genuinely new tile through both sends');
assert(relayExample.forward.packet.some(record => key(record) === key(relayExample.spotlight)));

const question = storyboard('question'), openingExample = relayLesson(infoAt(question, 0));
assert(openingExample.spotlight, 'The main opening follows a genuine new tile through both sends');
assert.equal(question.events.length, 2, 'The opening contains exactly the narrated two-hop example');
assert.deepEqual(question.events[0].frame.before.lander, question.events[0].frame.after.lander, 'The opening peer send cannot update the lander');
assert(question.events[1].frame.after.lander.has(key(openingExample.spotlight)), 'The same opening record reaches the lander on the following step');

const credit = storyboard('credit'), poi = { x: 4, y: 2 };
assert(credit.initial.rovers[0].known.has(key(poi)));
assert(!credit.initial.lander.has(key(poi)));
assert(credit.events.find(event => event.frame.transfers.some(transfer => transfer.recipient === 'L')).frame.after.lander.has(key(poi)));
assert(recordMemorySVG(credit.map, credit.initial.lander, '#e5c792', poi).includes('4,2'));

const chapterById=new Map([...detailChapters,...chapters].map(chapter=>[chapter.id,chapter]));
const durationOf=id=>chapterById.get(id).duration;
for (const [story, render, duration] of [[memory, missionMemorySVG, durationOf('mission-memory')], [packet, packetSVG, durationOf('packet')], [relay, relaySVG, durationOf('relay')], [question, relaySVG, durationOf('question')]]) {
  for (let time = 0; time <= duration; time += .25) {
    const svg = render(infoAt(story, time), time);
    assert(svg.startsWith('<svg'));
    assert(!/NaN|undefined/.test(svg), `Invalid geometry at ${time}`);
  }
}
console.log('Communication checks passed: genuine record provenance, separate recipient updates, packet order and duplicate merging.');
