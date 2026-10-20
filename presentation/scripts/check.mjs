import assert from 'node:assert/strict';
import { chapters, totalDuration, chapterStart } from '../src/content.js';
import { canContact, visibleCells, clearLine } from '../src/rules.js';
import { Simulation, example, makeEpisode } from '../src/simulation.js';
import { storyboard, sampleStory } from '../src/storyboard.js';
import { captionCues, captionAt, captionWindow } from '../src/captions.js';
import { fastSeek, advanceSeek, sceneTime, playbackTime } from '../src/playback.js';
assert(totalDuration >= 900 && totalDuration <= 960, 'Focused 15–16 minute main cut');
assert.equal(new Set(chapters.map(c => c.id)).size, chapters.length);
chapters.forEach(c => { assert(c.script && c.points.length && c.cue); assert(c.script.split(/\s+/).length / c.duration * 60 <= 165, `${c.id}: narration too dense`); });
assert.equal(canContact([9, 4], [1, 1], example.hazards), false);
assert.equal(canContact([9, 4], [5, 1], example.hazards), true);
assert.equal(canContact([5, 1], [1, 1], example.hazards), true);
assert.equal(canContact([0, 0], [6, 6]), true, 'Coordinate-wise radio bound');
assert.equal(clearLine([0, 0], [2, 2], [[1, 0]]), false, 'Corner-touching hazards occlude');
const visible = visibleCells([9, 4], [0, 1], 12, 8, example.hazards);
assert(visible.some(([x, y]) => x === 8 && y === 5), 'First hazard is visible');
assert(!visible.some(([x, y]) => x === 8 && y === 6), 'Terrain behind hazard is hidden');
const relay = makeEpisode('relay');
assert(relay.frames[0].after.rovers[0].inbox[0].fresh > 0);
assert.equal(relay.frames[0].before.lander.size, relay.frames[0].after.lander.size, 'Peer send cannot update L');
assert(relay.frames[1].after.lander.size > relay.frames[1].before.lander.size, 'Next-step forward updates L');
const firstNew = relay.frames[0].after.rovers[0].inbox[0].records.find(r => !relay.frames[0].before.rovers[0].known.has(`${r.x},${r.y}`));
assert(relay.frames[1].transfers[0].packet.some(r => r.x === firstNew.x && r.y === firstNew.y));
const receiving = makeEpisode('receiving').frames[0];
assert.equal(receiving.after.rovers[0].x, receiving.before.rovers[0].x - 1);
assert(receiving.after.rovers[0].inbox.length, 'Moving rover can receive');
const long = makeEpisode('long-sends');
assert.equal(long.frames[0].after.rovers[0].inbox.length, 0, 'Two-step packet cannot arrive after one step');
assert(long.frames[1].after.rovers[0].inbox.length > 0);
assert.equal(long.frames[0].before.rovers[1].x, long.frames[1].after.rovers[1].x);
const conflict = makeEpisode('collisions');
assert.equal(conflict.frames[0].after.rovers[0].result, 'same destination');
assert.equal(conflict.frames[0].after.rovers[1].result, 'same destination');
assert.equal(conflict.frames[3].after.rovers[0].x, 5, 'Following into vacated tile works');
const swapMap = { width: 5, height: 5, lander: [0, 0], hazards: [], pois: [], rovers: [[2, 2, 1], [3, 2, 3]] };
assert.equal(new Simulation(swapMap).step(['forward', 'forward']).after.rovers[0].result, 'swap blocked');
const sim = new Simulation(example);
const step = sim.step(['send:L', 'send:0', 'wait']);
assert(step.transfers[0].packet.every(r => step.before.rovers[0].known.has(`${r.x},${r.y}`)), 'Packets are chosen before reception');
assert(chapterStart(chapters.findIndex(c=>c.id==='baseline'))<180, 'Name the environment-goal-algorithm baseline within three minutes');
assert(chapterStart(chapters.findIndex(c=>c.id==='training'))<450, 'Reach the learning mechanism before the halfway point');
assert(chapters.some(c=>c.id==='ablations'), 'Component comparisons get a dedicated explanation');
assert.equal(chapters.at(-1).id,'evaluation', 'Measure performance at the end');
for(const chapter of chapters){
  const shot=storyboard(chapter.id);
  assert(chapter.duration>0,`${chapter.id}: missing chapter duration`);
  assert(Math.abs(sceneTime(chapter,chapter.duration)-(chapter.sceneDuration??chapter.duration))<1e-10,`${chapter.id}: playback must reach the final scene cue`);
  for(const event of shot.events){
    assert(playbackTime(chapter,event.at+event.length)<=chapter.duration, `${chapter.id}: action extends past chapter`);
    const cueTime=playbackTime(chapter,event.at+event.length/2);
    const sample=sampleStory(shot,sceneTime(chapter,cueTime));
    assert.equal(sample.active,event,`${chapter.id}: retimed seek must select the expected action`);
    assert(Math.abs(sample.fraction-.5)<1e-10,`${chapter.id}: retimed action must play continuously`);
  }
  const end=sampleStory(shot,sceneTime(chapter,chapter.duration)),later=sampleStory(shot,sceneTime(chapter,chapter.duration+100));
  assert.deepEqual(end.shown,later.shown,`${chapter.id}: final state must hold without looping`);
}
const credit=storyboard('credit');
assert(!credit.initial.lander.has('4,2'),'A locally seen POI is not automatically reported');
assert(credit.initial.rovers[0].known.has('4,2'),'The POI is sensed before crossing');
assert.equal(credit.events[0].frame.after.lander.size,credit.initial.lander.size,'Crossing does not award coverage');
assert(credit.events[1].frame.after.lander.has('4,2'),'The addressed arrival reports the POI');
assert(credit.events[2].frame.transfers[0].packet.some(r=>r.x===4&&r.y===2),'A peer can deliver a duplicate of the same POI');
const replayRelay=storyboard('relay');
assert.equal(replayRelay.events[0].frame.before.lander.size,replayRelay.events[0].frame.after.lander.size);
assert(replayRelay.events[1].frame.after.lander.size>replayRelay.events[1].frame.before.lander.size);
const pov=storyboard('perspective');
assert.equal(pov.events[5].frame.transfers[0].recipient,'1','POV demonstrates an addressed peer send');
assert.equal(pov.events[6].frame.after.rovers[0].result,'moved');
assert(pov.events[6].frame.after.rovers[0].inbox.length,'POV receives while moving');
const radio=storyboard('radio-block');
assert(!canContact([4,4],[8,4],radio.map.hazards));
assert(canContact([4,2],[8,4],radio.map.hazards),'Moving around the hazard clears the radio line');
const traffic=storyboard('collisions');
assert.equal(traffic.events[0].frame.after.rovers[0].result,'same destination');
assert.equal(traffic.events[2].frame.after.rovers[0].result,'swap blocked');
assert(traffic.events[5].frame.after.rovers.slice(0,2).every(r=>r.result==='moved'),'Both followers and leaders advance');
for(const chapter of chapters){
  const cues=captionCues(chapter.script,chapter.duration);
  assert.equal(cues.map(c=>c.text).join(' '),chapter.script.replace(/\s+/g,' ').trim(),'Captions preserve the full natural script');
  assert(cues.every(c=>c.text.split(/\s+/).length<=24),'Captions stay readable');
  assert.equal(cues[0].start,0);assert.equal(cues.at(-1).end,chapter.duration);
  for(const cue of cues)assert.equal(captionAt(cues,(cue.start+cue.end)/2),cue.text,'Seeking selects the correct spoken caption');
}
for(const [from,to] of [[0,5],[20,15],[4,27]]){
  const motion=fastSeek(from,to);let previous=from;
  for(let i=0;i<100;i++){
    const next=advanceSeek(motion,.016);
    assert(next.time>=Math.min(from,to)&&next.time<=Math.max(from,to),'Fast-forward never overshoots');
    assert(to>=from?next.time>=previous:next.time<=previous,'Seeking moves continuously toward its target');
    previous=next.time;
  }
  assert.equal(previous,to,'Forward and reverse skips settle exactly');
}
const captionTrack=chapters.flatMap((c,i)=>captionCues(c.script,c.duration).map(cue=>({...cue,start:cue.start+chapterStart(i),end:cue.end+chapterStart(i)})));
for(let i=0;i<captionTrack.length;i++){
  const cue=captionTrack[i],window=captionWindow(captionTrack,(cue.start+cue.end)/2);
  assert.equal(window.current,cue.text);
  assert.deepEqual(window.upcoming,captionTrack.slice(i+1,i+3).map(c=>c.text),'Read-ahead stays correct across chapter boundaries and seeks');
}
assert.deepEqual(captionWindow([],0),{current:'',upcoming:[]});
assert.deepEqual(captionWindow(captionTrack,totalDuration).upcoming,[],'The end of the film has no stale preview lines');
console.log(`${chapters.length} chapters, ${totalDuration}s, ${chapters.reduce((n,c)=>n+c.script.split(/\s+/).length,0)} narration words. Rule and relay checks passed.`);
console.log(chapters.map((c,i)=>`${String(i+1).padStart(2,'0')} ${chapterStart(i)}s ${c.title}`).join('\n'));
