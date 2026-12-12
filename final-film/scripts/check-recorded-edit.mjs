import assert from 'node:assert/strict';
import fs from 'node:fs';
import {chapters,pieces,totalDuration,proposalCommit} from '../src/proposal-content.js';
import {cue,activeBeat} from '../src/proposal-timeline.js';
import {Simulation,example} from '../src/proposal-simulation.js';
import {canContact,allowedActions,visibleCells} from '../src/proposal-rules.js';
import {storyboard,sampleStory} from '../src/proposal-storyboard.js';
assert.equal(proposalCommit,'a79cc4f2c2e45920a7353e266b1e9bbc82991394');
assert(totalDuration>=300&&totalDuration<=480,'The complete presentation must last five to eight minutes');
assert(pieces.filter(p=>p.source!=='Afaq').reduce((n,p)=>n+p.duration,0)>290,'Most narration should reuse the supplied recordings');
assert(pieces.filter(p=>p.source==='Afaq').reduce((n,p)=>n+p.duration,0)<160,'Keep the remaining narration close to two and a half minutes');
assert(pieces.filter(p=>p.source==='A').reduce((n,p)=>n+p.text.split(/\s+/).length,0)>=270,'Preserve Ian\'s expanded narration while tightening pauses');
assert(pieces.every(p=>p.status==='EDITED'&&p.audioSpans?.length),'Every section must use recorded audio');
assert(pieces.reduce((n,p)=>n+p.pauseSecondsRemoved,0)>10,'Tighten the measured awkward pauses');
assert(!pieces.some(p=>p.source==='B'&&p.in<326.11&&p.out>324.5),'Exclude the independently verified colours false start');
assert(!chapters.some(c=>/responsibilit|weeks 7|checkpoint/i.test(c.title)),'Requested logistics sections are removed');
assert(canContact([0,0],[63,63],[]),'Radio has no distance limit');
assert(!canContact([0,0],[4,4],[[2,1]]),'A corner touch blocks radio');
assert(!canContact([9,4],example.lander,example.hazards),'The figure link is blocked by a hazard, not range');
const relay=storyboard('relay');assert.equal(relay.events.length,2);
assert(relay.events[0].frame.after.rovers[0].known.size>relay.initial.rovers[0].known.size);
assert.deepEqual(relay.events[0].frame.before.lander,relay.events[0].frame.after.lander);
const gained=[...relay.events[0].frame.after.rovers[0].known.keys()].filter(k=>!relay.initial.rovers[0].known.has(k));
assert(gained.length);assert(gained.every(k=>relay.events[1].frame.after.lander.has(k)));
const full=new Simulation({width:16,height:16,lander:[1,1],rovers:[[5,5,0],[10,10,0],[2,2,0]],hazards:[],pois:[]});assert.equal(full.packet(0).length,full.rovers[0].known.size);assert(full.packet(0).length>16,'Entire-map sends exceed the retired 16-record cap');
const s=new Simulation(example);
const simultaneous=s.step(['send:L','send:0','idle']);
assert(gained.some(k=>!simultaneous.after.lander.has(k)),'A same-step send cannot forward its incoming records');
const collision=storyboard('collisions');assert(collision.events[0].frame.after.rovers.slice(0,2).every(r=>r.result==='same destination'));
assert(collision.events[2].frame.after.rovers.slice(0,2).every(r=>r.result==='occupied at start'));
assert.equal(collision.events.at(-1).frame.after.rovers[0].result,'occupied at start');assert.equal(collision.events.at(-1).frame.after.rovers[1].result,'moved');
const credit=storyboard('credit');assert.equal(credit.events.at(-1).frame.deltaL,0,'Duplicates have no new lander credit');
assert(credit.events[1].frame.deltaP>0,'A newly reported POI earns its extra term');
const pos=example.rovers.map(([x,y])=>({x,y}));assert(!allowedActions(0,pos,example.lander,[]).includes('wait'));assert.equal(allowedActions(0,pos,example.lander,[]).length,6);
for(const c of chapters){
 assert(c.duration>0);assert(Math.abs(c.end-c.start-c.duration)<.002);
 for(const b of c.beats){assert(cue(c.id,b.fragment)>=0);assert(activeBeat(c,cue(c.id,b.fragment)+.01));}
 for(const shot of c.shots||[])assert(cue(c.id,shot.fragment)>=0);
 const shot=storyboard(c.id);
 for(const e of shot.events)assert.equal(e.frame.transfers.length,e.actions.filter(a=>a.startsWith('send:')).length,`${c.id}: illustrated sends must have valid links`);
 for(const [i,e]of shot.events.entries()){assert(e.at>=0&&e.at+e.length<=c.duration,`${c.id}: event within chapter`);if(i)assert(e.at>=shot.events[i-1].at+shot.events[i-1].length-.05,`${c.id}: discrete actions must not overlap`);}
 assert.deepEqual(sampleStory(shot,c.duration).shown,sampleStory(shot,c.duration+20).shown);
 for(const cap of c.captions){assert(cap.start>=0&&cap.end<=c.duration+.01);assert(cap.text.split(/\s+/).length<=21);}
}
const memory=storyboard('private-map').events.at(-1).frame;
const newIncoming=memory.transfers[0].packet.filter(r=>!memory.before.rovers[0].known.has(`${r.x},${r.y}`));
assert(newIncoming.some(r=>memory.after.rovers[0].known.get(`${r.x},${r.y}`)?.self===false),'An incoming packet must supply records R1 has never observed');
for(let i=1;i<pieces.length;i++)assert(Math.abs(pieces[i].start-pieces[i-1].end)<.002,'Contiguous edit timeline');
assert(Math.abs(pieces.at(-1).end-totalDuration)<.002);
for(const p of pieces)assert(!/scrap|bullshit|six cells|up to 16|only wait|cycles involving|made up|20 million|redo that|try that again/i.test(p.text),`${p.id}: superseded claim or outtake`);
for(const p of pieces){assert(Math.abs(p.audioSpans.reduce((n,s)=>n+s.out-s.in,0)+.18-p.duration)<.00001);assert(p.audioSpans.every(s=>s.out>s.in));}
const pdf=fs.readFileSync('public/proposal.pdf');assert(pdf.length>10000);
console.log(`Current-proposal checks passed: ${chapters.length} chapters, ${pieces.length} pieces, ${totalDuration.toFixed(2)}s; rules, relay provenance, reward, source-word cues, and event boundaries.`);
