import { cue, ease } from './timeline.js';

// One selected subject per narrated thought. IDs remain supplementary; the
// coloured ground halo and lighting carry the reference before it is spoken.
export function focusState(id, time) {
  let target = null, secondary = null;
  const before = fragment => time < cue(id, fragment);
  if (id === 'question') {
    target=before('That teammate')?1:before('The relay saves')?0:null;
    if(time>=cue(id,'Or it could send')&&before('That teammate'))secondary=0;
    if(!before('The relay saves')&&before('The question is')){target=1;secondary=0;}
  } else if (id === 'relay') {
    target=before("The teammate's map changes")?1:before("Now the lander's map changes")?0:before('These are two separate')?'L':null;
    if(before("The teammate's map changes"))secondary=0;
    if(!before('The explorer can move')&&before('This delay matters')){target=1;secondary=0;}
    if(!before('This delay matters'))target='L';
  } else if(id==='world'){
    if(!before('The lander stores')&&before('Three identical'))target='L';
    if(!before('Each step')&&before('Moves resolve'))target=0;
  } else if (id === 'credit') {
    target = before('The lander still') ? 0 : before('Now the rover sends') ? 'L' : before('When the packet arrives') ? 0 : before('Watch what happens') ? 'L' : before('We count each tile') ? 1 : 'L';
  } else if (id === 'packet') {
    target=before('A duplicate')?1:before('Copies remain')?0:1;
  } else if (id === 'boundaries') {
    target = before('Watch this attempt') ? 'L' : 0;
  } else if (id === 'rovers') {
    const start=cue(id,'The colour bands'),end=cue(id,'All three');
    if(time>=start&&time<end)target=Math.min(2,Math.floor((time-start)/(end-start)*3));
  } else if (['forward','turns','view','sight-block','occlusion','private-map','perspective','actions','peers','radio-block'].includes(id)) {
    target = 0;
    if(id==='radio-block'||id==='peers')secondary=1;
    if(id==='private-map'&&!before("Now let's compare")&&before('To learn what a teammate'))target=null;
  }
  return { target, secondary, strength: target===null?0:1 };
}

export function attentionLevels(focus) {
  return Array.from({length:3},(_,i)=>!focus.strength?1:i===focus.target?1:i===focus.secondary?.76:.3);
}

// The incoming-record lesson needs room for the part of the private map that
// lies beyond the current camera footprint, including cells never seen locally.
export function receivedRecords(story, receiver = 0) {
  const event=story.events.find(e=>e.frame.transfers.some(p=>p.recipient===String(receiver)));
  if(!event)return null;
  const transfer=event.frame.transfers.find(p=>p.recipient===String(receiver));
  return {event,records:transfer.packet.filter(r=>{
    const key=`${r.x},${r.y}`;
    return !event.frame.before.rovers[receiver].known.has(key)&&event.frame.after.rovers[receiver].known.get(key)?.self===false;
  })};
}

export function receptionEmphasis(id,time,story) {
  if(!['perspective','private-map'].includes(id))return {records:[],strength:0};
  const incoming=receivedRecords(story);
  if(!incoming)return {records:[],strength:0};
  const arrival=incoming.event.at+incoming.event.length;
  return {records:incoming.records,strength:time>=arrival?1-ease(time,arrival+2,arrival+5):0,arrival};
}
