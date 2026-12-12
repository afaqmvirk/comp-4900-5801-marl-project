import {optionalCue as cue} from './proposal-timeline.js';
export function focusState(id,t){let target=null,secondary=null;
 if(['forward','view','occlusion','private-map','radio-block','credit'].includes(id))target=0;
 if(id==='motivation'&&t>=cue(id,'The mission needs',20)){target='L';secondary=0;}
 if(id==='setup'&&t>=cue(id,'Each rover knows its exact position',103)){target=0;}
 if(id==='radio-block')secondary=1;
 if(id==='question'){
  const handoff=cue(id,'or should it send',10),deliver=cue(id,'another might deliver',25);
  target=t<handoff+3.1?1:t<deliver+3.2?0:'L';
  secondary=t<handoff?'L':t<handoff+3.1?0:t<deliver+3.2?'L':0;
 }
 if(id==='relay'){const first=cue(id,'On the first step',10),next=cue(id,'On the next step',20);target=t<first+3.8?1:t<next+4?0:'L';secondary=t<first+3.8?0:t<next+4?'L':null;}
 return {target,secondary,strength:target===null?0:1};
}
export const attentionLevels=focus=>Array.from({length:3},(_,i)=>!focus.strength?1:i===focus.target?1:i===focus.secondary?.76:.45);
export function receptionEmphasis(id,time,story){
 if(id!=='private-map')return {records:[],strength:0};
 const event=story.events.find(e=>e.frame.transfers.some(p=>p.recipient==='0'));if(!event)return {records:[],strength:0};
 const transfer=event.frame.transfers.find(p=>p.recipient==='0'),arrival=event.at+event.length;
 const records=transfer.packet.filter(r=>!event.frame.before.rovers[0].known.has(`${r.x},${r.y}`));
 return {records:records.slice(0,64),arrival,strength:time>=arrival?Math.max(0,1-(time-arrival)/6):0};
}
