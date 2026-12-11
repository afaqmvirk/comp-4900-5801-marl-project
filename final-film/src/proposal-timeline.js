import {chapters} from './proposal-content.js';
const normal=s=>s.toLowerCase().replace(/[’']/g,'').replace(/[^a-z0-9]+/g,' ').trim();
export const ease=(t,a,b)=>{const p=Math.max(0,Math.min(1,(t-a)/Math.max(.001,b-a)));return p*p*(3-2*p);};
export function cue(id,fragment,edge='start'){
 const c=chapters.find(c=>c.id===id);if(!c)throw Error(`Unknown chapter ${id}`);
 const phrase=normal(fragment).split(' '),tokens=c.words.flatMap(w=>normal(w.word).split(' ').filter(Boolean).map(text=>({text,...w})));
 const start=tokens.findIndex((_,i)=>phrase.every((word,j)=>tokens[i+j]?.text===word));
 if(start<0)throw Error(`Missing recorded cue ${id}: ${fragment}`);
 return edge==='end'?tokens[start+phrase.length-1].end:tokens[start].start;
}
export function optionalCue(id,fragment,fallback){try{return cue(id,fragment);}catch{return fallback;}}
export function visualState(id,t){
 if(id==='view')return {rows:4};
 return {};
}
export function sceneAt(chapter,time){
 let scene=chapter.scene,at=0;
 for(const shot of chapter.shots||[]){const start=cue(chapter.id,shot.fragment);if(time>=start){scene=shot.scene;at=start;}}
 if(chapter.id==='occlusion'&&time<optionalCue(chapter.id,'For each tile',8))scene='view';
 if(chapter.id==='forward'&&time>=optionalCue(chapter.id,'All three rovers',14)){scene='collisions';at=optionalCue(chapter.id,'All three rovers',14);}
 return {scene,at};
}
export function activeBeat(chapter,time){
 const items=chapter.beats.map(b=>({...b,at:cue(chapter.id,b.fragment)}));
 let active=null;for(const item of items)if(time>=item.at)active=item;
 return active?{...active,progress:ease(time,active.at,active.at+1.1)}:null;
}
