import {Simulation,example} from './proposal-simulation.js';
import {optionalCue as q} from './proposal-timeline.js';
import {chapters} from './proposal-content.js';
export const lunarMap={width:16,height:16,lander:[1,1],rovers:[[1,2,0],[2,1,1],[0,1,3]],hazards:[[5,5],[6,5],[5,6],[6,6],[8,7],[8,8],[9,8],[11,3],[12,3],[11,4],[3,10],[3,11],[4,11],[11,11],[12,11],[12,12],[11,12],[9,13],[9,14],[8,14],[13,7],[14,7],[14,8],[2,7],[2,8]],pois:[[4,2],[5,2],[4,3],[10,6],[11,6],[10,7],[6,11],[7,11],[6,12],[13,13],[14,13],[14,14],[3,14]]};
const e=(at,actions,length=2)=>({at,actions,length}),drive=(at,a='forward',b='idle',c='idle',length=2)=>e(at,[a,b,c],length);
export function storyboard(id){
 const c=chapters.find(c=>c.id===id),name=c?.scene||id;let map=structuredClone(lunarMap),events=[],prep=[];
 if(name==='relay'){map=structuredClone(example);if(id==='relay')events=[e(q(id,'On the first step',15),['idle','send:0','idle'],3.8),e(q(id,'On the next step',30),['send:L','forward','idle'],4.2)];}
 if(id==='motivation'){
  // A real sequence of discoveries and handoffs introduces the problem before
  // the rule-by-rule close-ups. Every visible move updates a private map.
  const deliver=q(id,'The mission needs',18.2);
  events=[e(1.2,['forward','forward','right'],1.8),e(4,['forward','forward','forward'],2.2),e(7.4,['forward','forward','forward'],2.2),e(11.8,['right','left','right'],1.5),e(14.6,['forward','forward','forward'],1.4),e(deliver-2,['idle','send:0','idle'],1.8),e(deliver,['send:L','forward','forward'],2.2)];
 }
 if(id==='question')events=[e(q(id,'or should it send',12),['idle','send:0','idle'],3.1),e(q(id,'another might deliver',25),['send:L','idle','idle'],3.2)];
 if(id==='setup'){
  const reveal=q(id,'The different colors',76),learn=q(id,'Beyond that',95);
  events=[e(reveal+1.1,['forward','forward','right'],1.6),e(reveal+3.2,['forward','forward','forward'],1.8),e(reveal+5.6,['right','left','right'],1.3),e(reveal+7.5,['forward','forward','forward'],1.8),e(learn+.6,['forward','forward','forward'],1.8),e(learn+3,['left','right','left'],1.4),e(learn+5,['forward','forward','forward'],1.8)];
 }
 if(name==='forward'){
  map={...map,rovers:[[4,3,0],[6,5,3],[2,5,0]],hazards:[[4,6],[10,10]],pois:[[5,4],[5,5]]};
  const fail=q(id,'A failed move',15),conflict=q(id,'competing destinations',22),swap=Math.max(conflict+2.1,q(id,'Rovers that are swapping',q(id,'Swaps',25))),follow=Math.min((c?.duration||40)-1.1,swap+2.05);
  events=[drive(.4,'forward',undefined,undefined,1.3),drive(2,'forward',undefined,undefined,1.3),drive(q(id,'turning left',7),'left',undefined,undefined,.7),drive(q(id,'Each turn rotates',8.5),'right',undefined,undefined,.7),drive(fail,'forward',undefined,undefined,1),drive(conflict-.9,'right',undefined,undefined,.75),e(conflict,['forward','forward','idle'],.85),drive(conflict+1,'forward',undefined,undefined,.8),e(swap,['forward','forward','idle'],.8),drive(swap+.9,'idle','right','idle',.8),e(follow,['forward','forward','idle'],.9)];
 }
 if(name==='collisions'){map={...map,rovers:[[4,3,1],[6,3,3],[2,7,0]],hazards:[]};const swap=q(id,'They also cant swap',17);events=[e(q(id,'if two rovers',6),['forward','forward','idle'],2),drive(swap-2.3),e(swap,['forward','forward','idle'],2),drive(q(id,'That remains true',28)-2,'idle','right'),drive(q(id,'So this following',33),'forward','forward')];}
 if(name==='view'){map={...map,rovers:[[5,3,0],[8,5,3],[2,5,0]],hazards:[[11,10],[12,10]]};events=[drive(q(id,'If the rover turns',38),'right',undefined,undefined,3)];}
 if(name==='occlusion'){map={...map,rovers:[[5,3,0],[9,7,3],[2,5,0]],hazards:[[4,5],[5,5],[4,6]],pois:[[6,6],[7,6]]};const at=q(id,'watch what happens',23);events=[drive(at,'right',undefined,undefined,2),drive(at+2.1),drive(at+4.2,'left')];}
 if(name==='radio-block'){map={...map,rovers:[[4,4,2],[8,4,3],[2,7,0]],hazards:[[6,4],[6,5]],pois:[]};const at=q(id,'Watch this rover',17);events=[drive(at,'forward',undefined,undefined,2.2),drive(at+2.3,'forward',undefined,undefined,2.2)];}
 if(name==='private-map'){
  map={...map,rovers:[[5,2,0],[8,8,0],[2,5,0]],hazards:[[4,6],[5,6],[10,8],[11,8]],pois:[[5,3],[6,3],[7,3]]};
  const explore=q(id,'as the rover moves',21),upload=q(id,'When it sends a packet to the lander',29),receive=q(id,'Later an incoming packet',38);
  events=[drive(q(id,'When a rover turns away',3),'right'),drive(explore,'forward','forward','forward'),drive(explore+2.4,'forward',undefined,undefined,1.8),drive(upload,'send:L',undefined,undefined,3),e(receive+.3,['forward','send:0','idle'],3.5)];
 }
 if(id==='learning'){
  const hand=q(id,'Difference rewards',35),available=Math.max(5,hand-3);
  events=[e(1,['idle','forward','forward'],1.8),e(available*.25,['idle','right','forward'],1.5),e(available*.5,['idle','forward','right'],1.8),e(available*.75,['idle','idle','forward'],1.6),e(hand,['idle','send:0','idle'],2.4),e(hand+2.6,['send:L','forward','forward'],2.5)];
 }
 if(id==='evaluation'){
  // The opening overlapping packet really adds zero cells: both maps were
  // already delivered in the initial illustrative state. Later exploration
  // makes the subsequent peer handoff and upload useful again.
  map=structuredClone(lunarMap);prep=[['send:L','send:L','idle']];
  const compare=q(id,'With equal budgets',15.2);
  events=[e(q(id,'other rover sends a packet',1.5),['idle','send:L','idle'],3.4),e(compare+.3,['idle','forward','right'],1.8),e(compare+2.4,['forward','left','forward'],1.5),e(compare+4.6,['forward','forward','forward'],1.8),e(compare+7,['idle','send:0','idle'],2.4),e(compare+9.6,['send:L','forward','forward'],2.5)];
 }
 if(id==='conclusion')events=[e(2,['idle','send:0','idle'],3),e(5.3,['send:L','forward','forward'],3),e(10,['idle','right','right'],2),e(14,['idle','forward','forward'],2)];
 if(name==='credit'){map={...map,rovers:[[4,1,0],[2,0,2],[1,2,0]],hazards:[[7,5],[8,5]],pois:[[4,2],[5,2],[4,3]]};prep=[['idle','send:L','idle'],['send:1','idle','idle']];events=[drive(q(id,'as it explores',5)),drive(q(id,'To get credit',19),'send:L',undefined,undefined,3),e(q(id,'If another packet',32),['idle','send:L','idle'],3)];}
 const sim=new Simulation(map);for(const actions of prep)sim.step(actions);
 const initial=sim.snapshot();
 events=events.sort((a,b)=>a.at-b.at);
 events=events.map((event,i)=>({...event,length:Math.min(event.length,events[i+1]?Math.max(.2,events[i+1].at-event.at-.05):event.length),frame:sim.step(event.actions)}));
 return {map,initial,events};
}
export function sampleStory(story,time){let shown=story.initial,active=null,fraction=0,index=-1;story.events.forEach((e,i)=>{if(time>=e.at){index=i;fraction=Math.min(1,(time-e.at)/e.length);active=e;shown=fraction>=1?e.frame.after:e.frame.before;}});return {shown,active,fraction,index};}
