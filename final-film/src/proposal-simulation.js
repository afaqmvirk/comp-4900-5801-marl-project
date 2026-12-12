import {canContact,visibleCells,directions,key} from './proposal-rules.js';
export const example={width:12,height:8,lander:[1,1],rovers:[[5,1,3],[9,4,0],[2,5,0]],hazards:[[6,3],[6,4],[7,6],[8,6],[8,5]],pois:[[10,1],[10,2],[11,1]]};
const clone=structuredClone;
// Scripted rule illustrations only. Idle placeholders hold background subjects;
// idle is never exposed as a policy action. There is no trained policy here.
export class Simulation{
 constructor(map){
  this.map=clone(map);this.time=0;this.initial=new Set([key(map.lander),...map.rovers.map(key)]);this.lander=new Map();
  this.rovers=map.rovers.map(([x,y,heading],id)=>({x,y,heading,id,known:new Map(),sent:new Set(),inbox:[],result:''}));
  for(const k of this.initial){const [x,y]=k.split(',').map(Number),r={x,y,label:k===key(map.lander)?'lander':'free',self:false};this.lander.set(k,r);this.rovers.forEach(a=>a.known.set(k,clone(r)));}
  this.observe();
 }
 label(x,y){const k=key([x,y]);return k===key(this.map.lander)?'lander':this.map.hazards.some(p=>key(p)===k)?'hazard':this.map.pois.some(p=>key(p)===k)?'poi':'free';}
 observe(){this.rovers.forEach(r=>{r.visible=visibleCells([r.x,r.y],directions[r.heading],this.map.width,this.map.height,this.map.hazards);for(const [x,y]of r.visible){const k=key([x,y]);if(!r.known.has(k))r.known.set(k,{x,y,label:this.label(x,y),self:true});else r.known.get(k).self=true;}});}
 packet(i){return [...this.rovers[i].known.values()].map(v=>clone(v));}
 snapshot(){return clone({rovers:this.rovers,lander:this.lander,time:this.time,coverage:(this.lander.size-this.initial.size)/(this.map.width*this.map.height-this.initial.size)});}
 step(choices=[]){
  const before=this.snapshot(),actions=this.rovers.map((_,i)=>choices[i]||'idle'),transfers=[],destinations=[];
  // Freeze every outgoing map and link before any moves or incoming merges.
  this.rovers.forEach((r,i)=>{r.inbox=[];r.result='';const a=actions[i];if(a.startsWith('send:')){const recipient=a.slice(5),other=recipient==='L'?this.map.lander:this.rovers[+recipient];const pos=Array.isArray(other)?other:other&&[other.x,other.y];if(pos&&recipient!==String(i)&&canContact([r.x,r.y],pos,this.map.hazards))transfers.push({sender:i,recipient,packet:this.packet(i),remaining:1,total:1,delivered:true});else r.result='send unavailable';}});
  this.rovers.forEach((r,i)=>{const a=actions[i];if(a==='left')r.heading=(r.heading+3)%4;if(a==='right')r.heading=(r.heading+1)%4;if(a==='forward'){const d=directions[r.heading],p=[r.x+d[0],r.y+d[1]];destinations.push({i,p});}});
  for(const {i,p}of destinations){const r=this.rovers[i];if(p[0]<0||p[1]<0||p[0]>=this.map.width||p[1]>=this.map.height||['lander','hazard'].includes(this.label(...p)))r.result='blocked';else if(destinations.some(d=>d.i!==i&&key(d.p)===key(p)))r.result='same destination';else if(before.rovers.some(q=>q.x===p[0]&&q.y===p[1]))r.result='occupied at start';else{r.x=p[0];r.y=p[1];r.result='moved';}}
  const oldLander=new Set(this.lander.keys());
  for(const transfer of transfers){const target=transfer.recipient==='L'?this.lander:this.rovers[+transfer.recipient].known;let fresh=0;for(const v of transfer.packet){const k=key([v.x,v.y]);if(!target.has(k)){target.set(k,{...v,self:false});fresh++;}if(transfer.recipient==='L')this.rovers[transfer.sender].sent.add(k);}transfer.fresh=fresh;if(transfer.recipient!=='L')this.rovers[+transfer.recipient].inbox.push({sender:transfer.sender,records:transfer.packet,fresh});}
  this.time++;this.observe();
  const added=[...this.lander].filter(([k])=>!oldLander.has(k)&&!this.initial.has(k)).map(([,v])=>v),deltaL=added.length,deltaP=added.filter(v=>v.label==='poi').length,complete=this.lander.size===this.map.width*this.map.height;
  return {before,after:this.snapshot(),actions,transfers,reward:deltaL*(1+.05*(1-this.time/512))+5*deltaP+(complete?500:0),deltaL,deltaP};
 }
}
