import { ramp } from './lunar-assets.js';
import { cue } from './timeline.js';
import { focusState } from './focus.js';
import { directions } from './rules.js';

const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));

// Small deterministic pen strokes: the same frame always gives the same marks,
// including after a seek. Text keeps the film's CMU Sans face.
export function sketchAnnotations({world,info,name,time,paused,width,height,stageHeight=height,memoryVisible}){
  if(memoryVisible)return '';
  const ink='#f5e8cf',mint='#b5edda',coral='#ffb49b';
  let marks='',progress=paused?1:ramp(time,1.5,3.5);
  const project=p=>{const q=p.clone().project(world.camera);return {x:(q.x*.5+.5)*width,y:(-q.y*.5+.5)*stageHeight};};
  const line=(d,colour=ink,w=3)=>`<path d="${d}" fill="none" stroke="${colour}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round" pathLength="1" stroke-dasharray="1" stroke-dashoffset="${1-progress}"/>`;
  const circle=(p,r=25,colour=ink)=>line(`M${p.x-r} ${p.y+3}C${p.x-r-4} ${p.y-r},${p.x+r-2} ${p.y-r-5},${p.x+r+2} ${p.y-2}C${p.x+r+5} ${p.y+r},${p.x-r+2} ${p.y+r+4},${p.x-r} ${p.y+3}M${p.x-r+4} ${p.y-7}Q${p.x-2} ${p.y-r-7},${p.x+r-4} ${p.y-7}`,colour,2.8);
  const text=(label,x,y,colour)=>`<text x="${x}" y="${y}" fill="${colour}" opacity="${progress}" text-anchor="middle">${label}</text>`;
  function callout(p,label,dx=-125,dy=-85,colour=ink,r=21){
    if(p.x<10||p.x>width-10||p.y<15||p.y>height*.85)return;
    const x=clamp(p.x+dx,110,width-110),y=clamp(p.y+dy,65,height*.69);
    const end={x:p.x+(x<p.x?-r:r)*.78,y:p.y-r*.75},start={x,y:y+10};
    const ax=end.x-start.x,ay=end.y-start.y,length=Math.hypot(ax,ay),ux=ax/length,uy=ay/length;
    marks+=circle(p,r,colour)+text(label,x,y,colour);
    marks+=line(`M${start.x} ${start.y}Q${start.x+ax*.72+10} ${start.y+ay*.14-10},${end.x} ${end.y}M${end.x-ux*11+uy*5} ${end.y-uy*11-ux*5}L${end.x} ${end.y}L${end.x-ux*11-uy*5} ${end.y-uy*11+ux*5}`,colour);
  }
  const rover=i=>info.positions[i].clone().add({x:0,y:.7,z:0});
  const tile=(cell,y=.25)=>world.coord(...cell,y);

  if(name==='grid'&&time>5){
    const p=project(tile([7.5,7.5]));marks+=text('16 × 16',p.x,p.y-50,ink)+line(`M${p.x-45} ${p.y-37}Q${p.x+5} ${p.y-33},${p.x+46} ${p.y-39}`);
  }else if(name==='hazards')callout(project(tile(info.map.hazards[0],.42)),'Cannot enter',-135,-90,coral,30);
  else if(name==='points'){
    const poi=world.pois[0];if(poi)callout(project(poi.beacon.getWorldPosition(poi.beacon.position.clone())),'Point of interest',-140,-90,ink,24);
  }else if(name==='lander'&&time<11)callout(project(world.lander.position.clone().add({x:0,y:1,z:0})),'Lander',-125,-75,ink,32);
  else if(name==='rovers'){
    const i=focusState(name,time).target;
    if(Number.isInteger(i))callout(project(rover(i)),`R${i+1}`,130,-95,ink,30);
  }else if(name==='occlusion'&&time>=cue(name,'Some now clear')){
    if(info.clearSightEnds?.length)marks+=circle(project(info.clearSightEnds[0]),24,mint);
  }else if(['sight-block','occlusion'].includes(name)&&info.sightStops.length){
    callout(project(info.sightStops[Math.floor(info.sightStops.length/2)]),'View stops here',135,-80,coral,24);
  }else if(name==='radio-block'&&info.radioEnd){
    callout(project(info.radioEnd),info.radioOkay?'Clear radio link':'Radio stops here',130,-85,info.radioOkay?mint:coral,22);
  }else if(name==='boundaries'){
    const watch=cue(name,'Watch this attempt');
    if(time<watch)callout(project(world.lander.position.clone().add({x:0,y:.25,z:0})),'Keep this tile clear',140,-100,coral,34);
    else if(time<cue(name,'Watch this attempt','end')){
      const actor=info.active?.frame.before.rovers[0]||info.shown.rovers[0],direction=directions[actor.heading];
      marks+=circle(project(tile([actor.x+direction[0],actor.y+direction[1]],.08)),34,coral);
    }
  }else if(name==='view'){
    const a=info.shown.rovers[0];callout(project(tile([a.x,a.y],.05)),'Current tile',-130,-35,mint,26);
  }else if(['forward','turns','actions'].includes(name)&&info.active&&info.fraction<1){
    const action=info.active.frame.actions[0];
    const labels={forward:'1 tile',left:'90°',right:'90°'};
    if(labels[action])callout(project(rover(0)),labels[action],-145,-95,ink,29);
  }else if(['question','relay','packet','credit'].includes(name)&&info.active&&info.fraction<1&&world.packet.visible){
    callout(project(world.packet.position),'Tile records',130,-75,mint,20);
  }
  return marks?`<svg viewBox="0 0 ${width} ${height}" aria-hidden="true"><g class="pen-marks">${marks}</g></svg>`:'';
}
