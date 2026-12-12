import {memorySVG} from './overlays.js';
import {ease} from './proposal-timeline.js';
const C={ink:'#edf4f2',muted:'#9eafb8',teal:'#87cfc8',gold:'#e5c18f',purple:'#bdafe4',red:'#dc9b86',cell:'#172831'};
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const text=(x,y,s,size=29,c=C.ink,anchor='middle')=>`<text x="${x}" y="${y}" text-anchor="${anchor}" fill="${c}" font-size="${size}">${esc(s)}</text>`;
const line=(x1,y1,x2,y2,c=C.teal,opacity=1)=>`<path d="M${x1} ${y1}L${x2} ${y2}" stroke="${c}" stroke-width="3" opacity="${opacity}" fill="none" marker-end="url(#p-arrow)"/>`;
const mapIcon=(x,y,size=18,colour=C.teal)=>`<g transform="translate(${x} ${y})">${Array.from({length:36},(_,i)=>`<rect x="${i%6*size}" y="${Math.floor(i/6)*size}" width="${size-2}" height="${size-2}" fill="${(i*7)%17<11?colour:C.cell}" opacity="${i%7===0?.55:1}"/>`).join('')}</g>`;
const rover=(x,y,c=C.teal)=>`<g transform="translate(${x} ${y})" stroke="${c}" fill="#101d24" stroke-width="3"><rect x="-34" y="-25" width="68" height="50" rx="5"/><path d="M-22-25v50M22-25v50M-34 0h68M0-25v-20m-11 0h22M-44-18v12m0 12v12m88-36v12m0 12v12"/></g>`;
const lander=(x,y)=>`<g transform="translate(${x} ${y})" fill="#19252a" stroke="${C.gold}" stroke-width="3"><path d="M-23 10l7-43h32l7 43zM-23 10l-18 22m64-22 18 22M0-33v-24m0 1 20-12M-44 32h18m52 0h18"/></g>`;
const title=s=>text(600,74,s,33);
function wrapped(x,y,s,width=22,size=23,colour=C.ink){let lines=[],line='';for(const word of s.split(' ')){if((line+' '+word).trim().length>width&&line){lines.push(line);line=word;}else line=(line+' '+word).trim();}if(line)lines.push(line);return lines.map((line,i)=>text(x,y+i*(size+9),line,size,colour)).join('');}
const wrap=(body,kind)=>`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 700" data-proposal-diagram="${kind}" role="img"><defs><marker id="p-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L8 4L0 8" fill="context-stroke"/></marker><pattern id="p-grid" width="6.3" height="6.3" patternUnits="userSpaceOnUse"><path d="M6.3 0H0V6.3" stroke="#afc8ca" stroke-opacity=".24" fill="none" stroke-width=".7"/></pattern></defs>${body}</svg>`;
function rows(items,{x=150,y=205,gap=75,size=28,colour=C.teal,progress=1}={}){
 return items.map((s,i)=>`<g opacity="${.35+.65*Math.min(1,progress*2+i*.12)}"><circle cx="${x-30}" cy="${y+i*gap-9}" r="4" fill="${colour}"/>${text(x,y+i*gap,s,size,C.ink,'start')}</g>`).join('');
}
function chain(items,p){
 const n=items.length,gap=1000/n;let b='';
 items.forEach((s,i)=>{const x=100+gap*(i+.5);b+=`<circle cx="${x}" cy="310" r="35" stroke="${C.teal}" stroke-width="2" fill="${C.cell}"/>`+text(x,322,String(i+1),30,C.teal);b+=wrapped(x,412,s,n>3?20:25,23);if(i<n-1){b+=line(x+60,310,x+gap-60,310,C.teal,.24);const f=Math.max(0,Math.min(1,p*n-i));if(f)b+=line(x+60,310,x+60+(gap-120)*f,310);}});
 return b;
}
function actor(){return mapIcon(95,260,21)+mapIcon(290,278,15)+text(159,447,'Local crop',25)+text(335,447,'Coarse private map',23)+line(420,330,510,330)+`<rect x="530" y="256" width="220" height="150" rx="8" fill="none" stroke="${C.teal}" stroke-width="2"/>`+text(640,317,'Shared actor θ',28)+text(640,363,'CNN + ID + links',23,C.muted)+line(770,330,850,330)+rover(930,330)+text(930,440,'Masked action',25)+text(600,550,'Unknown terrain stays unknown to the actor',25,C.muted);}
function critic(execution){if(execution)return [250,600,950].map((x,i)=>mapIcon(x-42,200,14,[C.gold,C.teal,C.purple][i])+line(x,310,x,360)+rover(x,420,[C.gold,C.teal,C.purple][i])+text(x,520,`R${i+1} · local actor`,26)).join('')+text(600,610,'Critic removed · shared actor weights · separate local inputs',24,C.muted);return mapIcon(100,248,23,C.gold)+text(170,455,'True state',26,C.gold)+line(260,325,410,325,C.gold)+`<rect x="435" y="250" width="310" height="160" rx="8" fill="none" stroke="${C.gold}" stroke-width="2"/>`+text(590,316,'Central critic',30,C.gold)+text(590,365,'Agent i’s return',25)+line(768,325,890,325,C.gold)+text(960,337,'Vᵢ(s)',41,C.gold)+text(600,548,'Training only · local actors execute without the critic',25,C.muted);}
function coverage(){return text(1000,147,'Illustration · no measured results',18,C.muted,'end')+`<path d="M180 500V195M180 500H1030" fill="none" stroke="${C.muted}" stroke-width="2"/><path d="M180 500H300V420H440V330H570V250H740V200H1010V500Z" fill="${C.teal}" fill-opacity=".1"/><path d="M180 500H300V420H440V330H570V250H740V200H1010" fill="none" stroke="${C.teal}" stroke-width="4"/><path d="M180 500H440V460H570V380H740V290H900V200H1010" fill="none" stroke="${C.gold}" stroke-width="4" stroke-dasharray="8 8"/>`+text(590,570,'Same final coverage can arrive at different times',26)+text(145,205,'1',20,C.muted)+text(145,505,'0',20,C.muted)+text(1015,535,'Time',22,C.muted);}
function grid(items){let b=`<rect x="95" y="150" width="403.2" height="403.2" fill="#10212a"/><rect x="95" y="150" width="403.2" height="403.2" fill="url(#p-grid)"/>`;
 for(let i=0;i<70;i++){let x=110+((i*83)%370),y=160+((i*47)%370);b+=`<rect x="${x}" y="${y}" width="${i%3?12:25}" height="${i%4?7:19}" fill="${i%5===0?C.gold:'#8f8079'}" opacity=".65"/>`;}
 b+=lander(290,385)+text(297,609,'64 × 64 · schematic layout',23,C.muted);return b+rows(items,{x:580,y:230,gap:87,size:24});}
function compare(items){const colours=[C.gold,C.teal,C.purple];return items.map((s,i)=>{const y=215+i*130;return `<path d="M150 ${y-40}H1050" stroke="${colours[i%3]}" stroke-opacity=".35"/>`+text(160,y+15,String(i+1).padStart(2,'0'),26,colours[i%3])+text(230,y+15,s,24,C.ink,'start');}).join('');}
function factorial(){return text(400,192,'Shaping off',25,C.muted)+text(780,192,'Shaping on',25,C.muted)+text(95,300,'D off',24,C.muted)+text(95,480,'D on',24,C.muted)+[[220,225,'Neither'],[600,225,'Shaping only'],[220,405,'Difference only'],[600,405,'Both']].map(([x,y,s])=>`<rect x="${x}" y="${y}" width="340" height="140" rx="8" fill="${C.cell}" stroke="${C.teal}" stroke-opacity=".5"/>`+text(x+170,y+80,s,27)).join('');}
function schedule(){let b='';const names=['Rules + small-map tests','Environment + renderer','Flat baseline + pilots','Proposed method + main study','Components + analysis','Report + recording'],spans=[[0,0],[0,1],[1,2],[2,3],[3,4],[4,5]];
 for(let w=0;w<6;w++)b+=text(565+w*100,175,`W${w+7}`,23,C.muted);
 names.forEach((s,i)=>{let y=230+i*64;b+=text(80,y+7,s,22,C.ink,'start');for(let w=0;w<6;w++)b+=`<rect x="${526+w*100}" y="${y-19}" width="80" height="33" rx="3" fill="${w>=spans[i][0]&&w<=spans[i][1]?C.teal:C.cell}" opacity="${w>=spans[i][0]&&w<=spans[i][1]?1:.65}"/>`;});return b;}
export function proposalGraphic(beat,time){
 if(!beat)return '';const {kind,rows:items,formula,progress}=beat;let b=title(beat.title);
 if(kind==='grid')b+=grid(items);
 else if(kind==='chain')b+=chain(items,progress);
 else if(kind==='actor')b+=actor();
 else if(kind==='critic')b+=critic(beat.title==='Decentralised execution');
 else if(kind==='coverage')b+=coverage();
 else if(kind==='compare')b+=compare(items);
 else if(kind==='factorial')b+=factorial();
 else if(kind==='schedule')b+=schedule();
 else if(kind==='provenance')b+=rover(220,290,C.teal)+rover(600,290,C.gold)+lander(980,290)+line(290,290,520,290)+line(680,290,910,290)+text(220,390,'R2 observes',27,C.teal)+text(600,390,'R1 relays',27,C.gold)+text(980,390,'Lander receives',27,C.gold)+rover(220,520,C.purple)+text(430,531,'R3 uninvolved · no contribution on this route',24,C.muted,'start')+text(600,625,'Illustrative provenance · no measured result',22,C.muted);
 else if(['reward','difference','shaping'].includes(kind)){
  if(formula)b+=text(600,200,formula,kind==='reward'?28:39,C.gold);
  b+=rows(items,{y:formula?300:205,gap:75,size:27});
 }else if(kind==='diagnostics'){
  b+=mapIcon(180,210,32,C.teal)+mapIcon(790,210,32,C.gold)+line(420,305,730,305)+text(276,470,'Known by rovers',27,C.teal)+text(886,470,'Known at lander',27,C.gold)+text(600,565,items.at(-1),25,C.muted);
 }else b+=rows(items,{y:items.length>4?175:220,gap:items.length>4?76:86,size:items.some(s=>s.length>65)?24:28,progress});
 return wrap(b,kind);
}
export function mapGraphic(info,id,time){
 const {map,shown}=info,events=info.story.events;let body='';
 const owners=id==='private-map'?[0,1,2]:id==='relay'?[0,'L']:['L'];
 const width=owners.length===3?295:owners.length===2?360:420;
 owners.forEach((owner,i)=>{const x=owners.length===1?650:owners.length===2?250+i*530:65+i*400,y=180;
 const known=owner==='L'?shown.lander:shown.rovers[owner].known,c=owner==='L'?C.gold:[C.gold,C.teal,C.purple][owner];
 body+=text(x+width/2,y-25,owner==='L'?'Lander':`R${owner+1}`,27,c);
 body+=`<svg x="${x}" y="${y}" width="${width}" height="340" viewBox="0 0 ${map.width*18} ${map.height*18}">${memorySVG(map,known,c).replace(/^<svg[^>]*>|<\/svg>$/g,'')}</svg>`;
 });
 if(id==='relay'){
  const event=events.find(e=>time>=e.at&&time<e.at+e.length),label=event?event.frame.transfers[0]?.recipient==='L'?'R1 → Lander':'R2 → R1':time<(events[0]?.at??0)?'Two consecutive steps':time<(events[1]?.at??Infinity)?'R1 changes · lander unchanged':'New records reach the lander';
  body+=text(600,606,label,28,C.teal)+text(600,654,'Whole-map sends · end-of-step merge · next-step forwarding',21,C.muted);
 }
 return wrap(body,'actual-map');
}
