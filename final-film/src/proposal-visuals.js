import {memorySVG} from './overlays.js';
import {optionalCue,ease} from './proposal-timeline.js';

// All tile displays in this module come from the sampled simulator state.
// They illustrate the rules; none of the counts is an experimental result.
const C={ink:'#edf4f2',muted:'#a2b6bc',gold:'#e5c18f',teal:'#87cfc8',purple:'#bdafe4',cell:'#172831'};
const roster=[C.gold,C.teal,C.purple];
const esc=value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const key=r=>`${r.x},${r.y}`;
const tx=(x,y,value,size=27,colour=C.ink,anchor='middle',extra='')=>`<text x="${x}" y="${y}" text-anchor="${anchor}" fill="${colour}" font-size="${size}" ${extra}>${esc(value)}</text>`;
const path=(d,colour=C.teal,width=2,extra='')=>`<path d="${d}" stroke="${colour}" stroke-width="${width}" fill="none" stroke-linecap="round" ${extra}/>`;
const arrow=(x1,y1,x2,y2,colour=C.teal)=>{
 const horizontal=Math.abs(x2-x1)>=Math.abs(y2-y1),sx=Math.sign(x2-x1)||1,sy=Math.sign(y2-y1)||1;
 return path(`M${x1} ${y1}L${x2} ${y2}`,colour,2.5)+path(horizontal?`M${x2-sx*10} ${y2-7}l${sx*10} 7 ${-sx*10} 7`:`M${x2-7} ${y2-sy*10}l7 ${sy*10} 7 ${-sy*10}`,colour,2.5);
};
const inner=svg=>svg.replace(/^<svg[^>]*>|<\/svg>$/g,'');
const rover=(x,y,colour,scale=1)=>`<g transform="translate(${x} ${y}) scale(${scale})" stroke="${colour}" fill="#12232a" stroke-width="3"><rect x="-29" y="-22" width="58" height="44" rx="5"/><path d="M-17-22v44M17-22v44M-29 0h58M0-22v-15m-10 0h20M-38-15v11m0 8v11m76-30v11m0 8v11"/></g>`;
const lander=(x,y,scale=1)=>`<g transform="translate(${x} ${y}) scale(${scale})" fill="#16262a" stroke="${C.gold}" stroke-width="3"><path d="M-22 12l8-39h28l8 39zM-22 12l-17 20m61-20 17 20M0-27v-26m0 1 17-10M-42 32h17m50 0h17"/></g>`;
const svgMap=(map,known,x,y,w,h,colour,active=null,options={})=>`<svg x="${x}" y="${y}" width="${w}" height="${h}" viewBox="0 0 ${map.width*18} ${map.height*18}" preserveAspectRatio="xMidYMid meet">${inner(memorySVG(map,known,colour,active,options))}</svg>`;
const svg=(body,kind,label)=>`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 860" data-compact-visual="${kind}" role="img" aria-label="${esc(label)}" style="font-family:'CMU Sans',sans-serif;font-weight:400">${body}</svg>`;

function relayRecord(info){
 const events=info.story?.events||[];
 const incoming=events.find(e=>e.frame.transfers.some(p=>p.recipient==='0'&&p.sender!==0));
 const outgoing=events.find(e=>e.frame.transfers.some(p=>p.sender===0&&p.recipient==='L'));
 if(!incoming)return {record:null,incoming:null,outgoing};
 const packet=incoming.frame.transfers.find(p=>p.recipient==='0'&&p.sender!==0).packet;
 const sent=outgoing?.frame.transfers.find(p=>p.sender===0&&p.recipient==='L').packet;
 const record=packet.find(r=>!incoming.frame.before.rovers[0].known.has(key(r))&&(!sent||sent.some(s=>key(s)===key(r)))&&(!outgoing||!outgoing.frame.before.lander.has(key(r))))||null;
 return {record,incoming,outgoing};
}

function card(info,owner,{label,width='100%',highlights=[],time=0,arrival=0}={}){
 const isLander=owner==='L',roverState=isLander?null:info.shown.rovers[owner],known=isLander?info.shown.lander:roverState.known,colour=isLander?C.gold:roster[owner];
 return `<div class="proposal-memory-card" data-memory-owner="${owner}" style="width:${width};min-width:0"><div style="display:flex;justify-content:space-between;align-items:baseline;margin:0 0 12px;color:${colour};font-size:27px;line-height:1.1"><span>${esc(label??(isLander?'Lander':`R${owner+1}`))}</span><span style="font-size:20px;color:${C.muted}">${known.size} tiles</span></div>${memorySVG(info.map,known,colour,roverState,{highlights,time,arrival,strength:1}).replace('<svg ','<svg style="display:block;width:100%;max-height:100%;overflow:visible" ')}</div>`;
}

/** Right-side memory readout. R1 is always sampled from R1, never a peer. */
export function memoryPanel(info,chapter,time){
 if(!info?.shown||!chapter?.memoryLayout)return '';
 let body='',title='';
 if(chapter.memoryLayout==='private'){
  const upload=optionalCue(chapter.id,'When it sends a packet to the lander',Infinity),receive=optionalCue(chapter.id,'Later an incoming packet',chapter.duration*.67);
  const event=(info.story?.events||[]).find(e=>e.frame.transfers.some(p=>p.recipient==='0'));
  const transfer=event?.frame.transfers.find(p=>p.recipient==='0'),arrival=event?event.at+event.length:Infinity;
  const fresh=transfer?.packet.filter(r=>!event.frame.before.rovers[0].known.has(key(r)))||[];
  if(time>=upload&&time<receive){
   title='Memory → delivery';
   body=`<div style="width:48%;margin:0 auto 18px">${card(info,0,{time})}</div><div style="width:48%;margin:0 auto">${card(info,'L',{time})}</div>`;
  }else{
   title=time>=arrival?'Incoming records':'R1 remembers';
   body=card(info,0,{time,arrival,highlights:time>=arrival?fresh:[]});
   body+=`<div style="display:flex;justify-content:center;gap:28px;margin-top:23px;color:${C.muted};font-size:20px"><span><i style="display:inline-block;width:13px;height:13px;background:${C.cell};margin-right:9px"></i>Unknown</span><span><i style="display:inline-block;width:13px;height:13px;background:${C.gold};margin-right:9px"></i>Remembered</span></div>`;
  }
 }else if(chapter.memoryLayout==='relay'){
  const lesson=relayRecord(info),highlights=lesson.record?[lesson.record]:[],arrival=lesson.incoming?lesson.incoming.at+lesson.incoming.length:0;
  title='Memory → delivery';
  // The same coordinate is outlined wherever it is actually stored. The
  // lander outline cannot appear before the end-of-step merge updates it.
  body=`<div style="width:66%;margin:0 auto">${card(info,0,{highlights,time,arrival})}</div><div style="display:flex;justify-content:center;align-items:center;gap:14px;margin:17px 0;color:${C.teal};font-size:25px"><span style="font-size:32px;line-height:1">↓</span>${lesson.record?`<span style="font-size:20px">(${lesson.record.x}, ${lesson.record.y})</span>`:''}</div><div style="width:66%;margin:0 auto">${card(info,'L',{highlights,time,arrival:lesson.outgoing?lesson.outgoing.at+lesson.outgoing.length:0})}</div>`;
 }else return '';
 return `<section class="proposal-memory-panel" data-memory-layout="${chapter.memoryLayout}" aria-label="${esc(title)}" style="font-family:'CMU Sans',sans-serif;color:${C.ink};padding:28px 32px 20px;box-sizing:border-box;width:100%;height:100%"><h2 style="font-size:32px;font-weight:400;line-height:1.1;margin:0 0 29px">${title}</h2>${body}</section>`;
}

function knownUnion(shown){const union=new Map();shown.rovers.forEach(r=>r.known.forEach((v,k)=>{if(!union.has(k))union.set(k,v);}));return union;}
function actorDiagram(info,time,chapter){
 const t=optionalCue(chapter.id,'We plan to train',optionalCue(chapter.id,'We train with MAPPO',chapter.duration*.36));
 const baseline=optionalCue(chapter.id,'The baseline',t+5),critic=ease(time,t,t+1)*(1-ease(time,baseline+6,baseline+8));
 const m=info.shown.rovers[0];
 let b=tx(350,65,'Local decisions',34);
 b+=`<g opacity="${ease(time,baseline,baseline+.7)}">${tx(350,102,'Peer sends enabled',22,C.teal)}</g>`;
 b+=svgMap(info.map,m.known,78,110,200,200,C.gold,m)+tx(178,345,'R1 memory',25,C.gold);
 b+=arrow(300,205,398,205,C.gold)+`<rect x="420" y="150" width="174" height="110" rx="18" fill="#14272f" stroke="${C.teal}" stroke-width="2"/>`+tx(507,215,'Actor θ',30,C.teal);
 b+=arrow(507,282,507,367)+rover(507,425,C.gold,1.25)+tx(507,501,'Action',26,C.gold);
 b+=`<g opacity="${critic}"><rect x="90" y="430" width="215" height="105" rx="14" fill="#17272d" stroke="${C.gold}" stroke-opacity=".7"/>${tx(197,472,'Critic',28,C.gold)}${tx(197,510,'Training only',20,C.muted)}${path('M305 475h55V260',C.gold,2,'stroke-dasharray="5 7"')}</g>`;
 b+=path('M147 625H553',C.muted,1,'opacity=".35"')+tx(350,598,'Shared θ',24,C.muted);
 [175,350,525].forEach((x,i)=>{b+=rover(x,710,roster[i],.95)+tx(x,785,`R${i+1}`,25,roster[i]);});
 return b;
}

function contributionDiagram(info,time,chapter){
 const potential=optionalCue(chapter.id,'potential shaping',chapter.duration*.84),early=time>=potential;
 let b=tx(350,65,early?'Earlier feedback':'Useful contributions',34);
 b+=rover(123,205,C.teal,1.15)+rover(350,205,C.gold,1.15)+lander(580,208,1.1)+arrow(178,205,291,205)+arrow(409,205,520,205,C.gold);
 b+=tx(123,290,'Discover',24,C.teal)+tx(350,290,'Relay',24,C.gold)+tx(580,290,'Deliver',24,C.gold);
 const m=info.shown.rovers[0];b+=svgMap(info.map,m.known,199,375,302,302,C.gold,m);
 b+=`<g opacity="${early?.2:.52}">${rover(115,705,C.purple,.7)}${tx(115,763,'Uninvolved',21,C.muted)}</g>`;
 if(early){
  // Highlight only records unique to an actual private map in this frame.
  const unique=[...m.known].filter(([k])=>!info.shown.lander.has(k)&&info.shown.rovers.every((r,i)=>i===0||!r.known.has(k))).map(([,v])=>v);
  b+=svgMap(info.map,m.known,199,375,302,302,C.gold,m,{highlights:unique,time,arrival:potential});
  b+=tx(350,744,'Unique knowledge',26,C.teal)+tx(350,786,'Feedback before delivery',21,C.muted);
 }else b+=tx(395,748,'Credit the route',26,C.teal);
 return b;
}

/** Sparse diagram beside the animated world. No measured results are drawn. */
export function compactVisual(info,chapter,time){
 if(!info?.shown||!chapter?.visualMode)return '';
 const {map,shown}=info,mode=chapter.visualMode;
 if(mode==='learning'){
  const contributions=optionalCue(chapter.id,'Difference rewards',chapter.duration*.77);
  return svg(time<contributions?actorDiagram(info,time,chapter):contributionDiagram(info,time,chapter),'learning','Private R1 memory informs a local action. Shared actor weights do not reveal other rovers’ maps. Contribution and early feedback are rule illustrations.');
 }
 if(mode==='evaluation'){
  const union=knownUnion(shown);
  let b=tx(350,65,'Discover → deliver',34);
  b+=svgMap(map,union,42,135,275,275,C.teal)+svgMap(map,shown.lander,383,135,275,275,C.gold);
  b+=tx(179,460,'Known by rovers',25,C.teal)+tx(521,460,'At lander',25,C.gold)+tx(179,508,`${union.size} tiles`,31,C.teal)+tx(521,508,`${shown.lander.size} tiles`,31,C.gold)+arrow(315,275,383,275);
  b+=tx(350,598,'Rule illustration',20,C.muted);
  const design=optionalCue(chapter.id,'With equal budgets',chapter.duration*.44),a=ease(time,design,design+1);
  b+=`<g opacity="${a}">${path('M100 652H600',C.muted,1,'opacity=".35"')}${tx(350,712,'5+ seeds',31,C.ink)}${tx(350,773,'100 common maps',28,C.muted)}</g>`;
  return svg(b,'evaluation','Actual information known collectively by the rovers compared with information received at the lander in this rule demonstration. The planned study uses at least five seeds and one hundred common unseen maps.');
 }
 if(mode==='conclusion'){
  let b=tx(350,65,'Discover. Share. Deliver.',33);
  [53,268,483].forEach((x,i)=>{
   b+=svgMap(map,shown.rovers[i].known,x,160,164,164,roster[i],shown.rovers[i])+tx(x+82,366,`R${i+1}`,24,roster[i]);
   b+=path(`M${x+82} 395V424L350 478`,roster[i],2,'opacity=".65"');
  });
  b+=lander(350,513,.65)+svgMap(map,shown.lander,215,575,270,230,C.gold)+tx(350,847,'One usable map, sooner.',29,C.gold);
  return svg(b,'conclusion','Three actual private maps connect to the lander map. The goal is to turn separate discoveries into one usable map sooner; this is a scripted rule illustration.');
 }
 return '';
}
