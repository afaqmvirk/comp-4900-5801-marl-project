// Research explanations use schematic examples, never fabricated measurements.
// The film supplies caption-aligned stages; the lunar world remains behind SVG.
const C={gold:'#edbb87',teal:'#8bd8c6',purple:'#bdafe4',ink:'#dce9df',muted:'#9db7b0',coral:'#edaa91',panel:'#08161d',cell:'#20373b'};
const colours=[C.gold,C.teal,C.purple];
const clamp=(value,min=0,max=1)=>Math.max(min,Math.min(max,value));
const esc=value=>String(value).replace(/[&<>"']/g,char=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const text=(x,y,value,colour=C.ink,size=25,extra='')=>`<text x="${x}" y="${y}" fill="${colour}" text-anchor="middle" font-size="${size}" ${extra}>${esc(value)}</text>`;
const formula=(x,y,markup,colour=C.ink,size=30)=>`<text x="${x}" y="${y}" fill="${colour}" text-anchor="middle" font-size="${size}">${markup}</text>`;
const sub=(letter,index)=>`${letter}<tspan baseline-shift="sub" font-size=".65em">${index}</tspan>`;
const path=(d,colour=C.muted,width=2,extra='')=>`<path d="${d}" fill="none" stroke="${colour}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round" ${extra}/>`;
const arrow=(d,colour=C.muted,width=2,extra='')=>path(d,colour,width,`marker-end="url(#research-arrow)" ${extra}`);
const panel=(x,y,w,h,colour=C.muted)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="13" fill="${C.panel}" fill-opacity=".91" stroke="${colour}" stroke-opacity=".26"/>`;
const cross=(x,y,size=16)=>path(`M${x-size} ${y-size}l${size*2} ${size*2}m0-${size*2}-${size*2} ${size*2}`,C.coral,3);
const tick=(x,y,c=C.teal)=>path(`M${x-13} ${y}l9 10 20-24`,c,3);
const badge=(x,y,label,colour=C.muted,width=150)=>`<rect x="${x-width/2}" y="${y-25}" width="${width}" height="42" rx="7" fill="${C.panel}" stroke="${colour}" stroke-opacity=".4"/>${text(x,y+3,label,colour,21)}`;
const rover=(x,y,c=C.gold,scale=1,heading=0)=>`<g transform="translate(${x} ${y}) rotate(${heading}) scale(${scale})" fill="#12232b" stroke="${c}" stroke-width="2.3"><rect x="-25" y="-22" width="50" height="44" rx="4"/><path d="M-14-22v44m28-44v44M0-22v-12m-7 0h14"/><path d="M-32-15v12m0 6v12m64-30v12m0 6v12" stroke-width="7"/></g>`;
const lander=(x,y,c=C.gold,scale=1)=>`<g transform="translate(${x} ${y}) scale(${scale})" fill="#18282b" stroke="${c}" stroke-width="2.5"><path d="M-18 12l4-29h28l4 29zM-18 12l-13 16m49-16 13 16M0-17v-21m0 3 15-9M-31 28h15m32 0h15"/></g>`;
const packet=(x,y,c=C.teal,scale=1)=>`<g transform="translate(${x} ${y}) scale(${scale})">${[0,1,2,3].map(i=>`<rect x="${i%2*11-10}" y="${Math.floor(i/2)*11-10}" width="9" height="9" rx="1" fill="${c}"/>`).join('')}</g>`;
const network=(x,y,c=C.teal)=>`<g fill="${c}">${[-18,0,18].map(dy=>`<circle cx="${x-17}" cy="${y+dy}" r="3"/><circle cx="${x+17}" cy="${y+dy}" r="3"/>${path(`M${x-17} ${y+dy}L${x+17} ${y-dy}M${x-17} ${y+dy}H${x+17}`,c,1.3)}`).join('')}</g>`;
function memory(x,y,c=C.teal,index=1,loop=true){
  return `<rect x="${x-34}" y="${y-27}" width="68" height="54" rx="8" fill="${c}" fill-opacity=".12" stroke="${c}" stroke-width="2"/>${text(x,y+9,index===null?'h':`h${index}`,c,28)}${loop?arrow(`M${x+25} ${y-22}q35-36-25-36q-54 0-26 34`,c,1.7):''}`;
}
function map(x,y,size=20,c=C.teal,known=18,extra=''){
  return `<g transform="translate(${x} ${y})" ${extra}>${Array.from({length:25},(_,i)=>`<rect x="${i%5*size+1}" y="${Math.floor(i/5)*size+1}" width="${size-2}" height="${size-2}" rx="1.5" fill="${i<known?c:C.cell}" fill-opacity="${i<known?.75:.8}" stroke="#8eaaa0" stroke-opacity=".13"/>`).join('')}</g>`;
}
function world(x,y,size=32){
  const rocks=new Set([10,11,18,24]);
  return `<g transform="translate(${x} ${y})">${Array.from({length:35},(_,i)=>`<rect x="${i%7*size+1}" y="${Math.floor(i/7)*size+1}" width="${size-2}" height="${size-2}" fill="${rocks.has(i)?'#75675c':C.cell}" fill-opacity=".8" stroke="#a4bbb0" stroke-opacity=".17"/>${rocks.has(i)?path(`M${i%7*size+6} ${Math.floor(i/7)*size+size-7}l8-${size-13} 11 3 8 ${size-16}z`,'#ac9b85',2):''}`).join('')}${lander(size*1.5,size*3.5,C.gold,.52)}${rover(size*2.5,size*2.5,C.gold,.36)}${rover(size*5.5,size*1.5,C.teal,.36)}${rover(size*1.5,size*.5,C.purple,.36)}</g>`;
}
const route=(points,c=C.teal)=>path(`M${points.map(point=>point.join(' ')).join('L')}`,c,3,'stroke-dasharray="6 8"');
const step=(stage,current,contents)=>`<g data-beat="${stage}" opacity="${current>=stage?1:.16}">${contents}</g>`;
function wrap(name,stage,body,label){
  return `<svg viewBox="0 0 1200 720" class="research-diagram" data-research="${name}" data-stage="${stage}" role="img" aria-label="${esc(label)}" style="font-family:CMU Sans,sans-serif"><defs><marker id="research-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L8 4L0 8" fill="context-stroke"/></marker></defs>${body}</svg>`;
}

function baseline(stage){
  if(stage>=4){
    let body=text(600,75,'Change peer-send permission',C.ink,31)+panel(65,130,1070,465);
    body+=text(315,193,'Direct-only',C.gold,28)+text(885,193,'Peer-enabled',C.teal,28)+world(190,238,35)+world(760,238,35)+path('M600 215V503',C.muted,1,'opacity=".35"');
    // The same gold-to-purple corridor is unobstructed in both conditions.
    body+=arrow('M272 312L250 271',C.coral,2,'stroke-dasharray="5 8"')+cross(261,291,13)+arrow('M842 312L820 271',C.teal,3);
    if(stage===4)body+=badge(600,550,'Train separately',C.muted,260);
    if(stage===5){
      [315,885].forEach((x,j)=>{body+=Array.from({length:7},(_,i)=>`<rect x="${x-128+i*38}" y="450" width="28" height="42" rx="3" fill="${j?C.teal:C.gold}" fill-opacity="${!j&&i>4?.08:.4}" stroke="${j?C.teal:C.gold}" stroke-opacity=".6"/>${!j&&i>4?cross(x-114+i*38,471,11):''}`).join('');});
      body+=text(600,550,'Same inputs · 7 outputs · reward · budget',C.muted,23);
    }
    if(stage===6)body+=route([[383,291],[383,396],[278,396],[278,361]],C.gold)+arrow('M277 361H258',C.gold)+tick(279,420,C.gold)+text(600,550,'A feasible direct return',C.gold,26);
    return body;
  }
  let body=panel(65,130,1070,465)+text(600,75,'The baseline',C.ink,31);
  body+=step(0,stage,text(245,194,'Same world')+world(120,235,35)+badge(245,480,'Two map families',C.muted,230));
  body+=step(1,stage,arrow('M390 335H447',C.gold)+text(600,194,'Same goal')+lander(520,310,C.gold,.9)+map(565,242,24,C.gold,18)+text(600,422,'Lander coverage',C.gold,24)+formula(600,477,sub('C','T'),C.gold,36));
  body+=step(2,stage,arrow('M755 335H807',C.teal)+text(955,194,'Same learner')+network(871,310)+arrow('M900 310H935',C.teal)+memory(978,310,C.teal,null)+arrow('M1015 310H1060',C.teal)+packet(1080,310,C.teal)+text(955,422,'Recurrent MAPPO',C.teal,24)+text(955,477,'Shared θ',C.muted,23));
  if(stage>=3)body+=badge(600,550,'Peer sends disabled',C.coral,260)+rover(440,548,C.gold,.39)+arrow('M465 548H505',C.coral)+cross(485,548,12)+rover(765,548,C.teal,.39);
  return body;
}

function related(stage){
  const titles=['VMAS navigation','ForMIC','IR²','This experiment'],subtitles=['Reach goals','Forage + communicate','Explore + rendezvous','Deliver to a lander'];
  let body=text(600,75,'Related work',C.ink,31);
  titles.forEach((title,i)=>{
    const x=82+i*282,active=i===clamp(stage,0,3),c=active?C.teal:C.muted;
    let drawing=world(x+20,250,30);
    if(i===0)drawing+=route([[x+75,355],[x+75,293],[x+165,293]],c)+`<circle cx="${x+165}" cy="293" r="10" fill="${C.gold}"/>`;
    if(i===1)drawing+=Array.from({length:7},(_,k)=>`<circle cx="${x+65+k*18}" cy="${425-Math.sin(k*.55)*28}" r="3" fill="${c}" opacity=".75"/>`).join('');
    if(i===2)drawing=map(x+24,263,17,C.gold,16)+map(x+146,263,17,C.teal,19)+rover(x+68,405,C.gold,.48)+rover(x+189,405,C.teal,.48)+arrow(`M${x+95} 405H${x+163}`,c,2)+packet(x+129,405,c,.8);
    if(i===3)drawing=rover(x+48,320,C.gold,.6)+rover(x+140,320,C.teal,.6)+lander(x+220,320,C.purple,.6)+arrow(`M${x+74} 320H${x+110}`,c)+arrow(`M${x+168} 320H${x+195}`,c);
    body+=`<g opacity="${active?1:.34}">${panel(x,158,254,370,c)}${text(x+127,213,title,c,27)}${drawing}${text(x+127,487,subtitles[i],c,20)}</g>`;
  });
  return body+badge(600,607,stage===2?'Candidate adaptation; interfaces must match':'Controlled task · no performance ranking',C.gold,550);
}

function baselineExternal(){
  let body=text(600,75,'An external candidate',C.ink,31)+panel(90,130,1020,465);
  body+=text(305,204,'IR² rendezvous',C.purple,28)+map(170,258,20,C.gold,16)+map(340,258,20,C.teal,19)+rover(220,414,C.gold,.55)+rover(390,414,C.teal,.55)+arrow('M252 414H357',C.purple,2)+arrow('M357 434H252',C.purple,2)+badge(305,529,'Candidate',C.purple,190);
  body+=arrow('M463 350H521',C.muted,2)+panel(540,292,140,116,C.muted)+text(610,360,'Adapt',C.ink,26)+arrow('M699 350H750',C.teal,2);
  body+=text(905,204,'Our task',C.teal,28)+packet(799,350,C.teal,1.5)+arrow('M832 350H883',C.teal)+lander(927,350,C.gold,1.1)+map(975,303,15,C.gold,18)+text(907,456,'Packets · costs · lander goal',C.muted,21)+badge(867,529,'Match interfaces',C.teal,275);
  return body;
}

function optimisation(stage,t,progress){
  let body=text(600,70,'Learning from missions',C.ink,31)+panel(90,125,1020,480);
  if(stage===0){
    body+=text(600,182,'Collect rollouts',C.teal,27);
    colours.forEach((c,i)=>{const y=270+i*100;body+=rover(180,y,c,.6)+arrow(`M220 ${y}H990`,c,2)+[0,1,2,3,4].map(k=>`<circle cx="${300+k*140}" cy="${y}" r="${k===4?10:7}" fill="${c}" fill-opacity="${.4+k*.12}"/>`).join('');});
    body+=text(300,555,'t',C.muted,22)+text(860,555,'T',C.muted,22);
  }else if(stage===1){
    body+=text(600,181,'Delayed credit',C.teal,27)+arrow('M230 330H970',C.muted);
    body+=map(200,252,14,C.gold,12)+packet(540,315,C.teal,1.5)+lander(880,312,C.gold,1.2);
    body+=text(240,420,'Explore',C.gold)+text(540,420,'Send',C.teal)+text(880,420,'Deliver',C.gold);
    body+=path('M880 345v55',C.gold,4)+text(950,363,'+r',C.gold,31);
    body+=arrow('M875 460Q600 610 245 463',C.teal,2,'stroke-dasharray="5 7"')+text(600,548,'Earlier decisions',C.muted,23);
  }else if(stage===2){
    body+=text(600,181,'Estimate advantages',C.teal,27)+badge(250,302,'Rewards',C.gold,185)+badge(250,425,'Values V(s)',C.purple,185);
    body+=arrow('M350 300H455V349H492',C.gold)+arrow('M350 425H455V371H492',C.purple)+panel(510,293,180,130,C.teal)+text(600,366,'GAE',C.teal,34)+arrow('M707 358H785',C.teal);
    body+=[1,-.6,.75,-.8,1.1].map((a,i)=>`<rect x="${820+i*40}" y="${a>0?355-a*76:355}" width="24" height="${Math.abs(a)*76}" rx="2" fill="${a>0?C.teal:C.coral}"/>`).join('')+path('M806 355H1035',C.muted,1.2)+text(922,484,'Better / worse than expected',C.muted,21);
  }else if(stage===3){
    body+=text(600,181,'PPO: clipped objective',C.teal,27)+text(318,229,'A > 0',C.gold,23);
    body+=path('M250 520V250M250 520H1005',C.muted)+text(630,574,'Probability ratio  πnew / πold',C.muted,24)+text(173,375,'Objective',C.muted,21,'transform="rotate(-90 173 375)"');
    body+=`<rect x="475" y="253" width="300" height="266" fill="${C.teal}" fill-opacity=".055"/>`+path('M475 253V520M775 253V520',C.muted,1.3,'stroke-dasharray="4 7"');
    body+=path('M250 486L1000 263',C.muted,2,'stroke-dasharray="6 8" opacity=".5"')+path('M250 486L775 330H1000',C.teal,4);
    body+=text(475,548,'1 − ε',C.muted,22)+text(625,548,'1',C.muted,22)+text(775,548,'1 + ε',C.muted,22);
    const x=625+330*progress,y=x<=775?486-(x-250)*156/525:330;
    body+=`<circle cx="${x}" cy="${y}" r="8" fill="${C.gold}"/>`+text(912,300,'No added incentive',C.teal,21);
  }else if(stage===4){
    body+=text(600,181,'Preserve the sequence',C.teal,27);
    [0,1,2,3].forEach(i=>{const x=245+i*235;body+=map(x-35,247,14,colours[i%3],12+i*2)+arrow(`M${x} 327V363`,C.teal)+memory(x,410,C.teal,i,false)+text(x,495,i===0?'t − 1':i===1?'t':i===2?'t + 1':'t + 2',C.muted,22);if(i<3)body+=arrow(`M${x+45} 410H${x+185}`,C.teal);});
    body+=path('M600 218V535',C.muted,1.5,'stroke-dasharray="5 8"')+text(600,565,'Chunk boundary',C.muted,22);
  }else{
    body+=text(600,181,'Bootstrap unfinished chunks',C.teal,27);
    body+=panel(147,238,420,288)+panel(635,238,420,288);
    body+=text(357,288,'Unfinished',C.teal,27)+arrow('M195 363H470',C.teal)+path('M480 333v60',C.muted,2,'stroke-dasharray="4 7"')+text(357,463,'+ V(next state)',C.teal,29);
    body+=text(845,288,'Mission ended',C.gold,27)+arrow('M685 363H960',C.gold)+path('M970 335v56',C.gold,4)+text(845,463,'0 future return',C.gold,29)+text(845,500,'Completion / deadline',C.muted,19);
  }
  return body;
}

function scripts(stage,progress){
  let body=text(600,74,'Scripted reference policies',C.ink,31)+panel(90,128,1020,477);
  if(stage===0){
    const frontier=`<g transform="translate(205 240)">${Array.from({length:25},(_,i)=>`<rect x="${i%5*50+1}" y="${Math.floor(i/5)*50+1}" width="48" height="48" fill="${i%5<3?C.teal:C.cell}" fill-opacity=".75" stroke="#8eaaa0" stroke-opacity=".15"/>`).join('')}</g>`;
    body+=text(600,187,'Explore a frontier',C.teal,27)+frontier+rover(330,415,C.gold,.65)+route([[330,415],[330,365]],C.gold)+`<rect x="306" y="341" width="48" height="48" fill="none" stroke="${C.gold}" stroke-width="3"/>`+arrow('M485 365H692',C.teal)+text(840,352,'Known → unknown',C.teal,29)+text(840,405,'Replan if blocked',C.muted,23);
  }else if(stage===1){
    body+=text(600,187,'When to report',C.teal,27)+rover(250,335,C.gold,.8);
    body+=Array.from({length:16},(_,i)=>`<rect x="${390+i%8*39}" y="${280+Math.floor(i/8)*39}" width="31" height="31" rx="2" fill="${C.gold}" fill-opacity=".85"/>`).join('');
    body+=arrow('M740 320H865',C.gold)+lander(946,320,C.gold,1.15)+text(550,415,'Q ∈ {B, 2B, 4B}',C.gold,30)+text(600,515,'Backlog · no frontier · time to return',C.muted,23);
  }else if(stage===2){
    body+=text(600,187,'Direct reporting',C.gold,27)+lander(250,340,C.gold,1.2)+`<rect x="153" y="238" width="370" height="233" rx="6" fill="none" stroke="${C.teal}" stroke-opacity=".5" stroke-dasharray="6 9"/>`+text(338,512,'Contact',C.teal,23);
    const x=880-360*progress;body+=rover(x,340,C.gold,.75,270)+route([[880,340],[522,340]],C.gold)+arrow('M505 340H292',C.teal)+packet(413,340,C.gold,1.3)+text(830,505,'Return, then upload',C.gold,25);
  }else{
    body+=text(600,187,'Choose a closer peer',C.teal,27)+lander(250,425,C.gold,1.15)+rover(600,370,C.teal,.75)+rover(910,280,C.gold,.75)+rover(990,500,C.purple,.6);
    body+=arrow('M875 290L645 358',C.teal,3)+arrow('M558 381L295 420',C.teal,3)+packet(760,323,C.teal,1.15)+cross(940,500,14);
    body+=text(600,447,'Visible + reachable',C.teal,23)+text(815,535,'d = |Δx| + |Δy|',C.muted,25)+text(410,535,'Strictly closer',C.teal,25);
  }
  return body;
}

function experiment(stage){
  if(stage===3)return text(600,74,'Separate the map seeds',C.ink,31)+panel(80,125,1040,480)+[
    [260,'Training','Learn weights',C.gold],[600,'Validation','50 maps',C.teal],[940,'Held-out test','100 maps',C.purple],
  ].map(([x,title,description,c])=>panel(x-130,220,260,300,c)+text(x,271,title,c,28)+map(x-58,305,23,c,18)+text(x,475,description,c,25)).join('')+arrow('M399 372H454',C.muted)+arrow('M740 372H793',C.muted)+path('M925 194v-15q0-22 16-22q16 0 16 22v15m-37 0h42v28h-42z',C.purple,2.5)+text(600,558,'Choose settings before opening test results',C.muted,23)+text(600,649,'Test: highest-probability permitted action',C.muted,23);
  let body=text(600,74,'A matched comparison',C.ink,31)+panel(80,125,1040,480);
  body+=text(330,193,'Direct-only',C.gold,28)+text(870,193,'Peer-enabled',C.teal,28)+world(210,235,35)+world(750,235,35)+path('M600 205V455',C.muted,1,'opacity=".3"')+text(600,477,'Same map seeds · goal · architecture',C.muted,23);
  if(stage===1)body+=badge(600,548,'2M steps per run',C.teal,280);
  if(stage>=2){
    body+=[0,1,2,3,4].map(i=>`<g>${[330,870].map((x,j)=>`<circle cx="${x-96+i*48}" cy="${535}" r="14" fill="${j?C.teal:C.gold}" fill-opacity=".3" stroke="${j?C.teal:C.gold}" stroke-width="2"/>`).join('')}</g>`).join('')+text(600,543,'5 runs each',C.ink,23);
  }
  if(stage>=2)body+=badge(600,646,'2 × 5 × 2M = 20M steps',C.teal,440);
  return body;
}

function localCritics(y=335){
  return colours.map((c,i)=>{const x=275+i*325;return map(x-40,y-115,16,c,15)+arrow(`M${x} ${y-22}V${y+9}`,c)+panel(x-73,y+25,146,100,c)+network(x-24,y+75,c)+text(x+39,y+83,`V${i+1}`,c,24)+arrow(`M${x+39} ${y+49}q0-47-63-47v35`,c,1.4,'stroke-dasharray="4 7"');}).join('');
}
function fallback(stage){
  let body=text(600,74,'If learning stalls',C.ink,31)+panel(90,125,1020,480);
  if(stage===0){
    body+=text(600,187,'Separate the causes',C.teal,27);
    [270,600,930].forEach(x=>{body+=panel(x-145,236,290,285);});
    body+=world(168,283,29)+rover(600,345,C.teal,.75)+route([[540,420],[660,420],[660,311]],C.teal)+rover(860,340,C.gold,.5)+arrow('M885 340H925',C.teal)+packet(946,340,C.teal)+arrow('M965 340H1000',C.teal)+lander(1020,340,C.gold,.6);
    body+=text(270,484,'Environment',C.gold,25)+text(600,484,'Navigation',C.teal,25)+text(930,484,'Reporting',C.purple,25);
  }else if(stage===1){
    body+=text(600,187,'Check rules and information',C.teal,27)+world(169,245,27)+tick(355,345)+map(535,250,26,C.teal,16)+tick(690,345)+lander(930,307,C.gold,1.1)+tick(1000,345);
    body+=text(270,422,'Rules',C.gold,25)+text(600,422,'Local inputs',C.teal,25)+text(930,422,'Reward at lander',C.gold,25);
    body+=badge(400,524,'True map / global score',C.coral,310)+arrow('M570 521H825',C.coral,2,'stroke-dasharray="5 8"')+cross(700,521,19)+network(880,521,C.teal)+text(973,530,'Actor',C.teal,23);
  }else if(stage===2){
    body+=text(600,187,'Trace a record',C.teal,27)+map(180,276,26,C.gold,16)+packet(372,340,C.gold,1.4)+arrow('M334 340H420',C.gold)+rover(480,340,C.teal,.75)+map(553,298,16,C.teal,12)+arrow('M650 340H760',C.teal)+packet(706,340,C.gold,1.4)+lander(860,340,C.gold,1.15)+map(927,298,16,C.gold,12);
    body+=text(245,457,'Observe',C.gold,25)+text(480,457,'Receive',C.teal,25)+text(860,457,'Deliver',C.gold,25)+text(1005,390,'+r',C.gold,29)+text(600,547,'Small missions · packet traces',C.muted,24);
  }else if(stage===3){
    body+=text(600,187,'Match the curriculum',C.teal,27);
    [300,900].forEach((x,i)=>{const c=colours[i];body+=text(x,253,i?'Peer-enabled':'Direct-only',c,25)+world(x-105,280,30)+arrow(`M${x-95} 470H${x+95}`,c)+text(x,512,'Easy → hard',c,24);});
    body+=badge(600,552,'Discovery bonus → 0 before final training',C.muted,570);
  }else if(stage===4){
    body+=text(600,187,'IPPO: local critics',C.teal,29)+localCritics()+text(600,548,'Shared actors θ · separate local values',C.muted,23);
  }else{
    body+=text(600,187,'Script movement, learn sending',C.teal,28)+world(175,249,42)+route([[280,438],[405,438],[405,312]],C.gold)+arrow('M515 360H656',C.teal)+panel(690,274,295,170,C.teal)+network(765,357,C.teal)+arrow('M804 357H873',C.teal)+packet(917,357,C.teal,1.5)+text(325,528,'Fixed navigation',C.gold,25)+text(840,528,'Send / wait / recipient',C.teal,23);
  }
  return body;
}

function ablations(stage){
  const titles=['Fix recipient choice','Restrict forwarding','Remove timing bonus','Use local critics','Remove recurrence','Report null effects','Interactions remain open','Count the extra compute','Compare every added component'];
  let body=text(600,74,'One component at a time',C.ink,31)+panel(90,125,1020,480)+text(600,188,titles[stage],C.teal,29);
  if(stage===0){
    body+=network(250,345,C.gold)+arrow('M295 345H430',C.gold)+badge(520,345,'Send now?',C.gold,180)+arrow('M620 345H735',C.teal)+lander(800,345,C.gold,.8)+rover(910,345,C.teal,.65)+rover(1010,345,C.purple,.65)+arrow('M1005 410H800',C.teal,2)+text(910,468,'Fixed cycle',C.teal,25)+text(520,510,'Movement + timing still learned',C.muted,23);
  }else if(stage===1){
    body+=`<g transform="translate(190 265)">${Array.from({length:25},(_,i)=>`<rect x="${i%5*32+1}" y="${Math.floor(i/5)*32+1}" width="30" height="30" rx="2" fill="${i<12?C.gold:i<18?C.teal:C.cell}" fill-opacity=".8"/>`).join('')}</g>`+rover(530,345,C.gold,.8)+lander(920,345,C.gold,1.15)+arrow('M570 315H855',C.gold,3)+packet(700,315,C.gold,1.3)+arrow('M570 396H855',C.teal,2,'stroke-dasharray="5 8"')+packet(700,396,C.teal,1.3)+cross(785,396,18)+text(700,275,'Self-seen',C.gold,23)+text(700,457,'Received',C.teal,23)+text(360,535,'Peer maps still guide navigation',C.muted,23);
  }else if(stage===2){
    body+=formula(600,300,`Reward = ${sub('C','T')} + β ${sub('A','T')}`,C.ink,37)+cross(777,285,32)+badge(777,367,'β = 0',C.coral,130)+map(265,390,24,C.gold,18)+path('M650 505V412M650 505H936',C.muted)+path('M650 505H710V482H760V454H825V427H930',C.teal,3)+text(325,568,'Final coverage',C.gold,24)+text(795,568,'Speed still measured',C.teal,24);
  }else if(stage===3){
    body+=localCritics()+text(600,548,'Same actors · same communication',C.muted,24);
  }else if(stage===4){
    body+=map(190,280,25,C.teal,20)+arrow('M335 342H430',C.teal)+network(480,342,C.teal)+arrow('M520 342H620',C.teal)+memory(675,342,C.teal,null)+cross(675,342,42)+arrow('M726 342H930',C.teal)+packet(978,342,C.teal,1.5)+arrow('M520 425H920',C.teal,2,'stroke-dasharray="5 8"')+text(250,491,'Map stays',C.teal,27)+text(765,510,'No recurrent state',C.coral,25);
  }else if(stage===5){
    body+=panel(160,252,375,261,C.teal)+panel(665,252,375,261,C.muted)+network(280,327,C.teal)+memory(397,327,C.teal,null)+network(280,433,C.teal)+memory(397,433,C.teal,null)+cross(397,433,30)+arrow('M562 380H638',C.teal);
    body+=text(850,345,'No reliable effect',C.muted,27)+path('M735 378H965',C.muted,1)+text(850,435,'No necessity claim',C.ink,27);
  }else if(stage===6){
    body+=text(492,263,'B on',C.teal,23)+text(732,263,'B off',C.teal,23)+text(303,342,'A on',C.gold,23)+text(303,457,'A off',C.gold,23);
    [[492,335,'Full system'],[732,335,'Remove B'],[492,450,'Remove A']].forEach(([x,y,label])=>{body+=panel(x-105,y-42,210,85,C.teal)+text(x,y+8,label,C.teal,23);});
    body+=`<rect x="627" y="408" width="210" height="85" rx="13" fill="none" stroke="${C.muted}" stroke-opacity=".5" stroke-dasharray="5 8"/>`+text(732,461,'?',C.muted,36)+text(943,450,'Interaction',C.muted,22)+text(600,556,'Comparison design · no results shown',C.muted,22);
  }else if(stage===7){
    body+=panel(160,245,400,275,C.teal)+panel(640,245,400,275,C.gold)+text(360,300,'Main comparison',C.teal,27)+text(360,379,'20M steps',C.teal,39)+text(360,465,'2 conditions × 5 runs',C.muted,23)+text(840,300,'Extra ablations',C.gold,27)+text(840,379,'Separate budget',C.gold,30)+text(840,465,'Measure and report',C.muted,23)+text(600,562,'Independent main runs take priority',C.muted,24);
  }else{
    body+=panel(150,247,400,265,C.gold)+panel(650,247,400,265,C.teal)+text(350,299,'Fixed protocol',C.gold,27)+text(850,299,'With added component',C.teal,27)+map(221,341,17,C.gold,17)+arrow('M325 382H410',C.gold)+packet(453,382,C.gold,1.6)+map(701,341,17,C.gold,17)+arrow('M800 382H843',C.teal)+network(878,382,C.teal)+arrow('M911 382H960',C.teal)+packet(995,382,C.teal,1.6)+text(600,565,'Retrain · compare against fixed protocol',C.muted,24);
  }
  return body+(stage<5?text(600,650,'Same task · matched training and tuning',C.muted,22):'');
}

function evaluation(stage){
  let body=text(600,74,'How we will evaluate',C.ink,31)+panel(90,125,1020,480);
  if(stage===0){
    const titles=['Direct works','Relay helps','Return is cheaper'];
    [265,600,935].forEach((x,i)=>{
      body+=panel(x-145,214,290,316)+text(x,265,titles[i],colours[i],23)+lander(x-90,398,C.gold,.65)+rover(x+75,337,C.gold,.52);
      if(i===1)body+=rover(x,375,C.teal,.43)+arrow(`M${x+48} 347L${x+20} 367`,C.teal)+arrow(`M${x-22} 381L${x-66} 394`,C.teal);
      else body+=route([[x+75,337],[x+75,412],[x-43,412]],colours[i])+arrow(`M${x-45} 412L${x-69} 405`,colours[i]);
      body+=tick(x,475,colours[i]);
    });
    body+=text(600,566,'Hand-built cases before learned comparisons',C.muted,23);
  }else if(stage===1){
    body+=lander(280,330,C.gold,1.25)+map(420,238,52,C.gold,20)+text(880,292,'Primary',C.muted,23)+text(880,350,'Final coverage',C.gold,31)+formula(880,399,sub('C','T'),C.gold,34)+badge(600,548,'100 fixed test maps',C.teal,300);
  }else if(stage===2){
    body+=text(600,183,'Coverage over time',C.teal,27)+text(971,222,'Illustration',C.muted,18)+path('M225 490V245M225 490H1000',C.muted)+text(182,492,'0%',C.muted,19)+text(177,285,'100%',C.muted,19)+text(410,301,'Earlier',C.teal,22)+text(795,447,'Later',C.gold,22);
    body+=`<path d="M225 490H335V452H445V390H565V332H710V280H985V490Z" fill="${C.teal}" fill-opacity=".13"/>`+path('M225 490H335V452H445V390H565V332H710V280H985',C.teal,3)+path('M225 490H440V468H570V425H685V375H800V320H900V280H985',C.gold,3,'stroke-dasharray="7 9"')+text(1010,540,'Time',C.muted,22)+formula(620,560,`Average coverage ${sub('A','T')}`,C.teal,27);
  }else if(stage===3){
    body+=text(600,183,'Where information waits',C.teal,27)+map(210,240,48,C.teal,22)+map(750,240,48,C.gold,13)+arrow('M485 357H711',C.teal)+packet(600,357,C.teal,1.35)+text(330,535,'Known by rovers',C.teal,27)+text(870,535,'Delivered to lander',C.gold,27);
  }else if(stage===4){
    body+=text(600,183,'Independent training runs',C.teal,27);
    [0,1,2,3,4].forEach(i=>{const x=240+i*180;body+=map(x-31,250,12,C.teal,18)+arrow(`M${x} 320V365`,C.teal)+`<circle cx="${x}" cy="402" r="18" fill="${C.teal}" fill-opacity=".15" stroke="${C.teal}" stroke-width="2"/>`;});
    body+=path('M240 447v22H960v-22',C.muted)+arrow('M600 474V513',C.teal)+text(600,557,'Run means → uncertainty',C.ink,28)+text(600,640,'50 validation maps · 100 shared test maps',C.muted,22);
  }else if(stage===5){
    body+=text(600,186,'When should handoffs help?',C.teal,28)+panel(148,229,420,294,C.teal)+panel(632,229,420,294,C.gold);
    body+=lander(214,407,C.gold,.7)+rover(502,290,C.gold,.55)+rover(351,352,C.teal,.55)+route([[502,290],[502,458],[260,458],[260,407]],C.gold)+arrow('M475 301L378 343',C.teal,3)+arrow('M323 361L244 397',C.teal,3)+text(358,488,'Long return · cheap relay',C.teal,23);
    body+=lander(722,383,C.gold,.7)+rover(829,338,C.gold,.55)+rover(978,290,C.teal,.55)+arrow('M800 350L751 373',C.gold,3)+path('M854 329L950 300L746 384',C.teal,1.7,'stroke-dasharray="4 7" opacity=".4"')+text(842,488,'Short return',C.gold,23);
  }else if(stage===6){
    body+=text(600,185,'Change one setting at a time',C.teal,28)+panel(145,236,420,265,C.teal)+panel(635,236,420,265,C.gold);
    body+=text(355,293,'Radio range',C.teal,27)+text(355,383,'3     6     10',C.teal,37)+text(355,437,'cells',C.muted,22)+text(845,293,'Send duration',C.gold,27)+text(845,383,'1     2     4',C.gold,37)+text(845,437,'steps',C.muted,22)+text(600,551,'Test-only change ≠ matched retraining',C.muted,25);
  }else{
    body+=text(600,184,'Report the evidence',C.teal,28)+world(192,254,43)+arrow('M535 356H660',C.teal)+panel(699,260,295,190,C.teal)+text(846,320,'Travel · queues',C.muted,25)+text(846,372,'Training stability',C.muted,25)+text(600,541,'Helpful, harmful, or no reliable effect',C.ink,27);
  }
  return body;
}

/** Caption-aligned, deterministic research teaching diagrams. */
export function researchSVG(name,t,options={}){
  const limits={baseline:6,'baseline-external':0,related:3,optimisation:5,scripts:3,experiment:3,fallback:5,ablations:8,evaluation:7};
  if(!(name in limits))return '';
  const stage=clamp(Math.floor(options.stage??0),0,limits[name]),progress=clamp(options.progress??1);
  const renderers={baseline,'baseline-external':baselineExternal,related,optimisation:()=>optimisation(stage,t,progress),scripts:()=>scripts(stage,progress),experiment,fallback,ablations,evaluation};
  return wrap(name,stage,renderers[name](stage),`${name}: explanatory schematic, stage ${stage+1}. Illustrative diagrams show the proposed method and experimental controls, not learned results.`);
}
