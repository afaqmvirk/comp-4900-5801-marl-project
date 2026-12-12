import { ramp } from './lunar-assets.js';

export const photos = [
  { file:'cadre-rovers.jpg', alt:'Three NASA CADRE rovers and their base-station hardware in a JPL clean room', from:0, to:12 },
  { file:'apollo-terrain.jpg', alt:'Apollo 17 photograph of the lunar surface at Taurus-Littrow', from:10, to:25 },
];
const C={unknown:'#17242c',free:'#87b8b0',hazard:'#b88c7d',poi:'#cfb67f',lander:'#f0d29b'};
export function memorySVG(map, known, colour='#89cfc4', active=null, options={}) {
  const highlights=Array.isArray(options)?options:options.highlights||options.records||[],strength=Math.max(0,Math.min(1,options.strength??1));
  const received=new Set(strength>0?highlights.map(record=>`${record.x},${record.y}`).filter(k=>known.has(k)):[]);
  const age=options.time===undefined?0:Math.max(0,options.time-(options.arrival??options.time)),pulse=.78+.22*Math.cos(age*Math.PI*2);
  const size=18,cell=(x,y)=>[x*size,(map.height-1-y)*size];let rects='';
  for(let y=0;y<map.height;y++)for(let x=0;x<map.width;x++){
    const record=known.get(`${x},${y}`),[px,py]=cell(x,y);let fill=record?(record.label==='free'?colour:C[record.label]):C.unknown;
    rects+=`<rect x="${px+1}" y="${py+1}" width="15.5" height="15.5" rx="1" fill="${fill}" opacity="${record?record.self===false?.73:1:.7}" stroke="#728a8f" stroke-opacity="${record?0:.12}"/>`;
    if(record?.label==='poi')rects+=`<circle cx="${px+9}" cy="${py+9}" r="4.5" fill="none" stroke="#f3deaa" stroke-width="1.5"/><circle cx="${px+9}" cy="${py+9}" r="2" fill="#fff0ca"/>`;
    if(record?.label==='hazard')rects+=`<path d="M${px+4} ${py+12}l4-7 6 7z" fill="#433d3a"/>`;
    if(received.has(`${x},${y}`))rects+=`<rect class="received-record" data-received-record="${x},${y}" x="${px+.6}" y="${py+.6}" width="16.3" height="16.3" rx="1.4" fill="none" stroke="#bdf4df" stroke-width="${1.1+strength*.45}" opacity="${strength*pulse}"/>`;
  }
  const [lx,ly]=cell(...map.lander);rects+=`<path d="M${lx+5} ${ly+12}l1-8h6l1 8m-9 2 2-2m8 2-2-2" stroke="#fff0c6" stroke-width="1.3" fill="none"/>`;
  if(active){const [x,y]=cell(active.x,active.y);rects+=`<path d="M${x+9} ${y+3}l5 10-5-2-5 2z" fill="#e8fcf1" transform="rotate(${active.heading*90} ${x+9} ${y+9})"/>`;}
  return `<svg viewBox="0 0 ${map.width*size} ${map.height*size}" data-received-count="${received.size}" role="img" aria-label="Stored tile records; dark cells are unknown">${rects}</svg>`;
}
const roverIcon=(x,y,colour='#b7c3c4')=>`<g transform="translate(${x} ${y})" stroke="${colour}" stroke-width="3" fill="#121b21"><rect x="-27" y="-20" width="54" height="40" rx="4"/><path d="M-16-20v40M16-20v40M-27 0h54" stroke-opacity=".4"/><path d="M-35-13v10m0 6v10m70-26v10m0 6v10" stroke-width="9"/><path d="M0-20v-13m-9 0h18"/></g>`;
const path=(d,c,width=3,extra='')=>`<path d="${d}" fill="none" stroke="${c}" stroke-width="${width}" stroke-linecap="round" ${extra}/>`;

const colours=['#edbb87','#87cfc8','#bdafe4'];
const clamp=value=>Math.max(0,Math.min(1,value));
const arrow=(d,c='#a9c1bb',width=2,extra='')=>path(d,c,width,`marker-end="url(#arrowhead)" ${extra}`);
const arrowDef='<defs><marker id="arrowhead" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L8 4L0 8" fill="context-stroke"/></marker></defs>';
const label=(x,y,text,colour='#c5d9d1',extra='')=>`<text x="${x}" y="${y}" text-anchor="middle" fill="${colour}" ${extra}>${text}</text>`;
const tileMap=(x,y,colour,index=0,size=16)=>`<g transform="translate(${x} ${y})">${Array.from({length:25},(_,k)=>{
  const known=index<0||(k+index*7)%25<13,obstacle=k===(7+index*3)%25;
  return `<rect x="${k%5*size}" y="${Math.floor(k/5)*size}" width="${size-2}" height="${size-2}" rx="1" fill="${known?(obstacle?'#b88c7d':colour):'#1b2c35'}" opacity="${known?.85:.7}"/>`;
}).join('')}</g>`;
const network=(x,y,c)=>`<g>${[-16,0,16].map((dy,i)=>[-13,13].map(dx=>`<circle cx="${x+dx}" cy="${y+dy}" r="3" fill="${c}"/>`).join('')+path(`M${x-13} ${y+dy}L${x+13} ${y-dy}`,c,1.2)+path(`M${x-13} ${y+dy}H${x+13}`,c,1.2)).join('')}</g>`;
const landerIcon=(x,y,c='#e6c58d',scale=1)=>`<g transform="translate(${x} ${y}) scale(${scale})" fill="#1a2325" stroke="${c}" stroke-width="2"><path d="M-11 8l3-19H8l3 19zM-11 8l-7 9m29-9 7 9M0-11v-12m0 1 11-7M-18 17h8m20 0h8"/></g>`;
const packetIcon=(x,y,c='#9cdaca',scale=1)=>`<g transform="translate(${x} ${y}) scale(${scale})">${[0,1,2,3].map(k=>`<rect x="${k%2*9-8}" y="${Math.floor(k/2)*9-8}" width="7" height="7" rx="1" fill="${c}"/>`).join('')}</g>`;

// The timeline may override each stage with a caption-aligned 0..1 value.
// Every rover has its own coloured recurrent state; only the parameters θ match.
export function trainingSVG(t,options={}) {
  const inputs=options.inputs??ramp(t,0,5),policies=options.policies??ramp(t,6,12);
  const execution=options.execution??ramp(t,29,31);
  const critic=(options.critic??ramp(t,15,19))*(1-execution);
  const update=(options.update??ramp(t,22,25))*(1-execution);
  const flow=options.flow??1,pulse=(t*.15)%1;
  const encoder=options.encoder??policies,recurrent=options.recurrent??policies,shared=options.shared??policies,actionHead=options.actions??policies,mask=options.mask??0;
  let rows='';
  for(let i=0;i<3;i++){
    const y=165+i*145,c=colours[i],chosen=(Math.floor(t*.5)+i*2)%(mask>.5?6:7);
    const actions=Array.from({length:7},(_,a)=>{
      const x=905+a*36,active=a===chosen;
      let glyph=a===0?path(`M${x} ${y+9}v-18m-7 7 7-7 7 7`,c,2)
        :a===1?path(`M${x+8} ${y+9}V${y-3}q0-7-7-7h-9m6-6-6 6 6 6`,c,2)
        :a===2?path(`M${x-8} ${y+9}V${y-3}q0-7 7-7h9m-6-6 6 6-6 6`,c,2)
        :a===3?path(`M${x-4} ${y-9}v18m8-18v18`,c,3)
        :a===4?landerIcon(x,y,c,.53)
        :`<g transform="translate(${x} ${y}) scale(.29)">${roverIcon(0,0,colours[[0,1,2].filter(peer=>peer!==i)[a-5]])}</g>`;
      return `<g opacity="${a===6&&mask>.5?.16:active?1:.45}"><rect x="${x-16}" y="${y-25}" width="32" height="50" rx="5" fill="${active?c:'#12232b'}" fill-opacity="${active?.15:.4}" stroke="${c}" stroke-opacity="${active?.8:.12}"/>${glyph}</g>${a===6?path(`M${x-12} ${y+22}l24-44`,'#edaa91',2,`opacity="${mask}"`):''}`;
    }).join('');
    rows+=`<g opacity="${inputs}"><g transform="translate(80 ${y}) scale(.66)">${roverIcon(0,0,c)}</g>${tileMap(165,y-39,c,i)}${arrow(`M112 ${y}H151`,c)}</g>`;
    rows+=`<g data-encoder="${i}" opacity="${encoder}">${arrow(`M257 ${y}H346`,c)}<circle cx="410" cy="${y}" r="32" fill="#152b32" stroke="#c8d9d2" stroke-opacity=".6"/>${network(410,y,'#c8d9d2')}</g>`;
    rows+=`<g data-recurrent="${i}" opacity="${recurrent}">${arrow(`M454 ${y}H585`,c)}<rect x="602" y="${y-28}" width="87" height="56" rx="8" fill="${c}" fill-opacity=".12" stroke="${c}" stroke-width="2"/>${label(645,y+8,`h<tspan baseline-shift="sub" style="font-size:16px">${i+1}</tspan>`,c,'style="font-style:italic;font-size:29px"')}${arrow(`M685 ${y-20}q35-22-40-22q-60 0-42 18`,c,1.8)}<circle cx="${460+pulse*122}" cy="${y}" r="4" fill="${c}" opacity="${flow}"/></g>`;
    rows+=`<g data-action-head="${i}" opacity="${actionHead}">${arrow(`M705 ${y}H865`,c)}${actions}</g>`;
  }
  return `<svg viewBox="0 0 1200 720" class="training-diagram" role="img" aria-label="Three private maps feed matching encoders and separate recurrent memories, then seven action outputs. Shared weights do not share memory. The full-world critic appears only during training.">${arrowDef}<g opacity="${inputs}">${label(205,65,'Private map')}</g><g opacity="${encoder}">${label(410,65,'Encoder')}</g><g opacity="${recurrent}">${label(645,65,'Memory')}</g><g opacity="${actionHead}">${label(1010,65,'7 actions')}</g><g opacity="${shared}">${path('M375 86H760m-385 0v12m385-12v12','#b7c9c1',1.3,'opacity=".55"')}${label(565,113,'Shared weights θ','#a7bfb4','class="small"')}</g>${rows}<g opacity="${critic}">${tileMap(220,578,'#b7bcab',-1,13)}${label(250,673,'Full world','#bdc2b2','class="small"')}${arrow('M301 612H472','#d5bc8b')}<rect x="490" y="568" width="224" height="88" rx="9" fill="#252b29" stroke="#d5bc8b" stroke-width="1.5"/>${label(602,604,'Critic','#e4cca0')}${label(602,633,'Training only','#bda986','class="small"')}${arrow('M730 612H858','#d5bc8b',2,'stroke-dasharray="4 7"')}${label(921,620,'Value estimate','#d8c8a9','class="small"')}</g><g opacity="${update}">${arrow('M602 562V528H785V122H761','#cee8d6',2,'stroke-dasharray="4 7"')}${label(852,545,'PPO update','#cee8d6','class="small"')}</g></svg>`;
}

export function chartSVG(t,kind='reward',options={}) {
  const evaluation=kind==='evaluation';
  const progress=clamp(options.progress??ramp(t,evaluation?13:26,evaluation?35:42));
  const second=clamp(options.second??ramp(t,evaluation?36:40,evaluation?47:49));
  const comparison=clamp(options.comparison??second),final=clamp(options.final??ramp(t,45,50));
  // The end marker belongs to the completed trace, including when the timeline
  // requests final coverage before the line has finished drawing.
  const finalOpacity=progress===1?final:0;
  const d1='M150 550H195V532H235V505H285V460H335V420H385V340H445V300H500V260H560V215H640V177H745V160H1045';
  const d2='M150 550H260V542H345V525H425V500H505V455H580V410H660V350H740V282H815V225H885V185H955V160H1045';
  const uid=`coverage-${kind}`;
  return `<svg viewBox="0 0 1200 680" class="coverage-chart" role="img" aria-label="Illustration, not experimental results. Earlier and later delivery attain the same final lander coverage. Earlier delivery has a larger area under the coverage curve."><defs><clipPath id="${uid}-reveal"><rect x="145" y="80" width="${910*progress}" height="480"/></clipPath><linearGradient id="${uid}-area" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#93d8c7" stop-opacity=".15"/><stop offset="1" stop-color="#93d8c7" stop-opacity="0"/></linearGradient></defs><g opacity=".2">${[75,312.5,550].map(y=>path(`M150 ${y}H1045`,'#97aaa5',1)).join('')}</g>${path('M150 75V550H1063','#bccbc3',2)}${label(105,84,'100%','#b8c9bf','class="small"')}${label(111,558,'0%','#b8c9bf','class="small"')}${label(150,32,'Coverage','#d6e6df')}${label(1024,610,'Time','#bccbc3')}${label(992,32,'Illustration','#91a49b','class="small"')}<g clip-path="url(#${uid}-reveal)"><path d="${d1}V550H150Z" fill="url(#${uid}-area)" opacity="${1-comparison*.6}"/><path d="${d1}L955 160V185H885V225H815V282H740V350H660V410H580V455H505V500H425V525H345V542H260V550H150Z" fill="#93d8c7" fill-opacity="${.15*comparison}"/>${path(d1,'#9bded0',4)}<g opacity="${second}">${path(d2,'#e8b77e',4,'stroke-dasharray="10 7"')}</g></g><g opacity="${ramp(progress,.5,.75)}">${label(500,235,'Earlier','#9bded0')}</g><g opacity="${second*ramp(progress,.65,.85)}">${label(725,397,'Later','#e8b77e')}</g><g data-coverage-final="true" opacity="${finalOpacity}">${path('M1072 550V160h-10m10 0h10','#d7cfab',1.7,'stroke-dasharray="3 7"')}<circle cx="1045" cy="160" r="7" fill="#e3d9b5" stroke="#0d2027" stroke-width="2"/></g></svg>`;
}

const pointOnRoute=(route,progress)=>{
  const p=clamp(progress)*(route.length-1),i=Math.min(route.length-2,Math.floor(p)),f=p-i;
  return route[i].map((value,axis)=>value+(route[i+1][axis]-value)*f);
};
const miniTerrain=(x,y)=>`<g transform="translate(${x} ${y})">${Array.from({length:35},(_,k)=>{
  const gx=k%7,gy=Math.floor(k/7),hazard=[[2,1],[3,1],[3,2]].some(([hx,hy])=>gx===hx&&gy===hy);
  return `<rect x="${gx*50+1}" y="${gy*50+1}" width="48" height="48" rx="2" fill="${hazard?'#6f6458':'#243c3e'}" fill-opacity="${hazard?.9:.7}" stroke="#a3b6a6" stroke-opacity=".14"/>${hazard?`<path d="M${gx*50+10} ${gy*50+38}l10-24 12 4 10 20z" fill="#a79983" opacity=".6"/>`:''}`;
}).join('')}</g>`;
export function comparisonSVG(t,options={}) {
  const direct=options.direct??ramp(t,0,3),relay=options.relay??ramp(t,5,8);
  const dp=clamp(options.directProgress??ramp(t,3,13)),rp=clamp(options.relayProgress??ramp(t,8,18));
  const matched=options.matched??ramp(t,17,20),scripts=options.scripts??ramp(t,25,30);
  // Repeated coordinates are turning actions: face south before returning,
  // then turn west in place at the corner before moving along the bottom row.
  const left=[5,1],route=[[5,1,0],[5,1,90],[5,1,180],[5,2,180],[5,3,180],[5,4,180],[5,4,270],[4,4,270],[3,4,270],[2,4,270]],pos=pointOnRoute(route,dp/.8);
  const right=[5,1-clamp((rp-.5)*2)];
  const lx=125,rx=725,top=200,pt=(base,p)=>[base+p[0]*50+25,top+p[1]*50+25];
  const [dx,dy]=pt(lx,pos),[ex,ey]=pt(rx,right),[sx,sy]=pt(rx,left),[mx,my]=pt(rx,[4,3]),[bx,by]=pt(rx,[1,4]);
  const first=clamp(rp*2),last=clamp((rp-.5)*2);
  const [px,py]=first<1?[sx+(mx-sx)*first,sy+(my-sy)*first]:[mx+(bx-mx)*last,my+(by-my)*last];
  const directPacket=clamp((dp-.8)/.2);
  const stillPeers=base=>[[[4,3],'#87cfc8'],[[1,0],'#bdafe4']].map(([p,c])=>{const [x,y]=pt(base,p);return `<g transform="translate(${x} ${y}) scale(.52)">${roverIcon(0,0,c)}</g>`;}).join('');
  const [thirdX,thirdY]=pt(rx,[1,0]);
  return `<svg viewBox="0 0 1200 720" role="img" aria-label="The same three rovers and terrain in two conditions: a direct reporter drives home, while a peer relay forwards the record in two sends and the explorer continues. Maps, reward, and training budget are matched.">${arrowDef}${path('M600 130V520','#a4b9ad',1,'opacity=".2"')}<g opacity="${direct}">${label(300,115,'Direct reporting','#edc397')}${miniTerrain(lx,top)}${landerIcon(...pt(lx,[1,4]))}${path('M400 275V425H250','#e2b17f',3,'stroke-dasharray="5 8" opacity=".7"')}${stillPeers(lx)}<g data-comparison-rover="direct" transform="translate(${dx} ${dy}) rotate(${pos[2]}) scale(.52)">${roverIcon(0,0,'#edbb87')}</g>${packetIcon(250-directPacket*50,425,'#edbb87',dp>.8&&dp<1?1:0)}${path('M200 450V490H297V516','#e5bd8b',1.5,'opacity=".5"')}<g transform="translate(197 525)">${Array.from({length:16},(_,i)=>`<rect x="${i%8*25}" y="${Math.floor(i/8)*25}" width="21" height="21" rx="2" fill="${dp>=1?'#e5bd8b':'#1b2c32'}"/>`).join('')}</g></g><g opacity="${relay}">${label(900,115,'Peer handoff','#9bded0')}${miniTerrain(rx,top)}${landerIcon(bx,by)}${path(`M${sx} ${sy}L${mx} ${my}L${bx} ${by}`,'#9bded0',3,'stroke-dasharray="5 8" opacity=".7"')}${arrow(`M${sx} ${sy}V${top+25}`,'#e4b88a',2,'opacity=".55"')}<g transform="translate(${ex} ${ey}) scale(.52)">${roverIcon(0,0,'#edbb87')}</g><g transform="translate(${mx} ${my}) scale(.52)">${roverIcon(0,0,'#87cfc8')}</g><g transform="translate(${thirdX} ${thirdY}) scale(.52)">${roverIcon(0,0,'#bdafe4')}</g>${[0,1,2,3].map(k=>`<rect x="${mx+25+k%2*9}" y="${my-10+Math.floor(k/2)*9}" width="7" height="7" rx="1" fill="${first>=1?'#b6eee0':'#1b2c32'}"/>`).join('')}${packetIcon(px,py,'#b6eee0',rp>0&&rp<1?1:0)}${path(`M${bx} 450V490H897V516`,'#9bded0',1.5,'opacity=".5"')}<g transform="translate(797 525)">${Array.from({length:16},(_,i)=>`<rect x="${i%8*25}" y="${Math.floor(i/8)*25}" width="21" height="21" rx="2" fill="${rp>=1?'#9bded0':'#1b2c32'}"/>`).join('')}</g></g><g opacity="${matched}">${path('M205 596v15H995v-15','#adbaad',1.4,'opacity=".65"')}${label(600,648,'Same maps · reward · budget','#c4d2c4','class="small"')}</g><g opacity="${scripts}"><rect x="495" y="531" width="210" height="42" rx="5" fill="#182c32" stroke="#b8c9bd" stroke-opacity=".5"/>${label(600,559,'Fixed rules','#c1d3c5','class="small"')}</g></svg>`;
}

export function riskSVG(t,options={}) {
  const beat=options.beat??Math.min(3,Math.floor(Math.max(0,t-3)/17));
  const progress=clamp(options.progress??((t-3-beat*17)/17));
  let diagram='',title='';
  if(beat===0){
    title='Reachable terrain';
    diagram=`${miniTerrain(425,200)}<g transform="translate(500 425) scale(.6)">${roverIcon(0,0,'#edbb87')}</g>${path('M500 425V275H700','#de9a87',3,'stroke-dasharray="5 8" opacity=".5"')}${path('M500 425H750V275H700','#9bded0',4,`pathLength="1" stroke-dasharray="${progress} 1"`)}<circle cx="700" cy="275" r="9" fill="#d7bc83"/>${path('M965 330l18 18 34-43','#a7e2c6',4,`opacity="${ramp(progress,.7,1)}"`)}`;
  }else if(beat===1){
    title='One hop per step';
    // With caption progress eased by the timeline, .9 is reached about 80%
    // through the span. Complete the report there and hold the filled memory.
    const phase=clamp(progress/.9)*2,first=clamp(phase),second=clamp(phase-1);
    diagram=`${path('M215 330H985','#819b92',2,'stroke-dasharray="4 8"')}${landerIcon(985,330)}<g transform="translate(215 330) scale(.8)">${roverIcon(0,0,'#edbb87')}</g><g transform="translate(600 330) scale(.8)">${roverIcon(0,0,'#87cfc8')}</g>${packetIcon(phase<1?215+first*385:600+second*385,330,'#b6eee0',phase<2?1.2:0)}${label(400,235,'t','#d7e6db')}${label(785,235,'t + 1','#d7e6db')}${path('M600 400V445','#87cfc8',2)}<rect x="578" y="448" width="44" height="44" rx="4" fill="${phase>=1?'#87cfc8':'#1e3038'}" stroke="#87cfc8" stroke-opacity=".5"/><rect x="963" y="448" width="44" height="44" rx="4" fill="${phase>=2?'#e6c58d':'#1e3038'}" stroke="#e6c58d" stroke-opacity=".5"/>`;
  }else if(beat===2){
    title='Local information';
    diagram=`${tileMap(220,220,'#a0c8b9',2,38)}<rect x="211" y="211" width="199" height="199" rx="7" fill="none" stroke="#8ec6b5" stroke-width="2"/><g opacity="${1-ramp(progress,.2,.8)}">${tileMap(465,220,'#bfaedb',1,38)}${path('M650 310H850','#c3aeda',2,'stroke-dasharray="5 8"')}${path('M714 285l45 50m0-50-45 50','#db9e8c',3)}</g>${arrow('M423 435H864','#a0d1c1',3)}<circle cx="920" cy="435" r="44" fill="#152b32" stroke="#9bded0" stroke-width="2"/>${network(920,435,'#a0d1c1')}${label(311,473,'Private map','#9bded0','class="small"')}`;
  }else if(beat===4){
    title='Local critics';
    diagram=colours.map((c,i)=>{
      const x=280+i*320;
      return `<g><g transform="translate(${x} 225) scale(.65)">${roverIcon(0,0,c)}</g>${tileMap(x-39,285,c,i)}${arrow(`M${x} 376V417`,c)}<rect x="${x-74}" y="430" width="148" height="100" rx="10" fill="#12272d" stroke="${c}" stroke-width="2"/>${network(x-30,480,c)}<circle cx="${x+37}" cy="480" r="19" fill="${c}" fill-opacity=".12" stroke="${c}" stroke-width="1.5"/>${label(x+37,487,'V',c,'class="small"')}${arrow(`M${x+37} 456q0-39-67-39v25`,c,1.5,'stroke-dasharray="3 5"')}</g>`;
    }).join('');
  }else{
    title='Learn the send decision';
    diagram=`${miniTerrain(215,200)}${path('M290 425H490V275','#a0b5a8',3,'stroke-dasharray="5 8"')}<g transform="translate(490 275) scale(.65)">${roverIcon(0,0,'#edbb87')}</g>${arrow('M600 325H770','#9bded0',2)}<rect x="790" y="266" width="195" height="118" rx="10" fill="#12272d" stroke="#9bded0" stroke-width="2"/>${network(840,325,'#9bded0')}${packetIcon(935,325,'#9bded0',1.5)}${label(390,510,'Scripted route','#bac9bc','class="small"')}${label(887,510,'Learned sending','#9bded0','class="small"')}`;
  }
  return `<svg viewBox="0 0 1200 720" role="img" aria-label="Verification: reachable map routes, one radio hop per step, private policy inputs, local critics, and scripted navigation as a fallback.">${arrowDef}${label(600,100,title,'#d0e1d4')}${diagram}</svg>`;
}
