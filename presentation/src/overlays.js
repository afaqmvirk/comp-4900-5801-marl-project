import { ramp } from './lunar-assets.js';

export const photos = [
  { file:'tycho.png', alt:'An oblique Lunar Reconnaissance Orbiter photograph of Tycho crater', from:0, to:12 },
  { file:'apollo-terrain.jpg', alt:'Apollo 17 photograph of the lunar surface at Taurus-Littrow', from:10, to:21 },
  { file:'cadre-rovers.jpg', alt:'Three NASA CADRE rovers and their base-station hardware in a JPL clean room', from:19, to:36 },
  { file:'apollo-terrain.jpg', alt:'Distant rover and rough lunar terrain photographed during Apollo 17', from:34, to:55 },
];
const C={unknown:'#17242c',free:'#87b8b0',hazard:'#b88c7d',poi:'#cfb67f',lander:'#f0d29b'};
export function memorySVG(map, known, colour='#89cfc4', active=null) {
  const size=18,cell=(x,y)=>[x*size,(map.height-1-y)*size];let rects='';
  for(let y=0;y<map.height;y++)for(let x=0;x<map.width;x++){
    const record=known.get(`${x},${y}`),[px,py]=cell(x,y);let fill=record?(record.label==='free'?colour:C[record.label]):C.unknown;
    rects+=`<rect x="${px+1}" y="${py+1}" width="15.5" height="15.5" rx="1" fill="${fill}" opacity="${record?record.self===false?.73:1:.7}" stroke="#728a8f" stroke-opacity="${record?0:.12}"/>`;
    if(record?.label==='poi')rects+=`<circle cx="${px+9}" cy="${py+9}" r="4.5" fill="none" stroke="#f3deaa" stroke-width="1.5"/><circle cx="${px+9}" cy="${py+9}" r="2" fill="#fff0ca"/>`;
    if(record?.label==='hazard')rects+=`<path d="M${px+4} ${py+12}l4-7 6 7z" fill="#433d3a"/>`;
  }
  const [lx,ly]=cell(...map.lander);rects+=`<path d="M${lx+5} ${ly+12}l1-8h6l1 8m-9 2 2-2m8 2-2-2" stroke="#fff0c6" stroke-width="1.3" fill="none"/>`;
  if(active){const [x,y]=cell(active.x,active.y);rects+=`<path d="M${x+9} ${y+3}l5 10-5-2-5 2z" fill="#e8fcf1" transform="rotate(${active.heading*90} ${x+9} ${y+9})"/>`;}
  return `<svg viewBox="0 0 ${map.width*size} ${map.height*size}" role="img" aria-label="Stored tile records; dark cells are unknown">${rects}</svg>`;
}
const roverIcon=(x,y,colour='#b7c3c4')=>`<g transform="translate(${x} ${y})" stroke="${colour}" stroke-width="3" fill="#121b21"><rect x="-27" y="-20" width="54" height="40" rx="4"/><path d="M-16-20v40M16-20v40M-27 0h54" stroke-opacity=".4"/><path d="M-35-13v10m0 6v10m70-26v10m0 6v10" stroke-width="9"/><path d="M0-20v-13m-9 0h18"/></g>`;
const path=(d,c,width=3,extra='')=>`<path d="${d}" fill="none" stroke="${c}" stroke-width="${width}" stroke-linecap="round" ${extra}/>`;

export function trainingSVG(t) {
  const inputs=ramp(t,0,9),policies=ramp(t,9,18),critic=ramp(t,19,28)*(1-ramp(t,44,49)),update=ramp(t,29,38)*(1-ramp(t,44,49));
  const pulse=(t*.09)%1;
  let nodes='';for(let i=0;i<3;i++){const x=260+i*340,c=['#edbb87','#87cfc8','#bdafe4'][i];
    nodes+=`<g opacity="${inputs}">${roverIcon(x,665,c)}<g transform="translate(${x-44} 478)">${Array.from({length:25},(_,k)=>`<rect x="${k%5*18}" y="${Math.floor(k/5)*18}" width="15" height="15" rx="1" fill="${k<(i+1)*5+6?c:'#18232b'}" opacity=".65"/>`).join('')}</g>${path(`M${x} 606V585`,c,2)}</g>`;
    nodes+=`<g opacity="${policies}">${path(`M${x} 466V390`,c,2)}<circle cx="${x}" cy="345" r="43" fill="#101c23" stroke="${c}" stroke-width="2"/><g stroke="${c}" fill="${c}">${[-12,0,12].map((dy,k)=>`<circle cx="${x-16}" cy="${345+dy}" r="2"/><circle cx="${x+16}" cy="${345+dy}" r="2"/>${path(`M${x-16} ${345+dy}L${x+16} ${345-dy}`,c,1)}`).join('')}</g><text x="${x}" y="425" text-anchor="middle" fill="${c}">Local policy</text><circle cx="${x}" cy="${460-pulse*65}" r="4" fill="${c}"/></g>`;
    nodes+=`<g opacity="${critic}">${path(`M${x} 302Q${x} 170 600 180`,'#d4b884',2,'stroke-dasharray="4 8"')}</g>`;
  }
  return `<svg viewBox="0 0 1200 800" class="training-diagram" aria-label="Shared local policy with separate rover memory; central critic only during training">${nodes}<g opacity="${critic}"><rect x="474" y="116" width="252" height="90" rx="7" fill="#1b2023" stroke="#d7ba87" stroke-width="1.5"/><text x="600" y="154" text-anchor="middle" fill="#eed6ac">Central critic</text><text x="600" y="181" text-anchor="middle" class="small" fill="#ad9d84">Training only</text></g><g opacity="${update}">${path('M600 220v52M600 272H260m340 0h340M260 272v30M940 272v30','#cee8d6',2)}<text x="600" y="247" text-anchor="middle" fill="#d3e4db" class="small">Shared update</text></g></svg>`;
}

export function chartSVG(t,kind='reward') {
  const progress=ramp(t,kind==='evaluation'?13:26,kind==='evaluation'?35:42);
  const d1='M160 584L235 570L300 535L365 501L430 465L495 380L560 358L625 300L690 260L760 210L840 190L1040 190';
  const d2='M160 584L310 580L400 560L500 510L590 472L680 410L780 320L880 230L950 190L1040 190';
  const second=ramp(t,kind==='evaluation'?36:40,kind==='evaluation'?47:49);
  return `<svg viewBox="0 0 1200 800" class="coverage-chart" aria-label="Illustrative coverage over time; not experimental results"><defs><linearGradient id="area" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#8bd0c7" stop-opacity=".18"/><stop offset="1" stop-color="#8bd0c7" stop-opacity="0"/></linearGradient><clipPath id="reveal"><rect x="155" y="120" width="${900*progress}" height="485"/></clipPath></defs><g opacity=".38">${[190,320,450,584].map(y=>path(`M160 ${y}H1040`,'#718189',1)).join('')}</g>${path('M160 155V584H1040','#a0aaa9',1.5)}<g clip-path="url(#reveal)"><path d="${d1}V584H160Z" fill="url(#area)"/>${path(d1,'#9bded0',4)}<g opacity="${second}">${path(d2,'#e1b483',3,'stroke-dasharray="7 8"')}</g></g><text x="160" y="110" fill="#d6e6df">Lander coverage</text><text x="1040" y="632" text-anchor="end" fill="#b7c2c1">Time</text><text x="1040" y="110" text-anchor="end" class="small" fill="#909d9e">Illustration</text><g opacity="${ramp(t,kind==='evaluation'?45:45,kind==='evaluation'?50:50)}"><circle cx="1040" cy="190" r="6" fill="#f1d1a0"/><text x="1030" y="166" text-anchor="end" fill="#edcf9f" class="small">Final coverage</text></g></svg>`;
}

export function comparisonSVG(t) {
  const a=ramp(t,0,10),b=ramp(t,13,23);
  return `<svg viewBox="0 0 1200 800" aria-label="Matched direct reporting and peer relay comparison">${path('M600 220V630','#8da19f',1,'opacity=".3"')}<g opacity="${a}">${roverIcon(250,300,'#e3b784')}${path('M250 345V530H440','#e3b784',3,'stroke-dasharray="6 8"')}<rect x="420" y="509" width="43" height="43" rx="3" fill="#272925" stroke="#dec99d"/><text x="300" y="610" text-anchor="middle" fill="#ead5b2">Direct reporting</text></g><g opacity="${b}">${roverIcon(800,300,'#8bd2c8')}${roverIcon(970,440,'#c2afe0')}${path('M825 320Q960 300 970 402M970 483V530H1120','#8bd2c8',3)}<rect x="1100" y="509" width="43" height="43" rx="3" fill="#272925" stroke="#dec99d"/><text x="900" y="610" text-anchor="middle" fill="#a7dfd5">Peer communication</text></g><text x="600" y="710" text-anchor="middle" fill="#aebfba" class="small" opacity="${ramp(t,28,34)}">Same maps · same budget · same reward</text></svg>`;
}

export function riskSVG(t) {
  const p=Math.min(2,Math.floor(Math.max(0,t-5)/20));const labels=['Check the rules','Check delayed credit','Simplify the task'];
  const progress=(t-5-p*20)/20;
  return `<svg viewBox="0 0 1200 800" aria-label="Rule verification, delayed credit diagnosis, and simpler fallback tasks"><g transform="translate(600 390)"><circle r="122" fill="#0a1218" fill-opacity=".8" stroke="#a8c8be" stroke-opacity=".35"/>${p===0?`${path('M-62 0l38 38L65-50','#9fd8be',6)}<circle r="96" fill="none" stroke="#9fd8be" stroke-width="2" stroke-dasharray="${Math.max(0,progress)*604} 604" transform="rotate(-90)"/>`:p===1?`${[-60,-20,20,60].map((x,i)=>`<rect x="${x-12}" y="-12" width="24" height="24" rx="2" fill="${i<=Math.floor(progress*4)?'#d7bb86':'#253136'}"/>`).join('')}${path('M-70 40H70','#8caba2',2)}`:`${roverIcon(-30,0,'#a2dbcc')}${path('M25 0H80M63-17l17 17-17 17','#d8bf90',3)}`}</g><text x="600" y="585" text-anchor="middle" fill="#cfdfd7">${labels[p]}</text></svg>`;
}
