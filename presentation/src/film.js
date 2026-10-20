import './film.css';
import { chapters, totalDuration, chapterStart } from './content.js';
import { LunarCinema } from './lunar-world.js';
import { ramp } from './lunar-assets.js';
import { photos, memorySVG, trainingSVG, chartSVG, comparisonSVG, riskSVG } from './overlays.js';
import { captionCues, captionWindow } from './captions.js';
import { fastSeek, advanceSeek, sceneTime, playbackTime } from './playback.js';
import { sketchAnnotations } from './annotations.js';
import { cue, ease, visualState } from './timeline.js';
import { packetSVG, relaySVG } from './communication.js';

const base=import.meta.env.BASE_URL;
document.querySelector('#app').innerHTML=`<main id="film" class="film" aria-label="Cooperative lunar mapping film. Space pauses; arrow keys seek; Shift and arrows change chapters.">
  <h1 class="sr-only">Cooperative lunar mapping</h1>
  <div id="world" role="img" aria-label="Animated lunar rover demonstration"></div>
  <div id="prologue">${photos.map(p=>`<img src="${base}images/${p.file}" alt="${p.alt}" draggable="false"/>`).join('')}</div>
  <img id="dissolve" alt="" aria-hidden="true"/>
  <div id="vignette" aria-hidden="true"></div>
  <div id="graphic" aria-hidden="true"></div>
  <div id="memory" aria-label="Map memory"></div>
  <div id="communication" aria-label="Packet and relay demonstration"></div>
  <div id="identities" aria-hidden="true"></div>
  <div id="glyph" aria-hidden="true"></div>
  <div id="credit" aria-hidden="true">+1</div>
  <div id="annotations" aria-hidden="true"></div>
  <div id="captions" aria-label="Narration" aria-live="off">
    <p id="caption-current" aria-label="Current line"></p>
    <div id="caption-upcoming" aria-label="Upcoming lines" hidden><p></p><p></p></div>
  </div>
  <p id="scene-summary" class="sr-only" aria-live="off"></p>
</main>`;
const $=s=>document.querySelector(s),film=$('#film');
const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
let playing=!reduced,index=-1,clock=0,previous=performance.now(),lastFrame=0,transition=null,seekMotion=null,world,captionsVisible=true,readAhead=false;
const captions=chapters.flatMap((c,i)=>captionCues(c.script,c.duration).map(cue=>({...cue,start:cue.start+chapterStart(i),end:cue.end+chapterStart(i)})));
const aliases={mission:'motivation',terrain:'surface',start:'rovers',knowledge:'private-map','step-order':'relay',coverage:'reward',learning:'training',testing:'evaluation'};
function parseHash(){const [raw,offset]=decodeURIComponent(location.hash.slice(1)).split('@');const id=aliases[raw]||raw;const i=Math.max(0,chapters.findIndex(c=>c.id===id));return {i,time:chapterStart(i)+Math.min(chapters[i].duration-.01,Math.max(0,Number(offset)||0))};}
const initial=parseHash();clock=initial.time;
try{world=new LunarCinema($('#world'));}catch(error){console.error(error);$('#world').innerHTML=`<p class="fallback">This animation needs WebGL. <a href="${base}narration.pdf">Open the narration and speaking notes.</a></p>`;}

function showChapter(i,instant=false,quick=false){
  if(i===index)return;
  transition=!instant&&index>=0&&!reduced?{elapsed:0,duration:quick?.52:1.7,hasFrame:false}:null;
  if(transition&&world){
    const photo=[...$('#prologue').children].sort((a,b)=>Number(b.style.opacity)-Number(a.style.opacity))[0];
    const photograph=getComputedStyle($('#prologue')).visibility==='visible'&&Number($('#prologue').style.opacity)>.5;
    if(photograph){$('#dissolve').src=photo.src;$('#dissolve').style.objectPosition=photo.style.objectPosition;$('#dissolve').style.transform=photo.style.transform;}
    else{world.renderer.render(world.scene,world.camera);$('#dissolve').src=world.renderer.domElement.toDataURL('image/jpeg',.88);$('#dissolve').style.objectPosition='50% 50%';$('#dissolve').style.transform='none';}
    transition.hasFrame=true;
  }
  index=i;world?.setChapter({...chapters[i],duration:chapters[i].sceneDuration??chapters[i].duration},instant);film.dataset.scene=chapters[i].id;
  $('#scene-summary').textContent=`${chapters[i].title}. ${chapters[i].points.join(' ')}`;
  $('#world').setAttribute('aria-label',`${chapters[i].title}: ${chapters[i].cue}`);
}
function currentChapter(time=clock){const i=chapters.findIndex((c,i)=>time<chapterStart(i)+c.duration);return i<0?chapters.length-1:i;}
function seek(time){
  const target=Math.max(0,Math.min(totalDuration,time)),i=currentChapter(target);
  if(i===index&&!reduced){seekMotion=fastSeek(clock,target);}
  else{seekMotion=null;clock=target;showChapter(i,reduced,true);}
  history.replaceState(null,'',`${location.pathname}${location.search}#${chapters[i].id}@${Math.round(target-chapterStart(i))}`);previous=performance.now();draw();
}
const seekTarget=()=>seekMotion?.to??clock;
function go(i){seek(chapterStart(Math.max(0,Math.min(chapters.length-1,i))));}
function project(position){const p=position.clone().project(world.camera);return {left:(p.x*.5+.5)*100,top:(-p.y*.5+.5)*$('#world').clientHeight/film.clientHeight*100};}
function positionElement(el,pos,dy=0){const p=project(pos);el.style.left=`${p.left}%`;el.style.top=`${p.top+dy}%`;}
function card(map,known,label,colour,active){return `<div class="map-card"><span>${label}</span>${memorySVG(map,known,colour,active)}</div>`;}
const markupCache=new WeakMap();
function putMarkup(element,html){if(markupCache.get(element)!==html){element.innerHTML=html;markupCache.set(element,html);}}
function actionGlyph(action){
  const d=action==='left'?'M30 47V25Q30 12 17 12H9m0 0 9-8m-9 8 9 8':action==='right'?'M18 47V25Q18 12 31 12h8m0 0-9-8m9 8-9 8':action==='forward'?'M24 46V8m0 0L11 21M24 8l13 13':action?.startsWith('send:')?'M6 26h35m-12-12 12 12-12 12M8 8h9v9H8zM8 36h9v9H8z':'M17 12v29m14-29v29';
  return `<svg viewBox="0 0 48 54"><path d="${d}" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}

function draw(){
  const c=chapters[index],localTime=Math.max(0,clock-chapterStart(index)),t=sceneTime(c,localTime);film.dataset.time=clock.toFixed(2);film.dataset.localTime=localTime.toFixed(2);film.dataset.sceneTime=t.toFixed(2);film.dataset.playing=String(playing);
  const transitionProgress=transition?ramp(transition.elapsed,0,transition.duration):1;
  film.dataset.seeking=String(!!seekMotion||!!transition);film.dataset.transition=transitionProgress.toFixed(3);
  const caption=captionWindow(captions,clock),lines=[$('#caption-current'),...$('#caption-upcoming').children];
  [caption.current,...caption.upcoming].forEach((text,i)=>{if(lines[i].textContent!==text)lines[i].textContent=text;});
  for(let i=caption.upcoming.length+1;i<lines.length;i++)lines[i].textContent='';
  $('#captions').hidden=!captionsVisible;$('#captions').style.opacity=transitionProgress;$('#caption-upcoming').hidden=!readAhead;
  const layoutChanged=film.classList.contains('captions-off')===captionsVisible||film.classList.contains('read-ahead')!==(readAhead&&captionsVisible);
  film.classList.toggle('captions-off',!captionsVisible);film.classList.toggle('read-ahead',readAhead&&captionsVisible);
  if(layoutChanged)world?.resize();
  const prologue=c.id==='motivation'||(c.id==='question'&&t<2.5);
  $('#prologue').style.opacity=(c.id==='motivation'?1:c.id==='question'?1-ramp(t,0,2.5):0)*transitionProgress;
  $('#prologue').style.visibility=prologue?'visible':'hidden';
  const photoTime=c.id==='motivation'?t:54.99;
  [...$('#prologue').children].forEach((img,i)=>{
    const p=photos[i],local=Math.max(0,Math.min(1,(photoTime-p.from)/(p.to-p.from)));
    img.style.opacity=photoTime>=p.from?i===photos.length-1?1:ramp(photoTime,p.from,p.from+2)*(1-ramp(photoTime,p.to-2,p.to)):0;
    if(i===0&&photoTime<2)img.style.opacity=1;
    const zoom=reduced?1:1.04+local*.11;
    img.style.transform=`scale(${zoom}) translate(${(i%2?1:-1)*local*1.8}%,${local*-.8}%)`;
    img.style.objectPosition=i===1?'50% 64%':i===3?'75% 75%':'50% 50%';
  });
  $('#dissolve').style.opacity=transition?.hasFrame?1-transitionProgress:0;
  if(!world)return;
  const info=world.render(t,transitionProgress),name=c.id,{map,shown,active,fraction}=info,beats=visualState(name,t);
  info.story=world.story;
  const memory=$('#memory'),graphic=$('#graphic'),glyph=$('#glyph'),credit=$('#credit');
  memory.style.opacity=0;memory.style.left='';memory.style.top='';memory.className='';graphic.style.opacity=0;glyph.style.opacity=0;credit.style.opacity=0;
  film.classList.remove('diagram-on');
  if(['credit','lander'].includes(name)){
    const local=name==='credit'&&t<cue(name,'Now the rover sends'),target=0,known=local?shown.rovers[target].known:shown.lander;
    memory.className='projection';memory.style.opacity=ramp(t,name==='lander'?10:3,name==='lander'?13:6);
    putMarkup(memory,card(map,known,local?'R1':'Lander',local?'#edbb87':'#d9bf8f'));
  }
  if(name==='mission-memory'){
    memory.className='memory-full';memory.style.opacity=ramp(t,0,3);putMarkup(memory,card(map,shown.lander,'Lander memory','#d9bf8f'));
  }
  if(name==='private-map'&&t>cue(name,"Now let's compare")){
    const start=cue(name,"Now let's compare");memory.className='memory-three';memory.style.opacity=ramp(t,start,start+1);putMarkup(memory,shown.rovers.map((r,i)=>card(map,r.known,`R${i+1}`,['#e6b383','#83d5cb','#bcaee2'][i],r)).join(''));
  }
  if(name==='credit'){
    const record=shown.lander.get('4,2'),arrival=world.story.events[1].at+world.story.events[1].length;credit.style.opacity=record?1-ramp(t,arrival+2,arrival+4):0;positionElement(credit,world.lander.position,-12);
  }
  if(name==='actions'||name==='forward'||name==='turns'){
    glyph.style.opacity=active&&fraction<1?.9:0;positionElement(glyph,info.positions[0],-18);glyph.innerHTML=actionGlyph(active?.frame.actions[0]);
  }
  if(name==='peers'&&t>13){
    glyph.style.opacity=ramp(t,13,16);positionElement(glyph,info.positions[0],-16);glyph.innerHTML='<svg viewBox="0 0 48 48"><circle cx="24" cy="35" r="3" fill="currentColor"/><path d="M16 28q8-8 16 0M10 21q14-14 28 0M5 14q19-19 38 0" fill="none" stroke="currentColor" stroke-width="2"/></svg>';
  }
  const communication=$('#communication');
  putMarkup(communication,name==='packet'?packetSVG(info,t,{showAt:0,detailAt:cue(name,'Our protocol picks'),orderAt:cue(name,'It starts with the oldest'),duplicateAt:cue(name,'A duplicate'),historyAt:cue(name,'The sender keeps')}):name==='relay'?relaySVG(info,t):'');
  communication.style.opacity=transitionProgress;
  if(name==='reward'&&!beats.chart){memory.className='memory-full';memory.style.opacity=ramp(t,0,2);putMarkup(memory,card(map,shown.lander,'Lander','#d9bf8f'));}
  let graphicHTML='';let graphicOpacity=0;
  if(name==='reward'&&beats.chart){graphicHTML=chartSVG(t,'reward',beats);graphicOpacity=beats.chart;}
  if(name==='training'){graphicHTML=trainingSVG(t,beats);graphicOpacity=1;}
  if(name==='comparison'){graphicHTML=comparisonSVG(t,beats);graphicOpacity=ramp(t,0,2);}
  if(name==='risks'){graphicHTML=riskSVG(t,beats);graphicOpacity=ramp(t,0,2);}
  if(name==='evaluation'){
    if(beats.chart){graphicHTML=chartSVG(t,'evaluation',beats);graphicOpacity=1;}
    else if(beats.maps){const union=new Map();shown.rovers.forEach(r=>r.known.forEach((v,k)=>union.set(k,v)));memory.className='memory-two';memory.style.opacity=1;putMarkup(memory,card(map,union,'Known','#8bcfc4')+card(map,shown.lander,'Delivered','#dec18d'));}
  }
  if(graphicHTML){putMarkup(graphic,graphicHTML);graphic.style.opacity=graphicOpacity;film.classList.toggle('diagram-on',graphicOpacity>.05);}
  film.dataset.diagram=graphicOpacity>.05?name:beats.maps?'maps':'';
  for(const overlay of [memory,graphic,glyph,credit])overlay.style.opacity=Number(overlay.style.opacity)*transitionProgress;
  const annotations=$('#annotations'),memoryVisible=Number(memory.style.opacity)>.5;
  const memoryFull=memoryVisible&&memory.className!=='projection';
  const memoryRect=memoryFull?memory.querySelector('svg')?.getBoundingClientRect():null;
  putMarkup(annotations,graphicOpacity>.2||prologue||name==='packet'||name==='relay'?'':sketchAnnotations({world,info,name,time:t,paused:!playing,width:film.clientWidth,height:film.clientHeight,stageHeight:$('#world').clientHeight,memoryRect,memoryVisible:memoryFull}));
  annotations.style.opacity=transitionProgress;
  memory.setAttribute('aria-hidden',Number(memory.style.opacity)>.05?'false':'true');
  const identities=$('#identities'),identify=['question','relay','packet','actions','collisions','peers'].includes(name)&&graphicOpacity<.2;
  putMarkup(identities,identify?`<svg viewBox="0 0 ${film.clientWidth} ${film.clientHeight}">${info.positions.map((p,i)=>{
    if(!world.rovers[i].root.visible)return '';const q=project(p.clone().add({x:0,y:.8,z:0})),x=q.left*film.clientWidth/100,y=q.top*film.clientHeight/100-24;
    return x>30&&x<film.clientWidth-30&&y>30&&y<$('#world').clientHeight-20?`<text x="${x}" y="${y}" fill="${['#edbb87','#87cfc8','#bdafe4'][i]}" text-anchor="middle">R${i+1}</text>`:'';
  }).join('')}</svg>`:'');
  identities.style.opacity=transitionProgress;
  film.dataset.ready='true';
}

function toggle(){if(clock>=totalDuration)seek(0);playing=!playing;previous=performance.now();draw();}
function fullscreen(){(document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen?.())?.catch(()=>{});}
document.addEventListener('keydown',e=>{
  if(e.ctrlKey||e.metaKey||e.altKey||/INPUT|TEXTAREA/.test(e.target.tagName))return;
  if(e.code==='Space'){e.preventDefault();toggle();}
  if(e.key==='ArrowRight'){e.preventDefault();e.shiftKey?go(currentChapter(seekTarget())+1):seek(seekTarget()+5);}
  if(e.key==='ArrowLeft'){e.preventDefault();e.shiftKey?go(currentChapter(seekTarget())-1):seek(seekTarget()-5);}
  if(e.key==='Home'){e.preventDefault();go(0);}
  if(e.key==='End'){e.preventDefault();go(chapters.length-1);}
  if(e.key.toLowerCase()==='n'){
    const c=chapters[index],local=sceneTime(c,seekTarget()-chapterStart(index)),next=world?.story.events.find(e=>e.at>local+.1);next?seek(chapterStart(index)+playbackTime(c,next.at)):go(index+1);
  }
  if(e.key.toLowerCase()==='f')fullscreen();
  if(e.key.toLowerCase()==='c'){captionsVisible=!captionsVisible;draw();}
  if(e.key.toLowerCase()==='a'){readAhead=!readAhead;draw();}
});
film.addEventListener('click',()=>toggle());film.addEventListener('dblclick',fullscreen);
window.addEventListener('hashchange',()=>{const {time}=parseHash();seek(time);});
window.addEventListener('resize',()=>{world?.resize();draw();});
document.addEventListener('visibilitychange',()=>{previous=performance.now();});
showChapter(initial.i,true);draw();
function tick(now){
  requestAnimationFrame(tick);if(now-lastFrame<32)return;
  const delta=Math.min((now-previous)/1000,.18);lastFrame=now;previous=now;if(document.hidden)return;
  const moving=!!seekMotion||!!transition;
  if(seekMotion){const next=advanceSeek(seekMotion,delta);clock=next.time;if(next.done)seekMotion=null;}
  else if(playing){clock=Math.min(totalDuration,clock+delta);if(clock===totalDuration)playing=false;}
  if(transition){transition.elapsed=Math.min(transition.duration,transition.elapsed+delta);if(transition.elapsed>=transition.duration)transition=null;}
  const i=currentChapter();if(i!==index){showChapter(i,false);history.replaceState(null,'',`${location.pathname}${location.search}#${chapters[i].id}`);}
  if(playing||moving)draw();
}
requestAnimationFrame(tick);
