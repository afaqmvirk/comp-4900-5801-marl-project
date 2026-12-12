import './film.css';
import {chapters,pieces,totalDuration,chapterStart,formatTime} from './proposal-content.js';
import {LunarCinema} from './lunar-world.js';
import {ease} from './proposal-timeline.js';
import {memoryPanel,compactVisual} from './proposal-visuals.js';
import {optionalCue} from './proposal-timeline.js';
const base=import.meta.env.BASE_URL,exporting=new URLSearchParams(location.search).has('export');
document.querySelector('#app').innerHTML=`<main id="film" class="film" aria-label="Lunar mapping proposal review cut. Click or Space plays and pauses. Arrow keys seek; Shift plus arrows changes chapter.">
 <h1 class="sr-only">Difference-Reward MAPPO for Cooperative Lunar Mapping</h1>
 <div id="world" role="img" aria-label="Scripted lunar rule demonstration"></div>
 <div id="prologue"><img src="${base}images/cadre-rovers.jpg" alt="NASA CADRE flight hardware in a JPL clean room"/><img src="${base}images/apollo-terrain.jpg" alt="Apollo 17 lunar terrain"/></div>
 <div id="vignette" aria-hidden="true"></div><div id="graphic"></div><div id="map-display"></div><aside id="memory-sidebar" aria-label="Stored map records"></aside><div id="subject-labels" aria-hidden="true"></div>
 <div id="example-label"></div><div id="scene-callout"></div><div id="record-slot" aria-live="off"></div>
 <div id="captions" aria-label="Narration"><p id="caption-current"></p><div id="caption-upcoming" hidden><p></p><p></p></div></div>
 <button id="start-film">Play presentation<span>All three recorded voices · captions included</span></button>
 <p id="scene-summary" class="sr-only"></p>
 <audio id="narration" preload="auto" src="${base}narration/edit-master.m4a"></audio>
 </main>`;
const $=s=>document.querySelector(s),film=$('#film'),audio=$('#narration');
let world;try{world=new LunarCinema($('#world'));}catch(error){console.error(error);$('#world').innerHTML='<p class="fallback">WebGL is unavailable. Open the narration PDF for the complete script.</p>';}
let index=-1,clock=0,playing=false,captions=true,readAhead=false,started=exporting,previous=0;
const at=t=>{const i=chapters.findIndex(c=>t<c.end);return i<0?chapters.length-1:i;};
const hash=()=>{const [id,offset]=decodeURIComponent(location.hash.slice(1)).split('@'),c=chapters.find(c=>c.id===id)||chapters[0];return Math.min(c.end-.001,c.start+(+offset||0));};
clock=new URLSearchParams(location.search).has('t')?+new URLSearchParams(location.search).get('t'):hash();
function draw(){
 const i=at(clock),c=chapters[i],t=Math.max(0,clock-c.start),p=pieces.find(p=>clock>=p.start&&clock<p.end)||pieces.at(-1);
 if(i!==index){index=i;world?.setChapter(c,true);$('#scene-summary').textContent=`${c.title}. Source: proposal pages ${c.pages}.`;}
 film.classList.toggle('captions-off',!captions);film.classList.toggle('read-ahead',readAhead&&captions);
 const sidebarChapter=!!(c.memoryLayout||c.visualMode);film.classList.toggle('has-memory-sidebar',sidebarChapter);world?.resize();
 const info=world?.render(t,1);if(info)info.story=world.story;
 const photo=c.scene==='motivation',photoFade=photo?ease(t,optionalCue(c.id,'But finding something',16),optionalCue(c.id,'But finding something',16)+1.2):1;
 $('#prologue').style.visibility=photo&&photoFade<1?'visible':'hidden';$('#prologue').style.opacity=1-photoFade;
 [...$('#prologue').children].forEach((img,j)=>{img.style.opacity=j===0?1-ease(t,12,14):ease(t,12,14);img.style.transform=`scale(${1.03+t*.003})`;});
 const compact=info?compactVisual(info,c,t):'',panel=compact||(info?memoryPanel(info,c,t):'');
 if($('#memory-sidebar').innerHTML!==panel)$('#memory-sidebar').innerHTML=panel;
 $('#memory-sidebar').hidden=!panel;$('#graphic').style.opacity=0;$('#map-display').hidden=true;film.classList.remove('research-on','diagram-on','map-side');
 $('#example-label').textContent=!photo||photoFade>=1?`Illustrative ${world?.map.width} × ${world?.map.height} close-up`:'';
 let callout='',calloutAt=0;for(const item of c.callouts||[]){const at=optionalCue(c.id,item.fragment,Infinity);if(t>=at){callout=item.text;calloutAt=at;}}
 $('#scene-callout').textContent=callout;$('#scene-callout').style.opacity=t<calloutAt+5?1-ease(t,calloutAt+4,calloutAt+5):0;
 if(info){
  const w=$('#world').clientWidth,h=$('#world').clientHeight,entities=world.rovers.map((r,j)=>({root:r.root,label:`R${j+1}`,colour:['#e5c18f','#87cfc8','#bdafe4'][j]}));entities.push({root:world.lander,label:'Lander',colour:'#e5c18f'});
  const labels=entities.filter(e=>e.root.visible).map(e=>{const p=e.root.position.clone();p.y+=1.05;p.project(world.camera);const x=(p.x*.5+.5)*w,y=(-p.y*.5+.5)*h-15;return x>25&&x<w-25&&y>35&&y<h-25?`<text x="${x}" y="${y}" fill="${e.colour}">${e.label}</text>`:'';}).join('');
  $('#subject-labels').innerHTML=!photo||photoFade>=1?`<svg viewBox="0 0 ${w} ${h}">${labels}</svg>`:'';
 }
 $('#record-slot').hidden=p.source!=='Afaq'||p.status!=='RECORD';$('#record-slot').textContent=`Afaq · record ${p.id}`;
 const cue=c.captions.find(x=>t>=x.start-.04&&t<x.end+.12),next=c.captions.filter(x=>x.start>t).slice(0,2);
 $('#captions').hidden=!captions;$('#caption-current').textContent=cue?.text||'';$('#caption-upcoming').hidden=!readAhead;
 [...$('#caption-upcoming').children].forEach((el,j)=>el.textContent=next[j]?.text||'');
 $('#start-film').hidden=started;film.dataset.scene=c.id;film.dataset.time=clock.toFixed(3);film.dataset.localTime=t.toFixed(3);film.dataset.playing=String(playing);film.dataset.slot=p.id;film.dataset.ready='true';
}
function seek(t,update=true){clock=Math.max(0,Math.min(totalDuration,t));audio.currentTime=Math.min(clock,audio.duration||totalDuration);if(update){const c=chapters[at(clock)];history.replaceState(null,'',`${location.pathname}${location.search}#${c.id}@${Math.floor(clock-c.start)}`);}draw();}
async function toggle(){started=true;if(clock>=totalDuration)seek(0);if(playing){audio.pause();playing=false;}else{audio.currentTime=clock;try{await audio.play();playing=true;}catch(error){console.error('Audio playback failed',error);playing=false;started=false;$('#start-film').firstChild.textContent='Retry audio playback';}}draw();}
function fullscreen(){(document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen?.())?.catch(()=>{});}
document.addEventListener('keydown',e=>{if(e.ctrlKey||e.metaKey||e.altKey)return;
 if(e.code==='Space'){e.preventDefault();toggle();}
 if(e.key==='ArrowRight'){e.preventDefault();seek(e.shiftKey?chapters[Math.min(chapters.length-1,index+1)].start:clock+5);}
 if(e.key==='ArrowLeft'){e.preventDefault();seek(e.shiftKey?chapters[Math.max(0,index-1)].start:clock-5);}
 if(e.key==='Home')seek(0);if(e.key==='End')seek(chapters.at(-1).start);
 if(e.key.toLowerCase()==='c'){captions=!captions;draw();}if(e.key.toLowerCase()==='a'){readAhead=!readAhead;draw();}
 if(e.key.toLowerCase()==='f')fullscreen();if(e.key.toLowerCase()==='n'){const next=world?.story.events.find(e=>e.at>clock-chapters[index].start+.1);seek(next?chapters[index].start+next.at:chapters[Math.min(index+1,chapters.length-1)].start);}
});
film.addEventListener('click',()=>toggle());film.addEventListener('dblclick',fullscreen);
window.addEventListener('hashchange',()=>seek(hash(),false));window.addEventListener('resize',()=>{world?.resize();draw();});
audio.addEventListener('ended',()=>{playing=false;clock=totalDuration;draw();});
// The actual media clock drives every frame. Hidden-tab throttling cannot let
// narration run ahead of the visual clock, and a seek moves both together.
function tick(now){requestAnimationFrame(tick);if(now-previous<32)return;previous=now;if(playing){clock=Math.min(totalDuration,audio.currentTime);draw();}}
window.renderFrame=t=>{playing=false;audio.pause();started=true;clock=Math.max(0,Math.min(totalDuration,t));draw();return {time:clock,chapter:chapters[index].id,slot:film.dataset.slot};};
window.proposalFilm={chapters,pieces,totalDuration,seek,toggle,get playing(){return playing;},get time(){return clock;}};
draw();requestAnimationFrame(tick);
