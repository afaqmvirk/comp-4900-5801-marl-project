import {createRequire} from 'node:module';
import fs from 'node:fs/promises';
import path from 'node:path';
import {cue} from '../src/proposal-timeline.js';
import {storyboard} from '../src/proposal-storyboard.js';
const require=createRequire('C:/Users/afaqv/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/package.json');
const {chromium}=require('playwright'),sharp=require('sharp');
const out=path.resolve('../output/narrated-edit/qa');await fs.mkdir(out,{recursive:true});
const browser=await chromium.launch({headless:true,args:['--use-angle=d3d11','--enable-webgl','--autoplay-policy=no-user-gesture-required']});
const page=await browser.newPage({viewport:{width:1920,height:1080},deviceScaleFactor:1});const errors=[];
page.on('pageerror',e=>errors.push(e.message));
await page.goto('http://127.0.0.1:5173/prelim/?export=1');await page.waitForFunction(()=>window.proposalFilm&&document.querySelector('#film').dataset.ready==='true');await page.evaluate(()=>document.fonts.ready);
const data=await page.evaluate(()=>({chapters:window.proposalFilm.chapters,pieces:window.proposalFilm.pieces,totalDuration:window.proposalFilm.totalDuration}));
const shots=[],layoutIssues=[];
for(const c of data.chapters){
 const offsets=new Set([Math.min(6,c.duration*.2),c.duration*.65]);
 for(const s of c.shots||[])offsets.add(Math.min(c.duration-.01,cue(c.id,s.fragment)+2));
 for(const e of storyboard(c.id).events)offsets.add(Math.min(c.duration-.01,e.at+e.length+.08));
 const times=[...offsets].sort((a,b)=>a-b).map(t=>c.start+t);
 for(const [j,t]of times.entries()){
  await page.evaluate(t=>window.renderFrame(t),t);
  const issues=await page.evaluate(()=>{
   const caption=document.querySelector('#captions'),sidebar=document.querySelector('#memory-sidebar'),problems=[];
   if(caption.hidden)problems.push('Default captions hidden');
   if(caption.getBoundingClientRect().bottom>innerHeight+1)problems.push('Caption outside frame');
   if(!sidebar.hidden){const edge=sidebar.getBoundingClientRect().bottom;for(const el of sidebar.querySelectorAll('.proposal-memory-card'))if(el.getBoundingClientRect().bottom>edge+2)problems.push('Memory card clipped');}
   return problems;
  });
  layoutIssues.push(...issues.map(issue=>({chapter:c.id,time:t,issue})));
  const file=path.join(out,`${String(data.chapters.indexOf(c)+1).padStart(2,'0')}-${c.id}-${j}.jpg`);
  await page.screenshot({path:file,type:'jpeg',quality:82});shots.push(file);
 }
}
const sheets=[];
for(let i=0;i<shots.length;i+=12){
 const subset=shots.slice(i,i+12),canvas=sharp({create:{width:1440,height:810,channels:3,background:'#030406'}});
 const comp=await Promise.all(subset.map(async(file,j)=>({input:await sharp(file).resize(360,203).toBuffer(),left:j%4*360,top:Math.floor(j/4)*270})));
 const file=path.join(out,`contact-${i/12+1}.jpg`);await canvas.composite(comp).jpeg({quality:87}).toFile(file);sheets.push(file);
}
await page.evaluate(()=>{window.proposalFilm.seek(7);return window.proposalFilm.toggle();});await page.waitForTimeout(900);
const sync=await page.evaluate(()=>({mediaTime:document.querySelector('audio').currentTime,visualTime:window.proposalFilm.time,paused:document.querySelector('audio').paused,duration:document.querySelector('audio').duration}));
await fs.writeFile(path.join(out,'browser-review.json'),JSON.stringify({errors,layoutIssues,sync,shots,sheets},null,2));
console.log(JSON.stringify({errors,layoutIssues,sync,sheets},null,2));await browser.close();if(errors.length||layoutIssues.length||sync.paused||Math.abs(sync.mediaTime-sync.visualTime)>.25)process.exitCode=1;
