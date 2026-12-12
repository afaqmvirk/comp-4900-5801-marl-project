// Deterministic review export: dense sampling for moving 3D shots, sparse
// sampling for held diagrams, and exact caption/recording-slot boundaries.
import {createRequire} from 'node:module';
import fs from 'node:fs/promises';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {chapters,pieces,totalDuration} from '../src/proposal-content.js';
import {cue} from '../src/proposal-timeline.js';
const require=createRequire('C:/Users/afaqv/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/package.json');
const finalNarration=pieces.every(p=>p.status==='EDITED');
const {chromium}=require('playwright'),out=path.resolve('../output/narrated-edit'),frames=path.join(out,finalNarration?'completed-export-frames':'captioned-export-frames');await fs.mkdir(frames,{recursive:true});
const samples=[];
for(const c of chapters){
 const times=new Set([0,c.duration-.005]);const beats=c.beats.map(b=>cue(c.id,b.fragment));
 for(const cap of c.captions){times.add(Math.max(0,cap.start-.04));times.add(Math.min(c.duration-.005,cap.end+.12));}
 for(const p of pieces.filter(p=>p.chapter===c.id))times.add(p.localStart);
 const denseTo=beats.length?beats[0]:c.duration;
 const motionRate=['motivation','question','setup'].includes(c.id)?24:12;
 if(c.scene!=='diagram')for(let t=0;t<denseTo;t+=1/motionRate)times.add(t);
 for(const b of beats)for(let t=b;t<Math.min(c.duration,b+1.2);t+=1/12)times.add(t);
 for(const t of [...times].sort((a,b)=>a-b))samples.push({time:c.start+t,chapter:c.id,file:path.join(frames,`${String(samples.length).padStart(6,'0')}.jpg`)});
}
const jobs=chapters.map(c=>samples.filter(s=>s.chapter===c.id)),errors=[];let completed=0,rendered=0;
const browser=await chromium.launch({headless:true,args:['--use-angle=d3d11','--enable-webgl']});
try{
 await Promise.all([0,1,2].map(async worker=>{
  const page=await browser.newPage({viewport:{width:1920,height:1080},deviceScaleFactor:1});page.on('pageerror',e=>errors.push(e.message));
  await page.goto('http://127.0.0.1:5173/prelim/?export=1');await page.waitForFunction(()=>window.renderFrame&&document.querySelector('#film').dataset.ready==='true');await page.evaluate(()=>document.fonts.ready);await page.evaluate(()=>Promise.all([...document.images].map(i=>i.decode().catch(()=>{}))));
  while(jobs.length){const job=jobs.shift();
   for(const s of job){await page.evaluate(t=>window.renderFrame(t),s.time);await page.screenshot({path:s.file,type:'jpeg',quality:88});rendered++;}
   console.log(`Rendered ${++completed}/${chapters.length}: ${job[0].chapter}; ${rendered}/${samples.length} frames`,); 
  }
  await page.close();
 }));
}finally{await browser.close();}
if(errors.length)throw Error(errors.join('\n'));
const concat=samples.map((s,i)=>`file '${s.file.replaceAll('\\','/')}'\nduration ${((samples[i+1]?.time??totalDuration)-s.time).toFixed(6)}`).join('\n')+`\nfile '${samples.at(-1).file.replaceAll('\\','/')}'\n`;
const list=path.join(frames,'frames.ffconcat');await fs.writeFile(list,concat);
const metadata=`;FFMETADATA1\ntitle=Lunar mapping - proposal presentation\ncomment=${finalNarration?'All three original recorded voices. Retakes and long pauses removed.':'Afaq recording slots are silent and visibly marked.'} Scripted illustrations, not research results.\n`+chapters.map(c=>`[CHAPTER]\nTIMEBASE=1/1000\nSTART=${Math.round(c.start*1000)}\nEND=${Math.round(c.end*1000)}\ntitle=${c.title.replace(/[=;#\\]/g,'')}`).join('\n');
const meta=path.join(out,'chapters.ffmeta');await fs.writeFile(meta,metadata);
const target=path.join(out,finalNarration?'lunar-mapping-final.mp4':'lunar-mapping-review.mp4');
console.log('Encoding 1080p MP4',target);
const args=['-hide_banner','-loglevel','warning','-y','-f','concat','-safe','0','-i',list,'-i',path.resolve('public/narration/edit-master.m4a'),'-i',meta,'-map','0:v','-map','1:a','-map_metadata','2','-map_chapters','2','-c:v','libx264','-preset','veryfast','-crf','21','-threads','6','-pix_fmt','yuv420p','-r','24','-fps_mode','cfr','-c:a','copy','-t',String(totalDuration),'-movflags','+faststart',target];
const process=spawn('ffmpeg',args,{stdio:['ignore','ignore','pipe']});let log='';process.stderr.on('data',b=>{log+=b.toString();if(log.length>10000)log=log.slice(-10000);});const [code]=await once(process,'exit');if(code!==0)throw Error(log);
await fs.writeFile(path.join(out,'export-report.json'),JSON.stringify({target,frames:samples.length,totalDuration,errors,captions:'visible and burned into video',frameSampling:'24 samples/sec for opening, question and setup; 12 samples/sec thereafter; exact caption boundaries; 24fps output'},null,2));console.log('Export complete',target);
