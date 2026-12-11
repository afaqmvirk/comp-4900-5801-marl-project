import {createRequire} from 'node:module';
import fs from 'node:fs/promises';
import {fileURLToPath} from 'node:url';

const require=createRequire('C:/Users/afaqv/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/package.json');
const {chromium}=require('playwright');
const args=process.argv.slice(2);
const url=args.find(arg=>!arg.startsWith('--'))||'https://5801.afaq.mov/prelim-video';
const baseline=args.includes('--baseline');
const skipDrop=args.includes('--skip-drop');
const outputDir=new URL('./',import.meta.url);
await fs.mkdir(outputDir,{recursive:true});
const browser=await chromium.launch({headless:true,args:['--autoplay-policy=no-user-gesture-required']});
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const report={url,createdAt:new Date().toISOString(),baseline,scenarios:[],failures:[]};

async function bandwidth(cdp,kbps){
  await cdp.send('Network.emulateNetworkConditions',{offline:false,latency:80,downloadThroughput:kbps*1000/8,uploadThroughput:1000*1000/8,connectionType:'cellular4g'});
}
async function instrument(context){
  await context.addInitScript(()=>{
    window.__streamingAudit={events:[],hlsErrors:[],levelChanges:[],phase:'loading',startedAt:performance.now()};
    const recordVideo=video=>{
      if(video.__streamingAuditAttached)return;
      video.__streamingAuditAttached=true;
      for(const type of ['loadedmetadata','canplay','play','playing','waiting','stalled','seeking','seeked','pause','error','ended'])video.addEventListener(type,()=>{
        const audit=window.__streamingAudit;
        audit.events.push({type,wallMs:performance.now(),phase:audit.phase,time:video.currentTime,readyState:video.readyState,error:video.error?{code:video.error.code,message:video.error.message}:null});
      });
    };
    new MutationObserver(()=>document.querySelectorAll('video').forEach(recordVideo)).observe(document,{childList:true,subtree:true});
    document.querySelectorAll('video').forEach(recordVideo);
  });
}
async function snapshot(page){
  return page.evaluate(()=>{
    const video=document.querySelector('video'),hls=window.prelimHls;
    if(hls&&!hls.__streamingAuditAttached){
      hls.__streamingAuditAttached=true;
      hls.on('hlsError',(_,data)=>window.__streamingAudit.hlsErrors.push({wallMs:performance.now(),fatal:data.fatal,type:data.type,details:data.details,message:data.error?.message||null}));
      hls.on('hlsLevelSwitched',(_,data)=>window.__streamingAudit.levelChanges.push({wallMs:performance.now(),level:data.level}));
    }
    if(!video)return null;
    const ranges=Array.from({length:video.buffered.length},(_,i)=>[video.buffered.start(i),video.buffered.end(i)]);
    const currentRange=ranges.find(([start,end])=>start<=video.currentTime+.05&&end>=video.currentTime);
    return {wallMs:performance.now(),phase:window.__streamingAudit.phase,time:video.currentTime,duration:video.duration,width:video.videoWidth,height:video.videoHeight,readyState:video.readyState,paused:video.paused,seeking:video.seeking,controls:video.controls,bufferAhead:currentRange?currentRange[1]-video.currentTime:0,buffered:ranges,error:video.error?{code:video.error.code,message:video.error.message}:null,hls:hls?{currentLevel:hls.currentLevel,nextAutoLevel:hls.nextAutoLevel,autoLevelEnabled:hls.autoLevelEnabled,bandwidthEstimate:hls.bandwidthEstimate,levels:hls.levels.map((level,index)=>({index,bitrate:level.bitrate,width:level.width,height:level.height}))}:null};
  });
}
async function phase(page,name){await page.evaluate(name=>window.__streamingAudit.phase=name,name);}
async function sampleFor(page,result,seconds,condition){
  const deadline=Date.now()+seconds*1000;
  while(Date.now()<deadline){
    const sample=await snapshot(page);result.samples.push(sample);
    if(condition?.(sample))return sample;
    await sleep(500);
  }
  return result.samples.at(-1);
}
async function seek(page,result,time,label){
  await phase(page,label);
  const started=Date.now();
  await page.locator('video').evaluate((video,time)=>{video.currentTime=time;},time);
  await page.waitForFunction(time=>{const video=document.querySelector('video');return video&&!video.seeking&&video.readyState>=3&&Math.abs(video.currentTime-time)<2;},time,{timeout:25000});
  result.seeks.push({target:time,elapsedMs:Date.now()-started,snapshot:await snapshot(page)});
}
function check(result,condition,message){if(!condition)result.failures.push(message);}
function summarizeWaiting(audit,phaseNames){
  const intervals=[];let started=null;
  for(const event of audit.events){
    if(event.type==='waiting'&&phaseNames.includes(event.phase)&&started===null)started=event;
    if(started&&['playing','pause','seeking','error','ended'].includes(event.type)){
      intervals.push({phase:started.phase,startMs:started.wallMs,endMs:event.wallMs,durationMs:event.wallMs-started.wallMs,atTime:started.time});started=null;
    }
  }
  if(started)intervals.push({phase:started.phase,startMs:started.wallMs,endMs:audit.finishedAt,durationMs:audit.finishedAt-started.wallMs,atTime:started.time});
  return {count:intervals.length,totalMs:intervals.reduce((sum,item)=>sum+item.durationMs,0),longestMs:Math.max(0,...intervals.map(item=>item.durationMs)),intervals};
}

async function scenario(name,initialKbps,run){
  const result={name,network:{initialKbps,latencyMs:80,cacheDisabled:true},samples:[],seeks:[],responses:[],requestFailures:[],javascriptErrors:[],failures:[]};
  report.scenarios.push(result);
  const context=await browser.newContext({viewport:{width:1920,height:1080}});
  await instrument(context);
  const page=await context.newPage();
  const cdp=await context.newCDPSession(page);
  await cdp.send('Network.enable');await cdp.send('Network.setCacheDisabled',{cacheDisabled:true});await bandwidth(cdp,initialKbps);
  page.on('pageerror',error=>result.javascriptErrors.push(error.message));
  const isMedia=url=>/\.(?:m3u8|ts|m4s|mp4)(?:[?#]|$)/i.test(url);
  page.on('response',response=>{if(isMedia(response.url()))result.responses.push({url:response.url(),status:response.status(),contentRange:response.headers()['content-range']||null});});
  page.on('requestfailed',request=>{if(isMedia(request.url()))result.requestFailures.push({url:request.url(),error:request.failure()?.errorText});});
  try{
    const navigationStart=Date.now();
    const response=await page.goto(url,{waitUntil:'domcontentloaded',timeout:45000});result.pageStatus=response.status();
    await page.waitForFunction(()=>document.querySelector('video')?.readyState>=1,null,{timeout:45000});
    result.metadataMs=Date.now()-navigationStart;result.initial=await snapshot(page);
    check(result,result.pageStatus===200,'Player page did not return HTTP 200');
    check(result,Math.abs(result.initial.duration-463.166667)<.2,'Unexpected video duration');
    check(result,result.initial.controls,'Native video controls are missing');
    if(!baseline)check(result,!!result.initial.hls,'window.prelimHls is missing; Chromium adaptive playback could not be audited');
    await phase(page,'startup');
    const playStart=Date.now();
    await page.locator('video').evaluate(video=>{video.muted=true;void video.play();});
    await page.waitForFunction(()=>document.querySelector('video')?.currentTime>=.25,null,{timeout:30000});
    result.startupMs=Date.now()-playStart;
    await run(page,cdp,result);
    await page.locator('video').evaluate(video=>video.pause());
    result.final=await snapshot(page);
    result.audit=await page.evaluate(()=>({...window.__streamingAudit,finishedAt:performance.now()}));
    result.waiting=summarizeWaiting(result.audit,['steady-2Mbps','high-bandwidth','bandwidth-drop']);
    check(result,!result.javascriptErrors.length,'JavaScript errors occurred');
    check(result,!result.final.error,'Video reported a media error');
    check(result,!result.audit.hlsErrors.some(error=>error.fatal),'Fatal HLS errors occurred');
    check(result,!result.responses.some(response=>response.status>=400),'A media request returned an HTTP error');
    if(!baseline){
      check(result,result.responses.some(response=>response.status===206&&/\.ts(?:[?#]|$)/i.test(response.url)),'No HTTP 206 byte range HLS segment response was observed');
      check(result,result.startupMs<8000,`Playback startup exceeded 8 seconds (${result.startupMs} ms)`);
    }
  }catch(error){result.failures.push(error.stack||String(error));}
  finally{
    await page.screenshot({path:fileURLToPath(new URL(`${baseline?'baseline-':''}${name}.jpg`,outputDir)),type:'jpeg',quality:90}).catch(()=>{});
    report.failures.push(...result.failures.map(failure=>`${name}: ${failure}`));
    await context.close();
    await fs.writeFile(new URL(baseline?'baseline-review.json':'streaming-review.json',outputDir),JSON.stringify(report,null,2));
    console.log(JSON.stringify({scenario:name,startupMs:result.startupMs,metadataMs:result.metadataMs,waiting:result.waiting,finalTime:result.final?.time,failures:result.failures}));
  }
}

try{
  await scenario('steady-2Mbps',2000,async(page,cdp,result)=>{
    await phase(page,'steady-2Mbps');
    const initial=await snapshot(page),target=initial.time+(baseline?12:20);
    const last=await sampleFor(page,result,baseline?18:30,sample=>sample.time>=target);
    result.playbackAdvanced=last.time-initial.time;
    if(!baseline){
      check(result,result.playbackAdvanced>=20,'Playback did not advance 20 seconds within 30 seconds');
      await seek(page,result,145,'caption-seek');
      await page.screenshot({path:fileURLToPath(new URL('caption-145s.jpg',outputDir)),type:'jpeg',quality:95});
      await seek(page,result,300,'seek-300');
      await phase(page,'after-seek');
      const after=await sampleFor(page,result,8,sample=>sample.time>=303);
      check(result,after.time>=303,'Playback did not resume after seeking to 300 seconds');
    }
  });
  if(!baseline&&!skipDrop)await scenario('adaptive-drop',8000,async(page,cdp,result)=>{
    await phase(page,'high-bandwidth');
    // Keep automatic ABR active. Allow it to climb, but do not force a fixed level.
    const high=await sampleFor(page,result,35,sample=>sample.time>=8&&sample.hls?.currentLevel===sample.hls?.levels.length-1);
    result.beforeDrop=high;
    check(result,high.hls?.currentLevel>=1,'ABR never reached a quality above its lowest rendition before the bandwidth drop');
    await bandwidth(cdp,800);await phase(page,'bandwidth-drop');
    const dropStart=Date.now(),dropTime=high.time;
    const low=await sampleFor(page,result,90,sample=>sample.hls?.currentLevel===0&&sample.time>=dropTime+8);
    result.drop={kbps:800,wallMs:Date.now()-dropStart,playbackAdvanced:low.time-dropTime,final:low};
    check(result,low.hls?.currentLevel===0,'ABR did not reach the lowest rendition after the 800 kbps drop');
    check(result,result.drop.playbackAdvanced>=8,'Video did not continue playing through the network change');
  });
  for(const result of report.scenarios){
    if(!baseline&&result.waiting){
      const allowed=result.name==='adaptive-drop'?8000:3000;
      check(result,result.waiting.longestMs<allowed,`A playback stall exceeded ${allowed/1000} seconds`);
    }
  }
  report.failures=report.scenarios.flatMap(result=>result.failures.map(failure=>`${result.name}: ${failure}`));
  await fs.writeFile(new URL(baseline?'baseline-review.json':'streaming-review.json',outputDir),JSON.stringify(report,null,2));
  console.log(JSON.stringify({url,baseline,passed:!report.failures.length,failures:report.failures,report:fileURLToPath(new URL(baseline?'baseline-review.json':'streaming-review.json',outputDir))},null,2));
  if(report.failures.length)process.exitCode=1;
}finally{await browser.close();}
