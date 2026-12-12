"""Lossless edit intermediates, then one master; voice audio is never sped up."""
import json,subprocess,shutil,csv
from pathlib import Path
root=Path(__file__).resolve().parents[1];out=root.parent/'output/narrated-edit';work=out/'audio-pieces';work.mkdir(parents=True,exist_ok=True)
data=json.loads((root/'src/proposal-edit.json').read_text(encoding='utf-8'))
def run(args):subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y',*args],check=True)
for p in data['pieces']:
 dest=work/(p['id']+'.wav')
 if p['status']=='RECORD':run(['-f','lavfi','-i','anullsrc=r=48000:cl=stereo','-t',str(p['duration']),'-c:a','pcm_s16le',str(dest)])
 else:
  source=data['sources'][p['source']]['file'];spans=p.get('audioSpans',[{'in':p['in'],'out':p['out']}]);base=min(s['in'] for s in spans);end=max(s['out'] for s in spans)
  # Remove only measured silence. Each retained span plays at natural speed;
  # tiny fades inside the quiet edges prevent a click at the joins.
  graph=[]
  if len(spans)>1:graph.append('[0:a]asplit='+str(len(spans))+''.join(f'[raw{i}]' for i in range(len(spans))))
  for i,s in enumerate(spans):
   length=s['out']-s['in'];inp=f'[raw{i}]' if len(spans)>1 else '[0:a]'
   graph.append(f'{inp}atrim=start={s["in"]-base:.9f}:end={s["out"]-base:.9f},asetpts=PTS-STARTPTS,afade=t=in:d=0.005,afade=t=out:st={max(0,length-.005):.9f}:d=0.005[s{i}]')
  if len(spans)>1:graph.append(''.join(f'[s{i}]' for i in range(len(spans)))+f'concat=n={len(spans)}:v=0:a=1[joined]')
  joined='[joined]' if len(spans)>1 else '[s0]'
  graph.append(joined+f'highpass=f=70,lowpass=f=14000,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000,adelay=90|90,apad,atrim=end_sample={round(p["duration"]*48000)},asetpts=PTS-STARTPTS[out]')
  run(['-ss',f'{base:.9f}','-t',f'{end-base:.9f}','-i',source,'-vn','-filter_complex',';'.join(graph),'-map','[out]','-ar','48000','-ac','2','-c:a','pcm_s16le',str(dest)])
 print(p['id'],p['status'],flush=True)
concat=work/'concat.txt';concat.write_text('\n'.join("file '"+str((work/(p['id']+'.wav')).resolve()).replace('\\','/')+"'" for p in data['pieces']),encoding='utf-8')
public=root/'public/narration';public.mkdir(parents=True,exist_ok=True)
run(['-f','concat','-safe','0','-i',str(concat),'-c:a','aac','-b:a','192k','-movflags','+faststart',str(public/'edit-master.m4a')])
shutil.copy2(public/'edit-master.m4a',out/'review-audio.m4a')
with (out/'edit-decision-list.csv').open('w',encoding='utf-8-sig',newline='') as f:
 fields=['id','chapter','source','status','in','out','start','end','duration','text'];writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(data['pieces'])
print('Master:',public/'edit-master.m4a',flush=True)
