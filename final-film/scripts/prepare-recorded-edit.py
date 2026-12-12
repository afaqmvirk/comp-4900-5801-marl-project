"""Assemble the authorised recordings and new narration slots. No synthetic speech."""
import json, re, hashlib, subprocess, shutil
from pathlib import Path
from audio_editing import measured_silences,tighten_ranges,remap_time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT.parent/'output'/'narrated-edit'
SOURCES={
 'A':{'name':'Ian','file':r'C:\Users\afaqv\Downloads\2026-10-20 15-50-41 (1).mkv','transcript':ROOT.parent/'output/transcripts/2026-10-20-15-50-41.json'},
 'B':{'name':'Proposal recording','file':r'C:\Users\afaqv\Downloads\Proposal recording.mp4','transcript':OUT/'source/proposal-recording.json'},
}
afaq_config=ROOT/'scripts/afaq-takes.json'
afaq=json.loads(afaq_config.read_text(encoding='utf-8')) if afaq_config.exists() else None
if afaq:SOURCES['Afaq']={'name':'Afaq','file':afaq['source'],'transcript':Path(afaq['transcript'])}
for s in SOURCES.values():
 s['words']=[w for seg in json.loads(s['transcript'].read_text(encoding='utf-8'))['segments'] for w in seg['words']]

def take(source,start,end):return {'source':source,'in':start,'out':end}
def say(text):return {'source':'Afaq','text':text}
def beat(fragment,title,rows,kind='list',formula=''):return {'fragment':fragment,'title':title,'rows':rows,'kind':kind,'formula':formula}
chapters=[]
def chapter(id,title,scene,page,pieces,beats=(),note=''):
 chapters.append(dict(id=id,title=title,scene=scene,pages=page,pieces=pieces,beats=beats,note=note))

def quote(source,first,last):
 words=SOURCES[source]['words']
 norm=lambda s:re.sub(r'[^a-z0-9 ]','',s.lower().replace("'",'').replace('’',''))
 tokens=[norm(w['word']).strip() for w in words]
 def find(phrase,offset=0):
  parts=norm(phrase).split()
  for i in range(offset,len(tokens)-len(parts)+1):
   if tokens[i:i+len(parts)]==parts:return i,i+len(parts)-1
  raise ValueError('Missing source phrase: '+phrase)
 start,_=find(first);_,end=find(last,start)
 return take(source,max(0,words[start]['start']-.08),words[end]['end']+.10)

exec((ROOT/'scripts/rover-story.py').read_text(encoding='utf-8'))

def clean(text):
 text=text.replace(' Cadre',' CADRE').replace(' CATER',' CADRE').replace(' -','-').replace('5 %','5%')
 # The turn sentence was independently checked with small.en: rover is spoken.
 text=text.replace('rotates the by 90','rotates the rover by 90').replace('every score tile','every scored tile')
 return re.sub(r'\s+',' ',text).strip()
def captions(words):
 result=[];chunk=[]
 for word in words:
  chunk.append(word)
  if len(chunk)>=20 or re.search(r'[.!?]$',word['word']):
   result.append({'text':clean(' '.join(w['word'].strip() for w in chunk)),'start':chunk[0]['start'],'end':chunk[-1]['end']});chunk=[]
 if chunk:result.append({'text':clean(' '.join(w['word'].strip() for w in chunk)),'start':chunk[0]['start'],'end':chunk[-1]['end']})
 return result
silences={key:measured_silences(value['file'],OUT/'source') for key,value in SOURCES.items()}
clock=0;allpieces=[]
for c in chapters:
 local=0;words=[]
 for number,p in enumerate(c.pop('pieces'),1):
  p['id']=f"{c['id']}-{number:02}";p['chapter']=c['id'];p['localStart']=round(local,3);p['start']=round(clock+local,3)
  if p['source']=='Afaq' and not afaq:
   p['duration']=round(max(3,len(p['text'].split())/145*60+.7),3)
   parts=p['text'].split();w=[]
   for i,text in enumerate(parts):w.append({'word':text,'start':local+.25+i*(p['duration']-.6)/len(parts),'end':local+.25+(i+1)*(p['duration']-.6)/len(parts)})
   p['status']='RECORD';p['timing']='Estimated at 145 words/minute. Rebuild with the actual take before final mastering.'
  else:
   if p['source']=='Afaq':
    p['plannedText']=p['text'];selection=afaq['takes'][p['id']]
    ranges=selection['segments'];p['in']=ranges[0][0];p['out']=ranges[-1][1]
   else:ranges=[[p['in'],p['out']]]
   selected=[x for lo,hi in ranges for x in SOURCES[p['source']]['words'] if x['start']>=lo-.04 and x['end']<=hi+.04]
   p['sourceSegments']=ranges
   p['audioSpans'],p['pauseEdits']=tighten_ranges(ranges,silences[p['source']],selected)
   p['sourceDuration']=round(sum(hi-lo for lo,hi in ranges),6)
   p['pauseSecondsRemoved']=round(sum(x['removed'] for x in p['pauseEdits']),6)
   p['duration']=round(sum(x['out']-x['in'] for x in p['audioSpans'])+.18,6)
   p['text']=clean(' '.join(x['word'].strip() for x in selected))
   w=[dict(word=x['word'].strip(),start=local+.09+remap_time(x['start'],p['audioSpans']),end=local+.09+remap_time(x['end'],p['audioSpans'])) for x in selected]
   p['status']='EDITED';p['timing']='Actual source words mapped through measured pause cuts; speech is un-stretched.'
  p['end']=round(p['start']+p['duration'],3);p['localEnd']=round(local+p['duration'],3)
  words.extend(w);allpieces.append(p);local+=p['duration']
 c.update(start=round(clock,3),end=round(clock+local,3),duration=round(local,3),script=' '.join(p['text'] for p in allpieces if p['chapter']==c['id']),words=words,captions=captions(words))
 clock+=local
sha=subprocess.check_output(['git','rev-parse','origin/codex/lunar-mapping-proposal'],cwd=ROOT,text=True).strip()
proposal=OUT/'source/proposal.pdf'
data={'proposalCommit':sha,'proposalSHA256':hashlib.sha256(proposal.read_bytes()).hexdigest(),'sourceBranch':'codex/lunar-mapping-proposal','totalDuration':round(clock,3),'chapters':chapters,'pieces':allpieces,'sources':{k:{'name':v['name'],'file':v['file']} for k,v in SOURCES.items()},'status':'Complete recorded narration. Natural pauses tightened; no synthetic voice.' if afaq else 'Review assembly. Afaq narration slots await recording; no synthetic voice.','pauseSecondsRemoved':round(sum(p.get('pauseSecondsRemoved',0) for p in allpieces),3)}
(ROOT/'src/proposal-edit.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'edit-decision-list.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
shutil.copy2(proposal,ROOT/'public/proposal.pdf')
print(f"{len(chapters)} chapters; {clock:.3f} seconds; {len(allpieces)} pieces; {data['pauseSecondsRemoved']:.3f}s of internal pauses removed; Afaq recorded={bool(afaq)}")
