"""Remove only the middle of measured quiet pauses; retain natural breaths."""
import hashlib,json,re,subprocess
from pathlib import Path

RATE=48000
def measured_silences(source,cache):
    source=Path(source)
    stamp=f'{source.resolve()}:{source.stat().st_size}:{source.stat().st_mtime_ns}:-45:.65'
    dest=Path(cache)/('silence-'+hashlib.sha256(stamp.encode()).hexdigest()[:16]+'.json')
    if dest.exists():return json.loads(dest.read_text())
    result=subprocess.run(['ffmpeg','-hide_banner','-nostats','-i',str(source),'-vn','-af','silencedetect=noise=-45dB:d=0.65','-f','null','-'],capture_output=True,text=True,check=True)
    intervals=[];start=None
    for line in result.stderr.splitlines():
        match=re.search(r'silence_start: ([\d.]+)',line)
        if match:start=float(match[1])
        match=re.search(r'silence_end: ([\d.]+)',line)
        if match and start is not None:intervals.append([start,float(match[1])]);start=None
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(intervals),encoding='utf-8')
    return intervals

def tighten_ranges(ranges,silences,words):
    spans=[];cuts=[]
    for lo,hi in ranges:
        removed=[]
        for start,end in silences:
            # Edges are set by the chosen takes. Only internal pauses qualify.
            if start<=lo+.08 or end>=hi-.08 or end-start<.65:continue
            sentence=any(re.search(r'[.!?;:]$',w['word'].strip()) and start-.35<=w['end']<=end+.05 for w in words)
            keep=.45 if sentence else .32
            a=round((start+keep/2)*RATE)/RATE
            b=round((end-keep/2)*RATE)/RATE
            if b-a<.18:continue
            removed.append([a,b]);cuts.append({'in':a,'out':b,'removed':round(b-a,6),'originalPause':round(end-start,6),'retainedPause':keep})
        cursor=round(lo*RATE)/RATE
        for a,b in removed:
            if a>cursor:spans.append({'in':cursor,'out':a})
            cursor=b
        hi=round(hi*RATE)/RATE
        if hi>cursor:spans.append({'in':cursor,'out':hi})
    return spans,cuts

def remap_time(time,spans):
    elapsed=0
    for span in spans:
        if time<span['in']:return elapsed
        if time<=span['out']:return elapsed+time-span['in']
        elapsed+=span['out']-span['in']
    return elapsed
