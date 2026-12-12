"""Decode the finished movie and inspect frames from the encoded artifact."""
import json,subprocess,wave,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps

root=Path(__file__).resolve().parents[1]
out=root.parent/'output/narrated-edit'
qa=out/'qa/encoded'
qa.mkdir(parents=True,exist_ok=True)
data=json.loads((root/'src/proposal-edit.json').read_text(encoding='utf-8'))
movie=Path(sys.argv[1]) if len(sys.argv)>1 else out/'lunar-mapping-final.mp4'
probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_format','-show_streams','-show_chapters','-of','json',str(movie)],text=True))
video=next(s for s in probe['streams'] if s['codec_type']=='video')
audio=next(s for s in probe['streams'] if s['codec_type']=='audio')
assert video['codec_name']=='h264' and (video['width'],video['height'])==(1920,1080)
assert video['avg_frame_rate']=='24/1'
assert audio['codec_name']=='aac' and audio['sample_rate']=='48000'
assert abs(float(probe['format']['duration'])-data['totalDuration'])<.06
assert len(probe['chapters'])==len(data['chapters'])
samples=0
for piece in data['pieces']:
    with wave.open(str(out/'audio-pieces'/(piece['id']+'.wav')),'rb') as f:
        assert f.getframerate()==48000
        samples+=f.getnframes()
assert abs(samples/48000-data['totalDuration'])<.001
subprocess.run(['ffmpeg','-hide_banner','-v','error','-i',str(movie),'-f','null','-'],check=True)
images=[]
for chapter in data['chapters']:
    at=chapter['start']+chapter['duration']*.7
    dest=qa/(chapter['id']+'.jpg')
    subprocess.run(['ffmpeg','-hide_banner','-v','error','-y','-ss',str(at),'-i',str(movie),'-frames:v','1','-q:v','2',str(dest)],check=True)
    images.append((chapter['title'],Image.open(dest).convert('RGB')))
sheet=Image.new('RGB',(1500,3*310),'#071017')
draw=ImageDraw.Draw(sheet)
for i,(title,im) in enumerate(images):
    x,y=(i%3)*500,(i//3)*310
    # Four rows for ten chapters.
    if y+310>sheet.height:
        expanded=Image.new('RGB',(1500,y+310),'#071017');expanded.paste(sheet,(0,0));sheet=expanded;draw=ImageDraw.Draw(sheet)
    sheet.paste(ImageOps.contain(im,(490,276)),(x+5,y+25))
    draw.text((x+8,y+7),title,fill='#edf4f2')
sheet.save(qa/'encoded-contact.jpg',quality=90)
report={'duration':float(probe['format']['duration']),'expectedDuration':data['totalDuration'],'width':video['width'],'height':video['height'],'fps':video['avg_frame_rate'],'chapters':len(probe['chapters']),'audioSamples':samples,'fullDecode':'passed','encodedContact':str(qa/'encoded-contact.jpg')}
(qa/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
