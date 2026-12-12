import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PUBLIC = Path(r'C:/Users/afaqv/.codex/worktrees/prelim-streaming/comp-4900-5801-marl-project/presentation/public/player/stream-v1')
BASE = 'https://4sxl9efygqhjgnhy.public.blob.vercel-storage.com/prelim-video/stream-v1/'
PUBLIC.mkdir(parents=True, exist_ok=True)

for quality in sys.argv[1:] or ['480', '720', '1080']:
    source = ROOT / f'lunar-{quality}.mp4'
    target = ROOT / f'lunar-{quality}.ts'
    playlist = ROOT / f'lunar-{quality}.m3u8'
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', str(source),
                    '-map', '0:v:0', '-map', '0:a:0', '-c', 'copy',
                    '-hls_time', '4', '-hls_playlist_type', 'vod',
                    '-hls_flags', 'single_file+independent_segments',
                    '-hls_segment_filename', str(target), '-y', str(playlist)], check=True)
    name = f'lunar-{quality}-{hashlib.sha256(target.read_bytes()).hexdigest()[:12]}.ts'
    lines = playlist.read_text().splitlines()
    segments = []
    duration = 0
    for line in lines:
        if line.startswith('#EXTINF:'):
            duration = float(line.split(':')[1].rstrip(','))
        elif line.startswith('#EXT-X-BYTERANGE:'):
            size = int(line.split(':')[1].split('@')[0])
            segments.append((duration, size))
    full_duration = sum(duration for duration, size in segments)
    data = {
        'quality': quality, 'file': str(target), 'pathname': 'prelim-video/stream-v1/' + name,
        'url': BASE + name, 'size': target.stat().st_size,
        'duration': full_duration, 'segments': len(segments),
        'bandwidth': round(max(size * 8 / duration for duration, size in segments) * 1.05),
        'averageBandwidth': round(target.stat().st_size * 8 / full_duration),
    }
    rewritten = '\n'.join(BASE + name if line and not line.startswith('#') else line for line in lines) + '\n'
    (PUBLIC / f'{quality}.m3u8').write_text(rewritten, encoding='utf-8')
    if quality == '720':
        mp4_name = f'lunar-720-{hashlib.sha256(source.read_bytes()).hexdigest()[:12]}.mp4'
        data['fallback'] = {'file': str(source), 'pathname': 'prelim-video/stream-v1/' + mp4_name, 'url': BASE + mp4_name, 'size': source.stat().st_size}
    (ROOT / f'{quality}.json').write_text(json.dumps(data, indent=2))
    print(json.dumps(data))

if all((ROOT / f'{quality}.json').exists() for quality in ['480', '720', '1080']):
    lines = ['#EXTM3U', '#EXT-X-VERSION:4', '#EXT-X-INDEPENDENT-SEGMENTS']
    for quality, resolution in [('480', '854x480'), ('720', '1280x720'), ('1080', '1920x1080')]:
        item = json.loads((ROOT / f'{quality}.json').read_text())
        lines += [f'#EXT-X-STREAM-INF:BANDWIDTH={item["bandwidth"]},AVERAGE-BANDWIDTH={item["averageBandwidth"]},RESOLUTION={resolution},FRAME-RATE=24.000,CODECS="avc1.640028,mp4a.40.2"', f'{quality}.m3u8']
    (PUBLIC / 'master.m3u8').write_text('\n'.join(lines) + '\n', encoding='utf-8')
