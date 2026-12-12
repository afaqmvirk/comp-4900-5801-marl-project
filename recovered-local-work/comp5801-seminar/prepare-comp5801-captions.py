from pathlib import Path
import html
import json
import re

root = Path(__file__).resolve().parents[1]
source = (root / 'tmp/comp5801-seminar-captions.en.vtt').read_text(encoding='utf-8-sig')

def timestamp(value):
    hours, minutes, seconds = value.split(':')
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)

cues = []
for block in re.split(r'\n\s*\n', source):
    lines = block.splitlines()
    timing = next((i for i, line in enumerate(lines) if '-->' in line), None)
    if timing is None:
        continue
    start, end = map(timestamp, lines[timing].split(' --> '))
    if end <= 480 or start >= 660:
        continue
    text = html.unescape(' '.join(lines[timing + 1:]))
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'^Zinovi Rabinovich:\s*', '', text)
    text = text.replace('variation of quantum circuits', 'variational quantum circuits')
    words = text.split()
    # The source captions are timed paragraphs. Divide each into short phrases,
    # retaining paragraph timing and estimating phrase times by word position.
    chunks = []
    position = 0
    while position < len(words):
        limit = position
        while limit < len(words) and len(' '.join(words[position:limit + 1])) <= 64:
            limit += 1
        limit = max(position + 1, limit)
        boundaries = [i for i in range(position + 4, limit + 1)
                      if words[i - 1].endswith(('.', '?', '!', ',', ';', ':'))]
        if limit < len(words) and boundaries:
            limit = boundaries[-1]
        chunks.append((position, limit, ' '.join(words[position:limit])))
        position = limit
    for first, last, phrase in chunks:
        phrase_start = start + (end - start) * first / len(words)
        phrase_end = start + (end - start) * last / len(words)
        clipped_start = round(max(480, phrase_start) - 480, 3)
        clipped_end = round(min(660, phrase_end) - 480, 3)
        if clipped_end - clipped_start >= 0.25:
            cues.append({'start': clipped_start, 'end': clipped_end, 'text': phrase})

assert cues and cues[0]['start'] == 0
assert all(0 <= c['start'] < c['end'] <= 180 and len(c['text']) <= 64 for c in cues)
assert all(a['end'] <= b['start'] for a, b in zip(cues, cues[1:]))
output = root / 'public/captions/comp5801-seminar-lecture.json'
output.write_text(json.dumps({'cues': cues}, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print(json.dumps({'file': str(output), 'cues': len(cues), 'first': cues[0], 'last': cues[-1]}))
