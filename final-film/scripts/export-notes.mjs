import fs from 'node:fs/promises';
import { chapters, references, totalDuration, chapterStart, formatTime } from '../src/content.js';
await fs.mkdir('qa', { recursive: true });
await fs.writeFile('qa/narration.json', JSON.stringify({ chapters: chapters.map((c,i)=>({ ...c, start: chapterStart(i), end: chapterStart(i)+c.duration, timing: `${formatTime(chapterStart(i))} - ${formatTime(chapterStart(i)+c.duration)}` })), references, totalDuration }));
console.log(`Narration data exported for ${formatTime(totalDuration)}.`);
