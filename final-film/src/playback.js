const smooth=t=>t*t*(3-2*t);
// Narration uses real playback seconds; scene cues use their original timeline.
export const sceneTime=(chapter,time)=>time*(chapter.sceneDuration??chapter.duration)/chapter.duration;
export const playbackTime=(chapter,time)=>time*chapter.duration/(chapter.sceneDuration??chapter.duration);
export function fastSeek(from,to){return {from,to,elapsed:0,duration:Math.min(.9,.38+Math.abs(to-from)*.012)};}
export function advanceSeek(motion,delta){
  motion.elapsed=Math.min(motion.duration,motion.elapsed+Math.max(0,delta));
  const progress=motion.elapsed/motion.duration;
  return {time:motion.from+(motion.to-motion.from)*smooth(progress),done:progress>=1};
}
