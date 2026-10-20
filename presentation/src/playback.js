const smooth=t=>t*t*(3-2*t);
export function fastSeek(from,to){return {from,to,elapsed:0,duration:Math.min(.9,.38+Math.abs(to-from)*.012)};}
export function advanceSeek(motion,delta){
  motion.elapsed=Math.min(motion.duration,motion.elapsed+Math.max(0,delta));
  const progress=motion.elapsed/motion.duration;
  return {time:motion.from+(motion.to-motion.from)*smooth(progress),done:progress>=1};
}
