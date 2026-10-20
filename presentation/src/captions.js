// The read-off PDF and on-screen captions share the same natural narration.
export function captionCues(script,duration){
  const chunks=[];
  for(const sentence of script.trim().split(/(?<=[.!?])\s+/)){
    const words=sentence.split(/\s+/);
    while(words.length){
      let length=Math.min(24,words.length);
      if(words.length>24){
        for(let i=length-1;i>=12;i--)if(/[,;:]$/.test(words[i])){length=i+1;break;}
      }
      const text=words.splice(0,length).join(' ');
      chunks.push({text,weight:length+(/[.!?]$/.test(text)?2:.5)});
    }
  }
  const total=chunks.reduce((n,c)=>n+c.weight,0);let at=0;
  return chunks.map((c,i)=>{const start=at;at+=duration*c.weight/total;return {text:c.text,start,end:i===chunks.length-1?duration:at};});
}
export function captionAt(cues,time){return (cues.find(c=>time<c.end)||cues.at(-1))?.text||'';}
