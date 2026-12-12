import { chapters, detailChapters } from './content.js';
import { captionCues } from './captions.js';

// Main playback overrides reused chapter IDs. Removed demonstrations retain
// their archived narration clocks for focused simulator and geometry checks.
const tracks = new Map([...detailChapters,...chapters].map(c => [c.id, captionCues(c.script, c.duration)]));
const durations = new Map([...detailChapters,...chapters].map(c => [c.id,c.duration]));
export function cue(id, fragment, edge = 'start') {
  const found = tracks.get(id)?.find(c => c.text.includes(fragment));
  if (!found) throw new Error(`Missing narration cue: ${id}: ${fragment}`);
  return found[edge];
}
export const ease = (t, a, b) => {
  const u = Math.max(0, Math.min(1, (t - a) / Math.max(.001, b - a)));
  return u * u * (3 - 2 * u);
};
const span = (id, fragment, a = 0, b = 1) => {
  const start = cue(id, fragment), length = cue(id, fragment, 'end') - start;
  return [start + length * a, start + length * b];
};
export function retimeEvents(id, events) {
  const plans = {
    question: () => [span(id,'Or it could send',.12,.85),span(id,'That teammate',.05,.85)],
    world: () => [span(id,'Rovers move',.05,.75)],
    credit: () => [span(id, 'As it drives'), span(id, 'Now the rover sends'), span(id, 'Watch what happens', 0, .7)],
    'radio-block': () => [span(id, 'Watch the sender', 0, .48), span(id, 'Watch the sender', .5, 1)],
    boundaries: () => [span(id,'Watch this attempt',.08,.75),span(id,'Hazards and the grid',.15,.6),span(id,'After each move',.08,.7)],
    forward: () => [span(id, 'Watch the next tile', .2, 1), span(id, 'At the next step', 0, .9)],
    turns: () => [span(id, 'Here it turns left', 0, .42), span(id, 'Here it turns left', .48, 1), span(id, 'Now it turns right', 0, .43), span(id, 'Now it turns right', .48, 1)],
    collisions: () => [[2.39, 4.1], [4.3, 6.3], [6.48, 9.5], [9.9, 10.9], [11, 12], [12.2, 14.3]],
    view: () => [span(id, 'Now turn the rover', 0, .8), span(id, 'Each highlighted tile', 0, .6)],
    occlusion: () => [[cue(id, 'Watch these lines'), 22.6], [22.7, cue(id, 'Some now clear')], [cue(id, 'Some now clear'), 26.6]],
    peers: () => [span(id, 'A teammate can stay', 0, .4), span(id, 'Turning the camera', 0, .9)],
    'private-map': () => [[.8, 2.5], [2.7, 4.5], [4.7, 6.8], [7.1, 9.1], [9.3, 11.4], [23.8, 26.4], [34.1, 37.5]],
    actions: () => [[3.15, 4], [4.05, 4.9], [4.95, 5.9], span(id, 'It can also wait'), span(id, 'Or it can send', 0, .95), span(id, 'Watch this rover', 0, .95)],
    packet: () => [span(id, 'Contents are selected',.08,.8)],
    'mission-memory': () => [span(id,'A peer handoff',0,.75),span(id,'A packet to the lander',0,.75)],
    relay: () => [span(id, 'In the first step',.04,.84), span(id, 'On the next step',.05,.85)],
    perspective: () => [span(id,'As it moves',.02,.40),span(id,'As it moves',.45,.90),span(id,'Turning changes',.02,.40),span(id,'Turning changes',.45,.90),span(id,'A contact list',.03,.30),span(id,'A contact list',.42,.68),span(id,'An incoming packet',.05,.80),span(id,'Those records remain',.08,.68)],
    reward: () => [[.7,2.4],span(id,'Each first correct arrival',.02,.40),span(id,'Each first correct arrival',.48,.84)],
  };
  // Only compute fragments belonging to this chapter. The lazy switch avoids
  // looking up another chapter's vocabulary while building a different shot.
  const plan = plans[id]?.();
  return events.map((event, i) => plan?.[i] ? { ...event, at: plan[i][0], length: plan[i][1] - plan[i][0] } : event);
}

// These zero-based stages are shared by the research figures and caption QA.
// Their progress never loops: a completed stage holds until its successor.
const researchStages={
  baseline:['Its goal','Its algorithm','The baseline can','The proposed condition','We train the two','The direct-only team'],
  related:['ForMIC studies','IR squared is closer','The main controlled comparison'],
  optimisation:['Imagine an explorer','We use the critic','PPO then changes','We initially collect','If collection stops'],
  scripts:['The direct script returns','It then sends','Otherwise, it chooses'],
  experiment:['Each condition gets','With five independent','The same fifty'],
  fallback:['First come rule','Small missions and packet traces','If learning stalls','If MAPPO integration','If navigation still'],
  ablations:['Second, keep peer','Third, set','Fourth, replace','Fifth, remove','If a component has no reliable effect','These comparisons can reveal contributions','The twenty-million-step figure','If we later add'],
  evaluation:['On the held-out maps','Average coverage','To explain the difference','Every trained run','Our hypothesis','We can vary radio range','If the relay policy performs worse'],
};
function researchState(id,time){
  const starts=[0,...researchStages[id].map(fragment=>cue(id,fragment))];
  let stage=0;for(let i=1;i<starts.length;i++)if(time>=starts[i])stage=i;
  return {stage,progress:ease(time,starts[stage],starts[stage+1]??durations.get(id))};
}
// The compact film visits only the figures needed by its spoken argument.
// Sparse stage numbers select existing detailed diagrams without replaying
// explanations that have already been shown.
function compactState(id,time,initial,entries,from=0,to=durations.get(id)){
  const stages=[{at:from,stage:initial},...entries.map(([fragment,stage])=>({at:cue(id,fragment),stage}))];
  let selected=0;for(let i=1;i<stages.length;i++)if(time>=stages[i].at)selected=i;
  return {stage:stages[selected].stage,progress:ease(time,stages[selected].at,stages[selected+1]?.at??to)};
}

export function visualState(id, t) {
  const on = (fragment, length = 1) => ease(t, cue(id, fragment), cue(id, fragment) + length);
  if(id==='world'){
    const start=cue(id,'Each rover has');
    return {phase:t<start?'rovers':'perspective',progress:ease(t,start,start+1)};
  }
  if(id==='baseline'){
    return {...compactState(id,t,2,[['It can return',3],['The proposed condition',4],['Both are trained',5]]),external:t>=cue(id,'IR squared')};
  }
  if(id==='experiment'){
    const budget=cue(id,'The learned conditions');
    if(t<budget)return {mode:'scripts',...compactState(id,t,0,[['One returns',2],['The other first',3]],0,budget)};
    return {mode:'experiment',...compactState(id,t,2,[['Fifty validation maps',3]],budget)};
  }
  if(id==='fallback')return compactState(id,t,1,[['Small missions',2],['If MAPPO integration',4],['If navigation still',5]]);
  if(id==='ablations')return compactState(id,t,0,[['Prohibit forwarding',1],['Remove the timing bonus',2],['Replace the central critic',3],['Remove recurrent state',4],['These need matched',7],['If a removal',5]]);
  if(id==='evaluation'){
    return compactState(id,t,0,[['On held-out maps',1],['Average coverage',2],['Packet traces explain',3],['We compare five',4],['Handoffs should help',5],['If direct reporting wins',7]]);
  }
  if (id === 'view') {
    const a = cue(id, 'One cell ahead'), b = cue(id, 'Two cells ahead'), c = cue(id, 'The next rows');
    return { rows: t < a ? 0 : t < b ? 1 : t < c ? 2 : t < c + 2 ? 3 : 4 };
  }
  if (id === 'training') {
    const end=cue(id,'During execution'),optimisation=cue(id,'Generalised advantage');
    if(t>=optimisation&&t<end)return {mode:'optimisation',...compactState(id,t,2,[['PPO updates',3],['We collect whole missions',4]],optimisation,end)};
    return {mode:'actor',inputs:1,encoder:on('A small convolutional encoder'),local:on('A recurrent actor'),recurrent:on('A recurrent actor'),shared:on('The three actors'),policies:on('A small convolutional encoder'),actions:on('A recurrent actor'),mask:on('They learn movement'),critic:on('During training')*(1-ease(t,end-.7,end)),update:0,execution:on('During execution'),flow:on('A recurrent actor')};
  }
  if (id === 'comparison') return {
    direct: 1, relay: on('One condition allows'), matched: on('We keep the observation'), scripts: on('We also compare'),
    directProgress: ease(t, cue(id, 'The first explores'), cue(id, 'The first explores', 'end')),
    relayProgress: ease(t, cue(id, 'The second can pass'), cue(id, 'The second can pass', 'end')),
  };
  if (id === 'reward') return {
    chart:on('The shared reward'),progress:ease(t,cue(id,'The shared reward'),cue(id,'Over a mission')),
    second:on('Over a mission'),comparison:on('That can favour'),final:on('That can favour'),
  };
  if (id === 'risks') {
    const local = cue(id, 'If MAPPO stalls'), fallback = cue(id, 'If navigation causes');
    const beat = t >= fallback ? 3 : t >= local ? 4 : t >= cue(id, 'During training') ? 1 : t >= cue(id, "We'll also check") && t < cue(id, 'Our map generator') ? 2 : 0;
    return { beat, progress: ease(t, beat === 4 ? local : beat === 3 ? fallback : beat === 1 ? cue(id, 'During training') : beat === 2 ? cue(id, "We'll also check") : 0, beat === 4 ? fallback : beat === 3 ? fallback + 5 : beat === 1 ? cue(id, 'Small missions', 'end') : beat === 2 ? cue(id, "We'll also check", 'end') : cue(id, 'Our map generator', 'end')) };
  }
  if(researchStages[id])return {...researchState(id,t),...(id==='optimisation'?{terminal:on('At a genuine completion')}:{})};
  return {};
}
