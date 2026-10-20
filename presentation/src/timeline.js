import { chapters } from './content.js';
import { captionCues } from './captions.js';

// Visual beats use the same sentence boundaries as the unchanged narration.
// Seeking, the PDF, captions, and simulator events therefore share one clock.
const tracks = new Map(chapters.map(c => [c.id, captionCues(c.script, c.duration)]));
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
    packet: () => [span(id, 'The protocol picks the contents')],
    'mission-memory': () => [span(id,'A peer handoff',0,.75),span(id,'A packet to the lander',0,.75)],
    relay: () => [span(id, 'In the first step'), span(id, 'On the next step'), [42, 45]],
    perspective: () => [[6.94, 8.7], [8.8, 10.6], [10.76, 12.7], [12.8, 14.7], [15, 17.5], [18.06, 21.5], [22.22, 26.6], [28, 30.7]],
    reward: () => [[1, 3], [11.8, cue(id, 'A new correct record')], span(id, 'A duplicate', 0, .8)],
  };
  // Only compute fragments belonging to this chapter. The lazy switch avoids
  // looking up another chapter's vocabulary while building a different shot.
  const plan = plans[id]?.();
  return events.map((event, i) => plan?.[i] ? { ...event, at: plan[i][0], length: plan[i][1] - plan[i][0] } : event);
}

export function visualState(id, t) {
  const on = (fragment, length = 1) => ease(t, cue(id, fragment), cue(id, fragment) + length);
  if (id === 'view') {
    const a = cue(id, 'One cell ahead'), b = cue(id, 'Two cells ahead'), c = cue(id, 'The next rows');
    return { rows: t < a ? 0 : t < b ? 1 : t < c ? 2 : t < c + 2 ? 3 : 4 };
  }
  if (id === 'training') {
    const end = cue(id, 'At execution time');
    return { inputs: on('Each runs it'), policies: on('All three rovers'), critic: on('During training') * (1 - ease(t, end - .7, end)), update: on('PPO uses') * (1 - ease(t, end - .7, end)), execution: on('At execution time'), flow: on('The network reads') };
  }
  if (id === 'comparison') return {
    direct: 1, relay: on('One condition allows'), matched: on('We keep the observation'), scripts: on('We also compare'),
    directProgress: ease(t, cue(id, 'The first explores'), cue(id, 'The first explores', 'end')),
    relayProgress: ease(t, cue(id, 'The second can pass'), cue(id, 'The second can pass', 'end')),
  };
  if (id === 'reward') return {
    chart: on('We also give a small'), progress: ease(t, cue(id, 'We also give a small'), cue(id, 'Across the mission')),
    second: on('Each coverage gain'), comparison: on('Across the mission'), final: on('Across the mission'),
  };
  if (id === 'evaluation') {
    const maps = cue(id, "we'll compare what the rovers know"), paths = cue(id, 'These two paths');
    return { maps: t >= maps && t < cue(id, "We'll look at new records"),
      chart: t >= cue(id, 'Our main measurements') && t < maps || t >= paths && t < cue(id, 'After the main experiment'),
      progress: ease(t, cue(id, 'Our main measurements'), cue(id, 'Our main measurements') + 3),
      second: t >= paths ? ease(t, paths, paths + 1.5) : 0,
      comparison: t >= paths ? 1 : 0, final: 1 };
  }
  if (id === 'risks') {
    const local = cue(id, 'If MAPPO stalls'), fallback = cue(id, 'If navigation causes');
    const beat = t >= fallback ? 3 : t >= local ? 4 : t >= cue(id, 'During training') ? 1 : t >= cue(id, "We'll also check") && t < cue(id, 'Our map generator') ? 2 : 0;
    return { beat, progress: ease(t, beat === 4 ? local : beat === 3 ? fallback : beat === 1 ? cue(id, 'During training') : beat === 2 ? cue(id, "We'll also check") : 0, beat === 4 ? fallback : beat === 3 ? fallback + 5 : beat === 1 ? cue(id, 'Small missions', 'end') : beat === 2 ? cue(id, "We'll also check", 'end') : cue(id, 'Our map generator', 'end')) };
  }
  return {};
}
