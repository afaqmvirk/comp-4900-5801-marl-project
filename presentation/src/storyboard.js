import { Simulation, example } from './simulation.js';
import { retimeEvents } from './timeline.js';

export const lunarMap = {
  width: 16, height: 16, lander: [1, 1],
  rovers: [[1, 2, 0], [2, 1, 1], [0, 1, 3]],
  hazards: [[5,5],[6,5],[5,6],[6,6],[8,7],[8,8],[9,8],[11,3],[12,3],[11,4],[3,10],[3,11],[4,11],[11,11],[12,11],[12,12],[11,12],[9,13],[9,14],[8,14],[13,7],[14,7],[14,8],[2,7],[2,8]],
  pois: [[4,2],[5,2],[4,3],[10,6],[11,6],[10,7],[6,11],[7,11],[6,12],[13,13],[14,13],[14,14],[3,14]],
};
const map = (rovers, hazards = lunarMap.hazards, pois = lunarMap.pois) => ({ ...structuredClone(lunarMap), rovers, hazards, pois });
const wait = ['wait', 'wait', 'wait'];
const event = (at, actions, length = 3) => ({ at, actions, length });
const drive = (at, a = 'forward', b = 'wait', c = 'wait') => event(at, [a,b,c]);

// Every state and packet is computed with the rule simulator. Each shot plays
// once and holds its final state; there is no looping/resetting mini-episode.
export function storyboard(name) {
  let terrain = structuredClone(lunarMap), events = [], primeRelay = false, preparation = [];
  const focus = () => map([[5,3,0],[8,5,3],[2,5,0]], [[4,7],[5,7],[11,10],[12,10]]);
  if (['question','relay','packet','mission-memory','reward','training','comparison','risks','evaluation'].includes(name)) {
    terrain = structuredClone(example); primeRelay = true;
    events = [event(8, ['wait','send:0','wait'], 5), event(22, ['send:L','forward','forward'], 5)];
  }
  if (name === 'question') events = [event(14,['wait','send:0','wait'],4),event(21,['send:L','forward','forward'],4)];
  if(name==='world')events=[drive(0),drive(0,'right'),drive(0,'send:L')];
  if (['credit','reward'].includes(name)) {
    terrain = map([[4,1,0],[2,0,2],[1,2,0]], [[7,5],[8,5]], [[4,2],[5,2],[4,3]]);
    primeRelay = false;
    // This excerpt begins after R2 reported the shared starting cells, then
    // received R1's first packet. Those are real simulator steps: its later
    // report repeats the same records R1 delivers to the lander on screen.
    // Facing out of the grid prevents R2 from adding unrelated discoveries.
    preparation = [['wait','send:L','wait'], ['send:1','wait','wait']];
    events = [drive(4), drive(13,'send:L'), event(24,['wait','send:L','wait'])];
  }
  if (['sight-block','occlusion'].includes(name)) {
    terrain = map([[5,3,0],[9,7,3],[2,5,0]], [[4,5],[5,5],[4,6]], [[6,6],[7,6]]);
    if (name === 'occlusion') events = [drive(17,'right'),drive(22),drive(27,'left')];
  }
  if (name === 'radio-block') {
    terrain = map([[4,4,2],[8,4,3],[2,7,0]], [[6,4],[6,5]], [[9,5],[10,5]]);
    events = [drive(9), drive(13)];
  }
  if (name === 'boundaries') {
    terrain = map([[2,1,3],[1,2,0],[0,1,3]]);
    events = [drive(5),drive(14,'right'),drive(19)];
  }
  if (name === 'forward') { terrain = focus(); events = [drive(6),drive(17)]; }
  if (name === 'turns') { terrain = map([[5,5,0],[8,5,3],[2,5,0]], [[10,10],[11,10]]); events = [drive(3,'left'),drive(9),drive(17,'right'),drive(23)]; }
  if (name === 'collisions') {
    terrain = map([[4,3,1],[6,3,3],[2,7,0]], []);
    events = [event(3,['forward','forward','wait']),drive(8),event(12,['forward','forward','wait']),event(17,['wait','right','wait']),event(21,['wait','right','wait']),event(25,['forward','forward','wait'])];
  }
  if (name === 'view') { terrain = focus(); events = [drive(29,'right'),drive(38)]; }
  if (name === 'peers') { terrain = map([[7,7,0],[5,9,3],[2,5,0]], [[13,10],[14,10]]); events = [drive(11,'right'),drive(16,'right')]; }
  if (['private-map','actions','perspective'].includes(name)) {
    terrain = map([[5,2,0],[8,4,0],[2,5,0]], [[4,6],[5,6],[10,8],[11,8]], [[5,3],[6,3],[7,3]]);
    // R2's northern discoveries lie beyond R1's explored footprint, making
    // the incoming packet reveal genuinely new cells while R1 keeps moving.
    if (name === 'perspective') {
      // The peer begins outside radio range, then moves one tile into range
      // during the contact cue. Its northern records remain beyond R1's view.
      terrain.rovers[1] = [13,10,3];
      terrain.hazards = [[4,6],[5,6],[12,12],[13,12]];
    }
    if (name === 'private-map') terrain.rovers[1] = [8,8,0];
    events = name === 'actions'
      ? [drive(2),drive(7,'left'),drive(12,'right'),drive(17,'wait'),event(23,['send:1','wait','wait'],5),event(29,['forward','send:0','wait'],4)]
      : [drive(3),drive(8),drive(13,'right'),drive(18),drive(23,'left',name==='perspective'?'forward':'wait'),event(28,['send:1','left','forward'],4),event(35,['forward','send:0','forward'],4),drive(43,'right')];
  }
  if (name === 'packet') events = [event(15,['wait','send:0','wait'],7)];
  if (name === 'private-map') {
    events = events.filter(e=>e.at<40);
    // The narration asks us to watch exploration grow the map here. The
    // subsequent peer upload adds cells still outside R1's new camera view.
    events[5] = event(events[5].at,['forward','left','forward'],events[5].length);
  }
  if (name === 'mission-memory') events = [event(7,['wait','send:0','wait'],4),event(16,['send:L','wait','wait'],5)];
  if (name === 'reward') events = [drive(4),event(12,['send:L','wait','wait'],5),event(22,['wait','send:L','wait'],4)];
  if (name === 'relay') events = [event(6,['wait','send:0','wait'],7),event(25,['send:L','forward','wait'],7)];
  if (name === 'training') events = [event(46,['forward','forward','forward'],3),event(52,['left','right','left'],3),event(58,['wait','send:0','forward'],3),event(64,['send:L','wait','wait'],3)];
  if (name === 'evaluation') events = [event(8,['wait','send:0','forward'],4),event(20,['send:L','forward','right'],4),event(36,['forward','forward','forward'],4),event(47,['right','left','left'],4),event(58,['forward','wait','forward'],4)];
  const sim = new Simulation(terrain, { primeRelay });
  preparation.forEach(actions => sim.step(actions));
  const initial = sim.snapshot();
  return { map: terrain, initial, events: retimeEvents(name,events).map(e => ({ ...e, frame: sim.step(e.actions) })) };
}

export function sampleStory(story, time) {
  let shown = story.initial, active = null, fraction = 0, index = -1;
  story.events.forEach((e,i) => {
    if (time >= e.at) {
      index = i; fraction = Math.min(1, (time-e.at)/e.length);
      active = e; shown = fraction >= 1 ? e.frame.after : e.frame.before;
    }
  });
  return { shown, active, fraction, index };
}
