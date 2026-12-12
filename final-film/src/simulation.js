import { canContact, visibleCells, directions, key } from './rules.js';
export const example = { width: 12, height: 8, lander: [1, 1], rovers: [[5, 1, 3], [9, 4, 0], [2, 5, 0]], hazards: [[7, 6], [8, 6], [8, 5]], pois: [[10, 1], [10, 2], [11, 1]] };
const clone = data => structuredClone(data);
const wait = ['wait', 'wait', 'wait'];

// A deterministic rule simulator, not a trained policy or research benchmark.
// Initially shared records follow the proposal's literal unsent-history rule.
export class Simulation {
  constructor(map, { duration = 1, primeRelay = false } = {}) {
    this.map = clone(map); this.sendDuration = duration; this.time = 0;
    this.initial = new Set([key(map.lander), ...map.rovers.map(p => key(p))]);
    this.rovers = map.rovers.map(p => ({ x: p[0], y: p[1], heading: p[2], known: new Map(), sent: new Map(), busy: null, inbox: [], result: '' }));
    this.lander = new Map();
    for (const k of this.initial) { const [x, y] = k.split(',').map(Number); const record = { x, y, label: k === key(map.lander) ? 'lander' : 'free', learned: -1 }; this.lander.set(k, record); this.rovers.forEach(r => r.known.set(k, { ...record, self: false })); }
    this.observe();
    if (primeRelay) {
      // This excerpt starts after R1's earlier direct upload, so its next
      // packet can contain newly received records rather than older records.
      this.rovers[0].known.forEach((v, k) => this.lander.set(k, { ...v }));
      this.rovers[0].sent.set('L', new Set(this.rovers[0].known.keys()));
    }
  }
  label(x, y) { const k = `${x},${y}`; return k === key(this.map.lander) ? 'lander' : this.map.hazards.some(p => key(p) === k) ? 'hazard' : this.map.pois.some(p => key(p) === k) ? 'poi' : 'free'; }
  observe() {
    this.rovers.forEach(r => {
      r.visible = visibleCells([r.x, r.y], directions[r.heading], this.map.width, this.map.height, this.map.hazards);
      for (const [x, y] of r.visible) { const k = `${x},${y}`; if (!r.known.has(k)) r.known.set(k, { x, y, label: this.label(x, y), learned: this.time, self: true }); else r.known.get(k).self = true; }
    });
  }
  packet(i, recipient) {
    const r = this.rovers[i], sent = r.sent.get(recipient) || new Set();
    return [...r.known.values()].filter(v => !sent.has(`${v.x},${v.y}`)).sort((a, b) => a.learned - b.learned || a.y - b.y || a.x - b.x).slice(0, 16).map(v => ({ ...v }));
  }
  snapshot() { return clone({ rovers: this.rovers, lander: this.lander, time: this.time, coverage: (this.lander.size - this.initial.size) / (this.map.width * this.map.height - this.initial.size) }); }
  step(choices = wait) {
    const before = this.snapshot(), transfers = [], destinations = new Map();
    const actions = this.rovers.map((r, i) => r.busy ? 'continue' : choices[i] || 'wait');
    this.rovers.forEach(r => { r.inbox = []; r.result = ''; });
    this.rovers.forEach((r, i) => {
      const action = actions[i];
      if (action === 'left') r.heading = (r.heading + 3) % 4;
      if (action === 'right') r.heading = (r.heading + 1) % 4;
      if (action === 'forward') {
        const d = directions[r.heading], target = [r.x + d[0], r.y + d[1]];
        if (target[0] < 0 || target[0] >= this.map.width || target[1] < 0 || target[1] >= this.map.height || ['hazard', 'lander'].includes(this.label(...target))) r.result = 'blocked';
        else destinations.set(i, target);
      }
      if (action.startsWith('send:')) {
        const recipient = action.slice(5), other = recipient === 'L' ? this.map.lander : this.rovers[Number(recipient)];
        const pos = Array.isArray(other) ? other : other && [other.x, other.y];
        const packet = this.packet(i, recipient);
        if (pos && recipient !== String(i) && packet.length && canContact([r.x, r.y], pos, this.map.hazards)) r.busy = { recipient, packet, remaining: this.sendDuration, total: this.sendDuration };
        else r.result = 'send unavailable';
      }
    });
    // Reject destination conflicts and two-agent swaps before resolving chains.
    for (const [i, p] of [...destinations]) {
      if ([...destinations].some(([j, q]) => i !== j && key(p) === key(q))) this.rovers[i].result = 'same destination';
      const j = before.rovers.findIndex(r => r.x === p[0] && r.y === p[1]);
      if (j >= 0 && destinations.has(j) && key(destinations.get(j)) === key([before.rovers[i].x, before.rovers[i].y])) { this.rovers[i].result = 'swap blocked'; this.rovers[j].result = 'swap blocked'; }
    }
    for (const [i] of destinations) if (this.rovers[i].result) destinations.delete(i);
    const resolve = (i, chain = []) => {
      if (!destinations.has(i)) return false;
      if (chain.includes(i)) return chain.length - chain.indexOf(i) >= 3;
      const p = destinations.get(i), j = before.rovers.findIndex(r => r.x === p[0] && r.y === p[1]);
      return j < 0 || resolve(j, [...chain, i]);
    };
    const moves = [...destinations].filter(([i]) => resolve(i));
    for (const [i] of destinations) if (!moves.some(([j]) => j === i)) this.rovers[i].result = 'rover in the way';
    moves.forEach(([i, p]) => { this.rovers[i].x = p[0]; this.rovers[i].y = p[1]; this.rovers[i].result = 'moved'; });
    // Packets were fixed before any movement or reception in this step.
    this.rovers.forEach((r, i) => {
      if (!r.busy) return;
      const pending = r.busy; transfers.push({ sender: i, ...clone(pending) }); pending.remaining--;
      if (pending.remaining === 0) {
        const target = pending.recipient === 'L' ? this.lander : this.rovers[Number(pending.recipient)].known;
        let fresh = 0;
        pending.packet.forEach(v => { const k = `${v.x},${v.y}`; if (!target.has(k)) { target.set(k, { ...v, learned: this.time + 1, self: false }); fresh++; } });
        if (pending.recipient !== 'L') this.rovers[Number(pending.recipient)].inbox.push({ sender: i, records: pending.packet, fresh });
        if (!r.sent.has(pending.recipient)) r.sent.set(pending.recipient, new Set());
        pending.packet.forEach(v => r.sent.get(pending.recipient).add(`${v.x},${v.y}`));
        transfers.at(-1).fresh = fresh; transfers.at(-1).delivered = true; r.busy = null;
      }
    });
    this.time++; this.observe();
    return { before, after: this.snapshot(), actions, transfers };
  }
}

export function makeEpisode(name) {
  let map = clone(example), duration = 1, primeRelay = false;
  let steps = [wait]; let seconds = 3.8;
  const mission = [['wait', 'send:0', 'forward'], ['send:L', 'forward', 'right'], ['forward', 'right', 'forward'], ['left', 'forward', 'forward'], ['forward', 'right', 'right'], ['right', 'forward', 'forward'], ['wait', 'send:0', 'left'], ['send:L', 'forward', 'forward']];
  if (['mission', 'rovers', 'actions', 'assumptions', 'contacts'].includes(name)) { primeRelay = true; steps = mission; }
  if (name === 'start' || name === 'grid') {
    map = { width: 16, height: 16, lander: [8, 8], rovers: [[8, 9, 0], [9, 8, 1], [7, 8, 3]], hazards: [], pois: [[11, 12], [12, 12]] };
    steps = [['forward', 'forward', 'forward'], ['forward', 'forward', 'forward'], ['right', 'left', 'left'], ['forward', 'forward', 'forward']];
  }
  if (['forward', 'turns', 'view', 'occlusion', 'knowledge', 'terrain'].includes(name)) {
    map = { width: 9, height: 7, lander: [1, 1], rovers: [[4, 1, 0]], hazards: name === 'terrain' ? [[4, 3], [3, 3]] : [[3, 4], [3, 5]], pois: [[4, 2], [6, 4]] };
    steps = name === 'turns' ? [['right'], ['forward'], ['left'], ['forward']]
      : name === 'terrain' ? [['forward'], ['forward'], ['right'], ['forward'], ['left'], ['forward']]
        : name === 'forward' ? [['forward'], ['forward'], ['forward'], ['right'], ['forward']]
          : [['forward'], ['left'], ['right'], ['forward'], ['right'], ['forward'], ['left']];
  }
  if (name === 'radio') steps = [['right', 'left', 'right'], ['right', 'right', 'left'], ['forward', 'forward', 'forward']];
  if (name === 'collisions') {
    map = { width: 9, height: 7, lander: [1, 1], rovers: [[3, 2, 1], [5, 2, 3], [3, 5, 2]], hazards: [], pois: [] };
    steps = [['forward', 'forward', 'wait'], ['wait', 'right', 'wait'], ['forward', 'right', 'wait'], ['forward', 'forward', 'wait']];
  }
  if (name === 'receiving') { steps = [['forward', 'send:0', 'forward'], ['left', 'forward', 'right'], ['forward', 'right', 'forward']]; primeRelay = true; }
  if (['relay', 'confirmation', 'coverage', 'step-order'].includes(name)) {
    primeRelay = true; steps = [['wait', 'send:0', 'wait'], [name === 'confirmation' ? 'wait' : 'send:L', 'forward', 'right'], ['wait', 'forward', 'forward']]; seconds = name === 'relay' ? 5.5 : 4.5;
  }
  if (name === 'long-sends') { primeRelay = true; duration = 2; steps = [['wait', 'send:0', 'forward'], ['forward', 'continue', 'forward'], ['send:L', 'forward', 'right'], ['continue', 'right', 'forward']]; seconds = 4.5; }
  const sim = new Simulation(map, { duration, primeRelay });
  return { map, seconds, frames: steps.map(actions => sim.step(actions)) };
}
