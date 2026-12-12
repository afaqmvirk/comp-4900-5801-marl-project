// Compact teaching diagrams that leave the lunar action in the left two thirds.
// Every tile, packet, and highlighted duplicate comes from simulator snapshots.
// `time` and story event times use the same authored scene clock.
const C = { rover: ['#edbb87', '#87cfc8', '#bdafe4'], lander: '#e5c792', unknown: '#152329', free: '#91b9b2', hazard: '#bc9383', poi: '#dec283' };
const clamp = value => Math.max(0, Math.min(1, value));
const ease = value => { const p = clamp(value); return p * p * (3 - 2 * p); };
const ramp = (time, from, to) => ease((time - from) / Math.max(.001, to - from));
const key = record => `${record.x},${record.y}`;
const escape = value => String(value).replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]));
const text = (x, y, label, colour = '#d6e6df', size = 25, extra = '') => `<text x="${x}" y="${y}" fill="${colour}" font-family="CMU Sans, sans-serif" font-size="${size}" ${extra}>${escape(label)}</text>`;
const line = (d, colour, width = 2, extra = '') => `<path d="${d}" fill="none" stroke="${colour}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round" ${extra}/>`;
const arrow = (x1, y, x2, colour, opacity = 1) => `<g opacity="${opacity}">${line(`M${x1} ${y}H${x2}m-10-7 10 7-10 7`, colour, 2.5)}</g>`;
const recipientMap = (frame, recipient, after = false) => {
  const state = after ? frame.after : frame.before;
  return recipient === 'L' ? state.lander : state.rovers[Number(recipient)].known;
};
const recipientColour = recipient => recipient === 'L' ? C.lander : C.rover[Number(recipient)];
const recipientName = recipient => recipient === 'L' ? 'Lander' : `R${Number(recipient) + 1}`;
const eventsWithTransfers = story => (story?.events || []).filter(event => event.frame.transfers.length);

function tileSymbol(record, x, y, size, colour, opacity = 1) {
  let mark = '';
  if (record?.label === 'hazard') mark = `<path d="M${x + size * .23} ${y + size * .75}l${size * .27}-${size * .47} ${size * .28} ${size * .47}z" fill="#293132"/>`;
  if (record?.label === 'poi') mark = `<circle cx="${x + size / 2}" cy="${y + size / 2}" r="${size * .23}" fill="none" stroke="#fff1bd" stroke-width="${Math.max(1, size * .07)}"/>`;
  if (record?.label === 'lander') mark = line(`M${x + size * .27} ${y + size * .74}l${size * .07}-${size * .45}h${size * .32}l${size * .07} ${size * .45}m-${size * .58} ${size * .08} ${size * .12}-${size * .1}m${size * .35} 0 ${size * .13} ${size * .1}`, '#ffebbe', Math.max(1, size * .055));
  const fill = record ? record.label === 'free' ? colour : C[record.label] || colour : C.unknown;
  return `<g opacity="${opacity}"><rect x="${x + 1}" y="${y + 1}" width="${size - 2}" height="${size - 2}" rx="${Math.min(3, size * .09)}" fill="${fill}" fill-opacity="${record ? .9 : .74}" stroke="#a9c9c1" stroke-opacity="${record ? .16 : .1}"/>${mark}</g>`;
}

function mapPanel(map, known, x, y, width, colour, highlights = [], spotlight = null) {
  const size = width / map.width, height = size * map.height, highlighted = new Set(highlights.map(key));
  let cells = '';
  for (let row = 0; row < map.height; row++) for (let col = 0; col < map.width; col++) {
    const record = known.get(`${col},${row}`), px = x + col * size, py = y + (map.height - 1 - row) * size;
    cells += tileSymbol(record, px, py, size, colour);
    if (highlighted.has(`${col},${row}`) && record) cells += `<rect x="${px + .5}" y="${py + .5}" width="${size - 1}" height="${size - 1}" rx="2" fill="none" stroke="${colour}" stroke-width="2"/>`;
    if (spotlight && key(spotlight) === `${col},${row}`) cells += `<rect x="${px - 3}" y="${py - 3}" width="${size + 6}" height="${size + 6}" rx="4" fill="none" stroke="${known.has(key(spotlight)) ? '#fcf1ce' : '#8a9b9e'}" stroke-width="2.5" stroke-dasharray="${known.has(key(spotlight)) ? 'none' : '4 5'}"/>`;
  }
  return { html: `<g>${cells}</g>`, width, height, cell: size, point: record => ({ x: x + (record.x + .5) * size, y: y + (map.height - record.y - .5) * size }) };
}

/** A small existing inset can keep the same coordinate marked before and after delivery. */
export function recordMemorySVG(map, known, colour = C.lander, spotlight = null) {
  const width = map.width * 18, height = map.height * 18;
  return `<svg viewBox="-5 -5 ${width + 10} ${height + 10}" role="img" aria-label="Stored records; the outlined coordinate is ${spotlight ? escape(key(spotlight)) : 'the current example'}">${mapPanel(map, known, 0, 0, width, colour, [], spotlight).html}</svg>`;
}

const wrap = (kind, contents, opacity = 1) => `<svg viewBox="0 0 1920 1080" class="communication-diagram" role="img" aria-label="${kind}" style="overflow:visible"><g opacity="${opacity}">${contents}</g></svg>`;
const panel = (x, y, width, height) => `<rect x="${x}" y="${y}" width="${width}" height="${height}" rx="12" fill="#061117" fill-opacity=".92" stroke="#a5c9bf" stroke-opacity=".19"/>`;

/**
 * Derive one teaching packet without reconstructing or inventing simulator state.
 * Exposed for deterministic checks and other views of the same demonstration.
 */
export function packetLesson(info, timing = {}) {
  const story = info.story || timing.story;
  const event = eventsWithTransfers(story)[0] || info.active;
  const frame = event?.frame, transfer = frame?.transfers[0];
  if (!frame || !transfer) return null;
  const before = recipientMap(frame, transfer.recipient), after = recipientMap(frame, transfer.recipient, true);
  const source = frame.before.rovers[transfer.sender];
  const sent = source.sent.get(transfer.recipient) || new Set();
  const queue = [...source.known.values()].filter(record => !sent.has(key(record))).sort((a, b) => a.learned - b.learned || a.y - b.y || a.x - b.x);
  return { event, frame, transfer, before, after, source, queue, duplicate: transfer.packet.find(record => before.has(key(record))), fresh: transfer.packet.filter(record => !before.has(key(record))) };
}

/**
 * Optional timing cues: showAt, detailAt, orderAt, duplicateAt, historyAt, fadeAt.
 * Packet arrival is always taken from the authoritative storyboard event.
 */
export function packetSVG(info, time, timing = {}) {
  const lesson = packetLesson(info, timing);
  if (!lesson) return '';
  const { event, frame, transfer, before, after, source, queue, duplicate, fresh } = lesson;
  const arrival = event.at + event.length, delivered = time >= arrival;
  const detailAt = timing.detailAt ?? 1, orderAt = timing.orderAt ?? 5;
  const duplicateAt = timing.duplicateAt ?? arrival + 1.5, historyAt = timing.historyAt ?? arrival + 7;
  const colour = C.rover[transfer.sender], targetColour = recipientColour(transfer.recipient);
  const opacity = ramp(time, timing.showAt ?? 0, (timing.showAt ?? 0) + 1.3) * (timing.fadeAt === undefined ? 1 : 1 - ramp(time, timing.fadeAt, timing.fadeAt + 1.3));
  const showDetail = ramp(time, detailAt, detailAt + 1.2), showOrder = ramp(time, orderAt, orderAt + 1.2);
  const showDuplicate = duplicate ? ramp(time, duplicateAt, duplicateAt + .7) : 0;
  const sourceMap = mapPanel(info.map, source.known, 1268, 145, 248, colour);
  const receiver = mapPanel(info.map, delivered ? after : before, 1582, 368, 248, targetColour, delivered ? fresh : [], showDuplicate > .05 ? duplicate : null);
  let contents = panel(1234, 82, 632, 634);
  contents += text(1268, 122, `R${transfer.sender + 1}`, colour, 27);
  contents += sourceMap.html;
  // Read only three concrete records. Ellipsis indicates the remaining records;
  // the packet below still draws every real record, including duplicate entries.
  const samples = [...new Set([transfer.packet[0], transfer.packet.find(record => !before.has(key(record))), transfer.packet.at(-1)].filter(Boolean))];
  contents += `<g opacity="${showDetail}">` + text(1572, 163, '(x, y) · label', '#a1b8b3', 21);
  samples.forEach((record, i) => { const y = 205 + i * 39; contents += tileSymbol(record, 1568, y - 21, 25, colour) + text(1607, y, `(${record.x}, ${record.y})`, '#e1eee5', 24) + text(1719, y, record.label, '#b3ccc2', 22); });
  contents += '</g>';
  contents += `<g opacity="${showOrder}">` + text(1268, 347, 'oldest →', '#a9c0b7', 23) + text(1508, 347, `${transfer.packet.length} / 16`, '#e0dbc1', 24, 'text-anchor="end"') + text(1706, 347, recipientName(transfer.recipient), targetColour, 27, 'text-anchor="middle"');
  const packetX = 1268, packetY = 368, packetSize = 49;
  for (let i = 0; i < 16; i++) {
    const record = transfer.packet[i], x = packetX + (i % 4) * packetSize, y = packetY + Math.floor(i / 4) * packetSize;
    contents += tileSymbol(record, x, y, packetSize, colour, record ? 1 : .36);
    if (record && record.learned < (transfer.packet.find(r => r.learned >= 0)?.learned ?? Infinity)) contents += line(`M${x + 8} ${y + 39}H${x + 40}`, '#fff0cb', 1.5, 'opacity=".65"');
    if (showDuplicate && record === duplicate) contents += `<rect x="${x - 2}" y="${y - 2}" width="${packetSize + 4}" height="${packetSize + 4}" rx="5" fill="none" stroke="#f3ddaa" stroke-width="2.5" opacity="${showDuplicate}"/>`;
  }
  contents += arrow(1488, 466, 1562, targetColour, .7) + receiver.html;
  contents += text(1706, 556, delivered && showDuplicate < .05 ? `+${fresh.length}` : '', targetColour, 27, 'text-anchor="middle"');
  contents += '</g>';
  // The duplicate already exists in `before`. Pulse that exact coordinate; the
  // map is never refilled and its count never increases during this explanation.
  if (duplicate && showDuplicate > 0) {
    const point = receiver.point(duplicate), pulse = Math.sin(clamp((time - duplicateAt) / 3) * Math.PI);
    contents += `<g opacity="${showDuplicate}"><circle cx="${point.x}" cy="${point.y}" r="${receiver.cell * .63 + pulse * 8}" fill="none" stroke="#efd5a3" stroke-width="2" opacity="${1 - pulse * .35}"/>${text(1582, 600, `(${duplicate.x}, ${duplicate.y})`, '#e9d6af', 23)}${text(1830, 600, '+0', '#e9d6af', 27, 'text-anchor="end"')}</g>`;
  }
  // Same retained source copy, two independent recipient histories.
  const history = ramp(time, historyAt, historyAt + 1);
  const existingL = source.sent.get('L') || new Set();
  const retainsL = transfer.packet.some(record => !existingL.has(key(record)));
  contents += `<g opacity="${history}">${text(1268, 673, `R${transfer.sender + 1}`, colour, 25)}${line('M1318 665h46m0 0v-23h188m-10-7 10 7-10 7', targetColour, 2.5)}${text(1568, 650, recipientName(transfer.recipient), targetColour, 24)}${text(1816, 650, delivered ? '✓' : '', targetColour, 28, 'text-anchor="end"')}${line('M1364 665v26h188m-10-7 10 7-10 7', C.lander, 2.5, `opacity="${retainsL ? .9 : .25}"`)}${text(1568, 699, 'Lander', C.lander, 24)}${retainsL ? '<rect x="1798" y="678" width="17" height="19" rx="2" fill="none" stroke="#e5c792" stroke-width="2"/>' : ''}</g>`;
  return wrap('Actual outgoing packet, oldest records first, with coordinate merging and recipient-specific history', contents, opacity);
}

export function relayLesson(info, timing = {}) {
  const events = eventsWithTransfers(info.story || timing.story);
  const peer = events.find(event => event.frame.transfers.some(transfer => transfer.recipient !== 'L'));
  if (!peer) return null;
  const handoff = peer.frame.transfers.find(transfer => transfer.recipient !== 'L');
  const relay = Number(handoff.recipient);
  const lander = events.find(event => event.at >= peer.at + peer.length && event.frame.transfers.some(transfer => transfer.sender === relay && transfer.recipient === 'L'));
  const forward = lander?.frame.transfers.find(transfer => transfer.sender === relay && transfer.recipient === 'L');
  const newRecords = handoff.packet.filter(record => !peer.frame.before.rovers[relay].known.has(key(record)));
  const spotlight = newRecords.find(record => forward?.packet.some(candidate => key(candidate) === key(record)) && !lander.frame.before.lander.has(key(record)));
  return { peer, handoff, relay, lander, forward, newRecords, spotlight };
}

/** Both maps remain visible throughout. Only the addressed map changes at arrival. */
export function relaySVG(info, time, timing = {}) {
  const lesson = relayLesson(info, timing);
  if (!lesson) return '';
  const { peer, handoff, relay, lander, forward, newRecords, spotlight } = lesson;
  const peerDone = time >= peer.at + peer.length;
  const landerDone = lander && time >= lander.at + lander.length;
  // Use the sampled state. No hypothetical receiver updates are painted ahead
  // of the same event that updates the world and the shared simulator snapshots.
  const peerKnown = info.shown.rovers[relay].known, landerKnown = info.shown.lander;
  const left = mapPanel(info.map, peerKnown, 1260, 170, 264, C.rover[relay], peerDone ? newRecords : [], spotlight);
  const right = mapPanel(info.map, landerKnown, 1562, 170, 264, C.lander, landerDone ? forward.packet : [], spotlight);
  const opacity = ramp(time, timing.showAt ?? 0, (timing.showAt ?? 0) + 1.2) * (timing.fadeAt === undefined ? 1 : 1 - ramp(time, timing.fadeAt, timing.fadeAt + 1.5));
  const mapFocus = .28 + .72 * ramp(time, (timing.focusAt ?? peer.at) - .8, (timing.focusAt ?? peer.at) + .8);
  let contents = panel(1230, 82, 632, 540);
  // During “this explorer”, the actual rover in the world takes visual priority.
  // Receiver maps become prominent when the first transmission begins.
  contents += `<g opacity="${mapFocus}">` + text(1260, 133, `R${relay + 1}`, C.rover[relay], 28) + text(1826, 133, 'Lander', C.lander, 28, 'text-anchor="end"');
  contents += left.html + right.html;
  if (spotlight) {
    contents += text(1544, 404, `(${spotlight.x}, ${spotlight.y})`, '#ecdfbd', 24, 'text-anchor="middle"');
    const a = left.point(spotlight), b = right.point(spotlight);
    const peerPulse = peerDone ? 1 - ramp(time, peer.at + peer.length, peer.at + peer.length + 3) : 0;
    const landerPulse = landerDone ? 1 - ramp(time, lander.at + lander.length, lander.at + lander.length + 3) : 0;
    for (const [point, pulse] of [[a, peerPulse], [b, landerPulse]]) if (pulse > 0) contents += `<circle cx="${point.x}" cy="${point.y}" r="${left.cell * .65 + (1 - pulse) * 15}" fill="none" stroke="#fff0c9" stroke-width="2.5" opacity="${pulse}"/>`;
  }
  contents += '</g>';
  const phaseRow = (event, y, label, senderName, receiverName, colour, done) => {
    if (!event) return '';
    const progress = ramp(time, event.at, event.at + event.length), alpha = time >= event.at ? 1 : .35;
    let html = `<g opacity="${alpha}">${text(1260, y + 7, label, '#b6c9be', 24)}${text(1356, y + 7, senderName, colour, 25)}${arrow(1410, y, 1650, colour, .4)}${text(1690, y + 7, receiverName, recipientColour(event.frame.transfers[0].recipient), 25)}`;
    html += line(`M1410 ${y}H${1410 + 240 * progress}`, colour, 3);
    if (progress > 0 && progress < 1) html += `<rect x="${1404 + 240 * progress}" y="${y - 6}" width="12" height="12" rx="2" fill="${colour}"/>`;
    html += done ? text(1816, y + 7, '✓', colour, 28, 'text-anchor="end"') : '';
    return html + '</g>';
  };
  contents += phaseRow(peer, 477, 't', `R${handoff.sender + 1}`, `R${relay + 1}`, C.rover[handoff.sender], peerDone);
  contents += phaseRow(lander, 552, 't + 1', `R${relay + 1}`, 'Lander', C.rover[relay], landerDone);
  return wrap('Two consecutive relay steps: first the teammate map changes, then the same record reaches the lander', contents, opacity);
}

/**
 * The chosen cell must be absent from both receiving maps before their own
 * addressed deliveries. Initially shared cells can never become the spotlight.
 */
export function missionMemoryLesson(info, timing = {}) {
  const lesson = relayLesson(info, timing);
  if (!lesson?.spotlight || !lesson.lander) return null;
  const { peer, relay, lander, spotlight } = lesson, recordKey = key(spotlight);
  if (peer.frame.before.rovers[relay].known.has(recordKey) || peer.frame.before.lander.has(recordKey) || lander.frame.before.lander.has(recordKey)) return null;
  return { ...lesson, recordKey, peerKnown: info.shown.rovers[relay].known, landerKnown: info.shown.lander };
}

/**
 * Mission memory begins with the lander alone. At `peerAt`, the same lander map
 * slides right while the teammate map appears on the left. `landerAt` shifts
 * emphasis to the lander; all actual fills still use the sampled simulator.
 * Optional cues: showAt, peerAt, landerAt, spotlightAt, fadeAt.
 */
export function missionMemorySVG(info, time, timing = {}) {
  const lesson = missionMemoryLesson(info, timing);
  if (!lesson) return '';
  const { peer, handoff, relay, lander, forward, newRecords, spotlight, recordKey, peerKnown, landerKnown } = lesson;
  const peerAt = timing.peerAt ?? peer.at, landerAt = timing.landerAt ?? lander.at;
  const paired = ramp(time, peerAt, peerAt + .9), landerFocus = ramp(time, landerAt, landerAt + .65);
  const showSpotlight = time >= (timing.spotlightAt ?? peerAt);
  const peerDone = time >= peer.at + peer.length, landerDone = time >= lander.at + lander.length;
  const opacity = ramp(time, timing.showAt ?? 0, (timing.showAt ?? 0) + 1.1) * (timing.fadeAt === undefined ? 1 : 1 - ramp(time, timing.fadeAt, timing.fadeAt + 1.2));
  const leftX = 380, leftY = 182, leftWidth = 450;
  const landerX = 660 + (1090 - 660) * paired, landerY = 164 + 18 * paired, landerWidth = 600 - 150 * paired;
  const left = mapPanel(info.map, peerKnown, leftX, leftY, leftWidth, C.rover[relay], peerDone ? newRecords : [], showSpotlight ? spotlight : null);
  const right = mapPanel(info.map, landerKnown, landerX, landerY, landerWidth, C.lander, landerDone ? forward.packet : [], showSpotlight ? spotlight : null);
  const leftOpacity = paired * (1 - .38 * landerFocus), rightOpacity = 1 - .38 * paired * (1 - landerFocus);
  let contents = `<rect x="292" y="88" width="1336" height="666" rx="16" fill="#061117" fill-opacity=".92" stroke="#a5c9bf" stroke-opacity=".15"/>`;
  contents += `<g data-map-owner="R${relay + 1}" data-record="${recordKey}" data-record-known="${peerKnown.has(recordKey)}" opacity="${leftOpacity}">${text(leftX + leftWidth / 2, 143, `R${relay + 1}`, C.rover[relay], 30, 'text-anchor="middle"')}${left.html}</g>`;
  contents += `<g data-map-owner="L" data-record="${recordKey}" data-record-known="${landerKnown.has(recordKey)}" opacity="${rightOpacity}">${text(landerX + landerWidth / 2, 125 + 18 * paired, 'Lander', C.lander, 30, 'text-anchor="middle"')}${right.html}</g>`;
  // Only a coordinate is needed: the same outlined cell links the two memories.
  contents += `<g opacity="${showSpotlight ? 1 : 0}">${text(960, 610 - 35 * paired, `(${spotlight.x}, ${spotlight.y})`, '#ecdfbd', 27, 'text-anchor="middle"')}</g>`;
  const pulse = (map, event, colour) => {
    const progress = ramp(time, event.at + event.length, event.at + event.length + 2.5);
    if (time < event.at + event.length || progress >= 1) return '';
    const point = map.point(spotlight);
    return `<circle cx="${point.x}" cy="${point.y}" r="${map.cell * .63 + progress * 18}" fill="none" stroke="${colour}" stroke-width="3" opacity="${1 - progress}"/>`;
  };
  contents += `<g opacity="${paired}">${pulse(left, peer, C.rover[relay])}${pulse(right, lander, C.lander)}</g>`;
  const link = (event, x1, x2, colour) => {
    const progress = ramp(time, event.at, event.at + event.length), done = time >= event.at + event.length;
    let html = arrow(x1, 658, x2, colour, .25) + line(`M${x1} 658H${x1 + (x2 - x1) * progress}`, colour, 3);
    if (progress > 0 && progress < 1) html += tileSymbol(spotlight, x1 + (x2 - x1) * progress - 11, 647, 22, colour);
    if (done) html += text((x1 + x2) / 2, 705, '✓', colour, 28, 'text-anchor="middle"');
    return html;
  };
  contents += `<g opacity="${paired}">${text(342, 666, `R${handoff.sender + 1}`, C.rover[handoff.sender], 26)}${text(605, 666, `R${relay + 1}`, C.rover[relay], 26, 'text-anchor="middle"')}${text(1535, 666, 'Lander', C.lander, 26, 'text-anchor="end"')}${link(peer, 397, 556, C.rover[handoff.sender])}${link(lander, 660, 1390, C.rover[relay])}</g>`;
  return wrap('The teammate map changes after a peer handoff; the lander changes only after its addressed delivery', contents, opacity);
}
