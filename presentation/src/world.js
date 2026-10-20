import * as THREE from 'three';
import { canContact as contact, visibleCells as visible, directions, key } from './rules.js';
import { makeEpisode } from './simulation.js';

const C = { paper: 0xeeeae2, ground: 0xc7c4ba, dark: 0x34484c, orange: 0xe37951, teal: 0x488f8c, gold: 0xc7a85d };
export const example = { width: 12, height: 8, lander: [1, 1], rovers: [[5, 1], [9, 4], [2, 5]], hazards: [[7, 6], [8, 6], [8, 5]], pois: [[10, 1], [10, 2], [11, 1]] };

// Segment-box intersection includes corner contacts, matching the proposal.
export function touchesCell(a, b, x, y) {
  let lo = 0, hi = 1;
  for (const [start, end, min, max] of [[a[0], b[0], x - .5, x + .5], [a[1], b[1], y - .5, y + .5]]) {
    const d = end - start;
    if (Math.abs(d) < 1e-9) { if (start < min || start > max) return false; }
    else { const p = (min - start) / d, q = (max - start) / d; lo = Math.max(lo, Math.min(p, q)); hi = Math.min(hi, Math.max(p, q)); }
    if (lo > hi) return false;
  }
  return true;
}
export function clearLine(a, b, hazards, includeTarget = false) {
  return !hazards.some(([x, y]) => (!(!includeTarget && b[0] === x && b[1] === y)) && touchesCell(a, b, x, y));
}
export function canContact(a, b, hazards = example.hazards, range = 6) {
  return Math.abs(a[0] - b[0]) <= range && Math.abs(a[1] - b[1]) <= range && clearLine(a, b, hazards, true);
}
export function visibleCells(position, direction, width, height, hazards, range = 4) {
  const result = [position];
  const [dx, dy] = direction;
  for (let f = 1; f <= range; f++) for (let l = -f; l <= f; l++) {
    const target = [position[0] + dx * f - dy * l, position[1] + dy * f + dx * l];
    if (target[0] >= 0 && target[0] < width && target[1] >= 0 && target[1] < height && clearLine(position, target, hazards)) result.push(target);
  }
  return result;
}

export class LunarWorld {
  constructor(host) {
    this.host = host;
    this.scene = new THREE.Scene();
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.6));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setClearColor(C.paper, 0);
    host.append(this.renderer.domElement);
    this.labels = document.createElement('div'); this.labels.className = 'world-labels'; host.append(this.labels);
    this.camera = new THREE.OrthographicCamera(-9, 9, 7, -7, .1, 120);
    this.camera.position.set(15, 19, 22); this.camera.lookAt(0, 0, 0);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8f9a9b, 3));
    const sun = new THREE.DirectionalLight(0xfff5dc, 5);
    sun.position.set(-9, 16, 7); sun.castShadow = true; sun.shadow.mapSize.set(1536, 1536);
    Object.assign(sun.shadow.camera, { left: -14, right: 14, top: 14, bottom: -14, far: 65 });
    sun.shadow.normalBias = .035; sun.shadow.bias = -.0002; this.scene.add(sun);
    this.group = new THREE.Group(); this.scene.add(this.group);
    this.observer = new ResizeObserver(() => this.resize()); this.observer.observe(host);
    this.materials = new Map(); this.sceneName = ''; this.phase = 0;
    this.reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.resize();
  }
  mat(color, extra = {}) { const key = `${color}-${JSON.stringify(extra)}`; if (!this.materials.has(key)) this.materials.set(key, new THREE.MeshStandardMaterial({ color, roughness: .8, ...extra })); return this.materials.get(key); }
  mesh(geometry, material, parent = this.group, pos = [0, 0, 0]) { const m = new THREE.Mesh(geometry, material); m.position.set(...pos); m.castShadow = true; m.receiveShadow = true; parent.add(m); return m; }
  box(size, color, parent, pos) { return this.mesh(new THREE.BoxGeometry(...size), this.mat(color), parent, pos); }
  coord(x, y, elevation = .1) { return new THREE.Vector3(x - this.map.width / 2 + .5, elevation, this.map.height / 2 - y - .5); }
  label(text, position, className = '') { const el = document.createElement('span'); el.className = `world-label ${className}`; el.textContent = text; this.labels.append(el); this.labelItems.push({ el, position }); return el; }
  clear() {
    this.group.traverse(object => { if (object.geometry) object.geometry.dispose(); });
    this.group.clear(); this.labels.replaceChildren(); this.labelItems = []; this.links = []; this.rovers = []; this.highlights = [];
  }
  rover(color) {
    const r = new THREE.Group();
    this.box([.68, .23, .88], 0xe7e6de, r, [0, .38, 0]);
    this.box([.71, .08, .74], color, r, [0, .54, 0]);
    this.box([.6, .025, .52], C.dark, r, [0, .592, .03]);
    for (let x = -1; x <= 1; x++) this.box([.009, .006, .5], 0x849b9c, r, [x * .17, .608, .03]);
    this.box([.58, .006, .009], 0x849b9c, r, [0, .608, .03]);
    for (const x of [-.43, .43]) for (const z of [-.3, .3]) {
      const w = this.mesh(new THREE.CylinderGeometry(.19, .19, .16, 14), this.mat(0x354346), r, [x, .23, z]); w.rotation.z = Math.PI / 2;
      const hub = this.mesh(new THREE.CylinderGeometry(.065, .065, .17, 12), this.mat(0x9ba49e), r, [x, .23, z]); hub.rotation.z = Math.PI / 2;
    }
    this.box([.06, .45, .06], C.dark, r, [0, .8, -.2]);
    this.box([.25, .14, .16], 0xe8e8e0, r, [0, 1.02, -.2]);
    for (const x of [-.065, .065]) this.mesh(new THREE.SphereGeometry(.045, 12, 8), this.mat(C.dark), r, [x, 1.02, -.29]);
    this.box([.018, .47, .018], C.dark, r, [.23, .84, .22]);
    this.mesh(new THREE.SphereGeometry(.04, 10, 8), this.mat(color), r, [.23, 1.1, .22]);
    return r;
  }
  lander() {
    const l = new THREE.Group();
    this.mesh(new THREE.CylinderGeometry(.32, .49, .62, 8), this.mat(0xe4d7b3, { metalness: .35, roughness: .5 }), l, [0, .63, 0]);
    this.box([.78, .07, .62], 0xf1efe7, l, [0, .96, 0]);
    for (const x of [-1, 1]) for (const z of [-1, 1]) {
      const leg = this.box([.045, .65, .045], C.dark, l, [x * .43, .36, z * .38]); leg.rotation.z = x * .4;
      this.box([.24, .045, .2], C.dark, l, [x * .55, .055, z * .39]);
    }
    this.box([.04, .5, .04], C.dark, l, [0, 1.25, 0]);
    const dish = this.mesh(new THREE.ConeGeometry(.28, .16, 24, 1, true), this.mat(0xf8f6ed, { side: THREE.DoubleSide }), l, [0, 1.52, 0]);
    dish.rotation.z = -.55; dish.rotation.x = .4;
    return l;
  }
  terrain() {
    const { width, height, hazards, pois } = this.map;
    this.box([width + .24, .32, height + .24], 0xbcbcaf, this.group, [0, -.18, 0]);
    this.tiles = new Map();
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const p = this.coord(x, y, .015);
      const tile = this.box([.955, .1, .955], ((x * 13 + y * 7) % 9 < 3) ? 0xd5d0c5 : 0xcecbc1, this.group, [p.x, p.y, p.z]);
      this.tiles.set(`${x},${y}`, tile);
    }
    for (const [x, y] of hazards) {
      const p = this.coord(x, y, .36);
      const rock = this.mesh(new THREE.DodecahedronGeometry(.58, 0), this.mat(0x65716d), this.group, [p.x, p.y, p.z]); rock.scale.set(.95, .8 + ((x + y) % 3) * .15, .88); rock.rotation.set(x, y, .2);
      const small = this.mesh(new THREE.DodecahedronGeometry(.18), this.mat(0x88918a), this.group, [p.x - .3, .16, p.z + .3]); small.rotation.x = x;
    }
    for (const [x, y] of pois) {
      const p = this.coord(x, y, .22);
      const crystal = this.mesh(new THREE.OctahedronGeometry(.21), this.mat(C.gold, { metalness: .1 }), this.group, [p.x, p.y, p.z]); crystal.scale.y = 1.5;
    }
    const floor = this.mesh(new THREE.PlaneGeometry(200, 200), new THREE.ShadowMaterial({ opacity: .075 }), this.group, [0, -.36, 0]); floor.rotation.x = -Math.PI / 2;
  }
  connection(a, b, color, phase = -1) {
    const from = this.coord(...a, 1.12), to = this.coord(...b, 1.3);
    const points = [];
    for (let i = 0; i <= 40; i++) { const p = from.clone().lerp(to, i / 40); p.y += Math.sin(i / 40 * Math.PI) * .9; points.push(p); }
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), new THREE.LineDashedMaterial({ color, dashSize: .13, gapSize: .11, transparent: true, opacity: .6 }));
    line.computeLineDistances(); this.group.add(line);
    const dot = this.mesh(new THREE.SphereGeometry(.105, 12, 10), this.mat(color, { emissive: color, emissiveIntensity: .25 }), this.group);
    this.links.push({ line, dot, from, to, phase });
  }
  setScene(name) {
    if (this.sceneName === name) return;
    this.sceneName = name; this.clear();
    this.episode = makeEpisode(name);
    this.map = this.episode.map;
    this.terrain();
    const l = this.lander(); l.position.copy(this.coord(...this.map.lander, .06)); this.group.add(l);
    this.label('L', this.coord(...this.map.lander, 1.95), 'lander-label');
    this.map.rovers.forEach((pos, i) => {
      const r = this.rover([C.orange, C.teal, C.gold][i]); r.position.copy(this.coord(...pos, .07));
      r.rotation.y = -pos[2] * Math.PI / 2; this.group.add(r); this.rovers.push(r);
      this.label(`R${i + 1}`, this.coord(...pos, 1.65), `rover-label rover-${i}`);
    });
    // A small fixed pool avoids rebuilding link geometry on animation frames.
    this.packetPool = Array.from({ length: 3 }, () => {
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(Array.from({ length: 30 }, () => new THREE.Vector3())), new THREE.LineDashedMaterial({ color: C.teal, dashSize: .13, gapSize: .1, transparent: true, opacity: .8 }));
      this.group.add(line);
      const dot = this.mesh(new THREE.SphereGeometry(.12, 12, 10), this.mat(C.teal, { emissive: C.teal, emissiveIntensity: .2 }), this.group);
      return { line, dot };
    });
    this.actionLabels = this.map.rovers.map((_, i) => this.label('', new THREE.Vector3(), 'action-label'));
    this.deliveryLabel = this.label('', new THREE.Vector3(), 'delivery-label');
    const angle = ['view', 'occlusion', 'knowledge', 'radio'].includes(name) ? [9, 23, 15] : [15, 19, 22]; this.camera.position.set(...angle); this.camera.lookAt(0, 0, 0);
    this.previousStep = -1;
    this.resize();
  }
  resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h); const aspect = w / h;
    const extent = Math.max(this.map?.width || 12, this.map?.height || 8) * .54;
    this.camera.left = -extent * aspect; this.camera.right = extent * aspect;
    this.camera.top = extent; this.camera.bottom = -extent; this.camera.updateProjectionMatrix();
  }
  render(time = 0) {
    const { frames, seconds } = this.episode;
    const stepIndex = Math.floor(time / seconds) % frames.length;
    const frame = frames[stepIndex], fraction = (time % seconds) / seconds;
    const smooth = x => { const p = Math.max(0, Math.min(1, x)); return p * p * (3 - 2 * p); };
    const motion = this.reduced ? (fraction > .6 ? 1 : 0) : smooth((fraction - .16) / .5);
    const shown = fraction >= .94 ? frame.after : frame.before;
    this.rovers.forEach((model, i) => {
      const a = frame.before.rovers[i], b = frame.after.rovers[i];
      const start = this.coord(a.x, a.y, .07), end = this.coord(b.x, b.y, .07);
      model.position.copy(start).lerp(end, motion);
      let rotation = b.heading - a.heading; if (rotation > 2) rotation -= 4; if (rotation < -2) rotation += 4;
      model.rotation.y = -(a.heading + rotation * motion) * Math.PI / 2;
      const result = b.result;
      if (result && result !== 'moved' && frame.actions[i] === 'forward' && !this.reduced) model.position.addScaledVector(new THREE.Vector3(...[directions[a.heading][0], 0, -directions[a.heading][1]]), Math.sin(motion * Math.PI) * .1);
      this.labelItems[i + 1].position.copy(model.position).add(new THREE.Vector3(0, 1.6, 0));
      const description = result && result !== 'moved' ? result : frame.actions[i].startsWith('send:') ? `send to ${frame.actions[i].slice(5) === 'L' ? 'L' : 'R' + (Number(frame.actions[i].slice(5)) + 1)}` : frame.actions[i] === 'continue' ? 'sending' : frame.actions[i];
      this.actionLabels[i].textContent = description;
      this.actionLabels[i].style.opacity = fraction < .92 ? '1' : '.4';
      this.labelItems.find(item => item.el === this.actionLabels[i]).position.copy(model.position).add(new THREE.Vector3(0, -.25, .38));
    });
    const mapScenes = ['view', 'occlusion', 'knowledge', 'turns', 'assumptions'];
    const rover = shown.rovers[0];
    const lit = new Set((fraction > .65 ? frame.after.rovers[0].visible : frame.before.rovers[0].visible).map(key));
    for (const [k, tile] of this.tiles) {
      let color = ((Number(k.split(',')[0]) * 13 + Number(k.split(',')[1]) * 7) % 9 < 3) ? 0xd5d0c5 : 0xcecbc1;
      if (mapScenes.includes(this.sceneName)) color = lit.has(k) ? 0x78a8a0 : rover.known.has(k) ? 0xb5c9bf : 0xcecbc1;
      if (this.sceneName === 'radio') { const p = k.split(',').map(Number); if (contact(p, this.map.lander, this.map.hazards)) color = 0xa8c3b5; }
      if (this.sceneName === 'start' && new Set([key(this.map.lander), ...this.map.rovers.map(key)]).has(k)) color = 0xe6b78b;
      tile.material = this.mat(color);
    }
    this.packetPool.forEach((pool, i) => {
      const transfer = frame.transfers[i]; pool.line.visible = pool.dot.visible = !!transfer;
      if (!transfer) return;
      const sender = this.rovers[transfer.sender];
      const from = sender.position.clone().add(new THREE.Vector3(0, 1.1, 0));
      const to = transfer.recipient === 'L' ? this.coord(...this.map.lander, 1.5) : this.rovers[Number(transfer.recipient)].position.clone().add(new THREE.Vector3(0, 1.1, 0));
      const attrs = pool.line.geometry.attributes.position;
      for (let j = 0; j < 30; j++) { const p = from.clone().lerp(to, j / 29); p.y += Math.sin(j / 29 * Math.PI) * .8; attrs.setXYZ(j, p.x, p.y, p.z); }
      attrs.needsUpdate = true; pool.line.computeLineDistances();
      const progress = transfer.total > 1 ? ((transfer.total - transfer.remaining) + fraction) / transfer.total : smooth((fraction - .18) / .76);
      pool.dot.position.copy(from).lerp(to, progress); pool.dot.position.y += Math.sin(progress * Math.PI) * .8;
      pool.dot.visible = fraction >= .18 && fraction < .97;
    });
    const received = frame.transfers.find(t => t.delivered);
    this.deliveryLabel.textContent = fraction > .94 && received ? received.recipient === 'L' ? 'Lander map updated' : `R${Number(received.recipient) + 1} received records` : '';
    if (received) this.labelItems.find(item => item.el === this.deliveryLabel).position.copy(received.recipient === 'L' ? this.coord(...this.map.lander, 2.3) : this.rovers[Number(received.recipient)].position.clone().add(new THREE.Vector3(0, 2.1, 0)));
    for (const { el, position } of this.labelItems) {
      const screen = position.clone().project(this.camera);
      el.style.left = `${(screen.x * .5 + .5) * 100}%`; el.style.top = `${(-screen.y * .5 + .5) * 100}%`;
    }
    this.renderer.render(this.scene, this.camera);
    return { frame, shown, fraction, step: stepIndex + 1, stage: fraction < .18 ? 'Choose actions' : fraction < .68 ? 'Move and send' : fraction < .94 ? 'Finish the step' : 'Deliver records' };
  }
}
