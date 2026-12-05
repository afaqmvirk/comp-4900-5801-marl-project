// Replays recorded lunar-film-trace/1 missions in the film's visual language.
// render(tick) is a pure function of the tick: every pose, map state and effect
// is recomputed from precomputed per-cell and per-send timelines, so frames can
// be rendered in any order.
import * as THREE from 'three';
import { colours, surfaceTextures, makeModels, elevation, random, smooth, ramp } from './lunar-assets.js';
import { stroke } from './lunar-lines.js';

export const roverHues = ['#e5c18f', '#87cfc8', '#bdafe4'];
const BASE = import.meta.env.BASE_URL;
const INF = 1e9;
const clamp = THREE.MathUtils.clamp;
// Effect lengths in ticks. A mission of 512 ticks plays in 30-60 s, so a tick
// lasts two or three video frames and every effect must outlive several ticks.
const RING = 9, ARC = 8, TRAVEL = 4, GLOW = 14, ARRIVE = 6;
const RING_CAP = 48, ARC_CAP = 8192, DOT_CAP = 256, ARC_STEPS = 28, TRAIL_SAMPLES = 64, TRAIL_STEP = .25;
const hermite = (u, m0, m1) => { const u2 = u * u, u3 = u2 * u; return 3 * u2 - 2 * u3 + m0 * (u3 - 2 * u2 + u) + m1 * (u3 - u2); };

// Per-mission timelines. Lander knowledge is rebuilt from the sends rather than
// read from `delivered`, which lists target cells only: hazards light up too.
class Mission {
  constructor(trace) {
    const side = trace.side, N = side * side, frames = trace.frames, T = frames.length, R = trace.start.pos.length;
    const dirs = trace.directions || [[0, -1], [1, 0], [0, 1], [-1, 0]];
    Object.assign(this, { trace, side, N, T, R, horizon: trace.horizon || T, label: trace.label || trace.id || 'Mission', lander: trace.lander });
    const P = this.P = new Int16Array((T + 1) * R * 2), H = this.H = new Int8Array((T + 1) * R);
    const put = (k, pos, heading) => { for (let r = 0; r < R; r++) { P[(k * R + r) * 2] = pos[r][0]; P[(k * R + r) * 2 + 1] = pos[r][1]; H[k * R + r] = heading[r]; } };
    put(0, trace.start.pos, trace.start.heading);
    frames.forEach((f, k) => put(k, f.pos, f.heading));
    if (trace.end?.pos) put(T, trace.end.pos, trace.end.heading);
    else if (T) {
      const f = frames[T - 1];
      put(T, f.pos.map((p, r) => f.moved[r] ? [p[0] + dirs[f.heading[r]][0], p[1] + dirs[f.heading[r]][1]] : p),
        f.heading.map((h, r) => f.actions[r] === 0 ? (h + 3) % 4 : f.actions[r] === 1 ? (h + 1) % 4 : h));
    }
    // Motion per tick, with velocity continuity flags so straight runs glide.
    const n = T * R, moved = this.moved = new Uint8Array(n), turn = this.turn = new Int8Array(n), ease = this.ease = new Uint8Array(n * 2), cum = this.cum = new Float32Array((T + 1) * R);
    for (let k = 0; k < T; k++) for (let r = 0; r < R; r++) {
      const i = k * R + r, a = i * 2, b = (i + R) * 2, d = (H[i + R] - H[i] + 4) % 4;
      moved[i] = P[a] !== P[b] || P[a + 1] !== P[b + 1] ? 1 : 0; turn[i] = d === 3 ? -1 : d; cum[i + R] = cum[i] + moved[i];
    }
    for (let k = 0; k < T; k++) for (let r = 0; r < R; r++) {
      const i = k * R + r, prev = i - R, next = i + R;
      if (moved[i]) { ease[i * 2] = k > 0 && moved[prev] && H[prev] === H[i] ? 1 : 0; ease[i * 2 + 1] = k < T - 1 && moved[next] && H[next] === H[i] ? 1 : 0; }
      else if (turn[i]) { ease[i * 2] = k > 0 && turn[prev] === turn[i] ? 1 : 0; ease[i * 2 + 1] = k < T - 1 && turn[next] === turn[i] ? 1 : 0; }
    }
    // Knowledge. A send carries the sender's map as it was at the start of the tick.
    const cell = (x, y) => y * side + x, known = new Float32Array(R * N).fill(INF), own = new Float32Array(R * N).fill(INF);
    const landerAt = this.landerAt = new Float32Array(N).fill(INF), relayed = this.relayed = new Uint8Array(N);
    const base = [cell(...trace.lander), ...trace.start.pos.map(p => cell(...p))];
    for (const c of base) { landerAt[c] = 0; for (let r = 0; r < R; r++) known[r * N + c] = 0; }
    (trace.initial_seen || []).forEach((cells, r) => cells.forEach(c => { known[r * N + c] = 0; own[r * N + c] = 0; }));
    const fresh = new Int32Array(N), stamp = new Int32Array(N).fill(-1), sends = this.sends = [];
    frames.forEach((f, k) => {
      const tick = k + 1, start = tick - 1, uploads = f.sends.filter(s => s.to_lander);
      let count = 0;
      for (const s of uploads) { const o = s.from * N; for (let c = 0; c < N; c++) if (known[o + c] <= start && landerAt[c] === INF && stamp[c] !== tick) { stamp[c] = tick; fresh[count++] = c; } }
      for (let j = 0; j < count; j++) { const c = fresh[j]; landerAt[c] = tick; relayed[c] = uploads.every(s => own[s.from * N + c] > start) ? 1 : 0; }
      for (const s of f.sends) {
        // Relayed cells carried by this upload, counted by the rover that first saw them.
        const finders = new Array(R).fill(0);
        let carried = 0, relays = 0;
        if (s.to_lander) for (let j = 0; j < count; j++) {
          const c = fresh[j];
          if (known[s.from * N + c] > start) continue;
          carried++;
          if (!relayed[c]) continue;
          relays++;
          let best = INF, who = -1; for (let r = 0; r < R; r++) if (own[r * N + c] < best) { best = own[r * N + c]; who = r; }
          if (who >= 0) finders[who]++;
        }
        sends.push({ tick, from: s.from, toLander: !!s.to_lander, to: s.to || [], useful: !!s.useful, carried, relays, finders: finders.map((v, r) => [r, v]).filter(([, v]) => v).sort((a, b) => b[1] - a[1]).map(([r]) => r) });
      }
      f.received.forEach((cells, r) => cells.forEach(c => { if (known[r * N + c] > tick) known[r * N + c] = tick; }));
      f.seen.forEach((cells, r) => cells.forEach(c => { if (known[r * N + c] > tick) known[r * N + c] = tick; if (own[r * N + c] > tick) own[r * N + c] = tick; }));
    });
    // Ground a rover holds but the lander lacks is tinted by the rover that found it.
    this.finder = new Int8Array(N).fill(-1); this.foundAt = new Float32Array(N).fill(INF);
    for (let c = 0; c < N; c++) for (let r = 0; r < R; r++) if (own[r * N + c] < this.foundAt[c]) { this.foundAt[c] = own[r * N + c]; this.finder[c] = r; }
    this.coverage = new Float32Array(T + 1); frames.forEach((f, k) => this.coverage[k + 1] = f.coverage);
    this.hazards = []; this.pois = [];
    trace.terrain.forEach((row, y) => row.forEach((v, x) => { if (v === 1) this.hazards.push(cell(x, y)); if (v === 2) this.pois.push(cell(x, y)); }));
  }
  pose(r, tau, out) {
    const T = this.T, R = this.R;
    tau = clamp(tau, 0, T);
    const k = Math.max(0, Math.min(Math.floor(tau), T - 1)), u = T ? tau - k : 0, i = k * R + r, a = i * 2, b = (i + R) * 2;
    let x = this.P[a], y = this.P[a + 1], angle = this.H[i], dist = this.cum[i];
    if (T && this.moved[i]) { const s = hermite(u, this.ease[i * 2], this.ease[i * 2 + 1]); x += (this.P[b] - this.P[a]) * s; y += (this.P[b + 1] - this.P[a + 1]) * s; dist += s; }
    else if (T && this.turn[i]) angle += this.turn[i] * hermite(u, this.ease[i * 2], this.ease[i * 2 + 1]);
    out.x = x; out.y = y; out.angle = angle; out.dist = dist;
    return out;
  }
  coverageAt(tau) {
    const t = clamp(tau, 0, this.T), k = Math.min(Math.floor(t), this.T - 1);
    if (k < 0) return 0;
    return THREE.MathUtils.lerp(this.coverage[k], this.coverage[k + 1], smooth(t - k));
  }
  // Index of the first send whose effects can still be visible at tau.
  firstSend(tau, span) {
    const after = tau + 1 - span;
    let lo = 0, hi = this.sends.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (this.sends[mid].tick <= after) lo = mid + 1; else hi = mid; }
    return lo;
  }
}

const KNOW_HEAD = `uniform sampler2D uLit; uniform sampler2D uKnown; uniform float uSide; uniform vec2 uOrigin;
uniform float uFog; uniform float uKnownLevel; uniform float uLitLevel; uniform vec3 uGlowColour; uniform vec3 uRelayColour;
varying vec3 vKnow;
`;
// Sharpened bilinear: crisp tile edges from one filtered fetch.
const GROUND_COLOUR = `
vec2 kc = vKnow.xz - uOrigin;
vec2 kq = kc - 0.5; vec2 ki = floor(kq);
vec2 kuv = (ki + 0.5 + smoothstep(0.36, 0.64, kq - ki)) / uSide;
vec4 kL = texture2D(uLit, kuv); vec4 kK = texture2D(uKnown, kuv);
vec2 kd = min(kc, vec2(uSide) - kc); float kEdge = min(kd.x, kd.y);
float kIn = smoothstep(-0.04, 0.04, kEdge);
float kLit = kL.r * kIn; float kKnown = kK.a * kIn;
vec3 kTint = kK.rgb / max(kK.a, 0.004);
float kFar = 1.0 - smoothstep(0.0, uSide * 0.45, -kEdge);
float kLevel = mix(mix(uFog * 0.55 * kFar, uFog, kIn), uKnownLevel, kKnown);
kLevel = mix(kLevel, uLitLevel, kLit);
vec3 kHue = mix(mix(vec3(0.84, 0.9, 1.0), kTint * 1.25, kKnown), vec3(1.05, 1.0, 0.93), kLit);
kHue *= mix(1.0, 0.72, kL.a * kIn);
vec2 kg = abs(fract(kc) - 0.5);
float kLine = 1.0 - smoothstep(0.0, 1.2 * fwidth(kc.x), 0.5 - max(kg.x, kg.y));
diffuseColor.rgb *= kLevel * kHue * (1.0 - 0.13 * kLine * kLit * kIn);
`;
const GROUND_EMISSIVE = `
totalEmissiveRadiance += kIn * (uGlowColour * kL.g + uRelayColour * kL.b) + kTint * kKnown * 0.03;
`;
const INSTANCE_COLOUR = `
vec2 kc = vKnow.xz - uOrigin;
vec2 kuv = (floor(kc) + 0.5) / uSide;
vec4 kL = texture2D(uLit, kuv); vec4 kK = texture2D(uKnown, kuv);
float kLit = kL.r; float kKnown = kK.a;
vec3 kTint = kK.rgb / max(kK.a, 0.004);
float kLevel = mix(mix(uFog * 1.6, uKnownLevel, kKnown), 1.0, kLit);
vec3 kHue = mix(mix(vec3(0.80, 0.88, 1.0), kTint * 1.25, kKnown), vec3(1.0), kLit);
diffuseColor.rgb *= kLevel * kHue;
`;
function patchKnowledge(material, uniforms, mode) {
  const instanced = mode !== 'ground';
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = 'varying vec3 vKnow;\n' + shader.vertexShader.replace('#include <project_vertex>', `#include <project_vertex>
      ${instanced ? 'vKnow = (modelMatrix * instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0)).xyz;' : 'vKnow = (modelMatrix * vec4(transformed, 1.0)).xyz;'}`);
    shader.fragmentShader = KNOW_HEAD + shader.fragmentShader
      .replace('#include <color_fragment>', `#include <color_fragment>\n${instanced ? INSTANCE_COLOUR : GROUND_COLOUR}`)
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>\n${mode === 'ground' ? GROUND_EMISSIVE : mode === 'beacon' ? 'totalEmissiveRadiance *= mix(0.03, 1.0, kLit);' : ''}`);
  };
  material.customProgramCacheKey = () => `replay-knowledge-${mode}`;
  return material;
}

// Camera-facing soft strips for radio arcs. One strip per arc never overlaps
// itself, so additive blending stays even (segment caps would bead).
class Ribbons {
  constructor(capacity) {
    this.capacity = capacity;
    this.pos = new Float32Array(capacity * 3); this.tint = new Float32Array(capacity * 4); this.across = new Float32Array(capacity); this.index = new Uint16Array(capacity * 3);
    const geo = this.geometry = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute('tint', new THREE.BufferAttribute(this.tint, 4).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute('across', new THREE.BufferAttribute(this.across, 1).setUsage(THREE.DynamicDrawUsage));
    geo.setIndex(new THREE.BufferAttribute(this.index, 1).setUsage(THREE.DynamicDrawUsage));
    this.mesh = new THREE.Mesh(geo, new THREE.ShaderMaterial({
      vertexShader: `attribute vec4 tint; attribute float across; varying vec4 vTint; varying float vAcross;
void main(){ vTint = tint; vAcross = across; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `varying vec4 vTint; varying float vAcross;
void main(){
  float a = vTint.a * (1.0 - smoothstep(0.25, 1.0, abs(vAcross)));
  gl_FragColor = vec4(vTint.rgb, a);
  #include <colorspace_fragment>
}`,
      transparent: true, depthTest: false, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
    }));
    this.mesh.frustumCulled = false;
    this.side = new THREE.Vector3(); this.tangent = new THREE.Vector3(); this.view = new THREE.Vector3();
  }
  begin() { this.v = 0; this.i = 0; }
  // halfWidth(p) is in world units; colour(j) returns [r, g, b, a] for sample j.
  strip(points, eye, halfWidth, colour) {
    const n = points.length;
    if (this.v + n * 2 > this.capacity) return;
    for (let j = 0; j < n; j++) {
      const p = points[j], v = this.v;
      this.tangent.subVectors(points[Math.min(n - 1, j + 1)], points[Math.max(0, j - 1)]);
      this.side.crossVectors(this.tangent, this.view.subVectors(eye, p)).normalize().multiplyScalar(halfWidth(p));
      const [r, g, b, a] = colour(j);
      this.pos.set([p.x + this.side.x, p.y + this.side.y, p.z + this.side.z, p.x - this.side.x, p.y - this.side.y, p.z - this.side.z], v * 3);
      this.tint.set([r, g, b, a, r, g, b, a], v * 4); this.across[v] = 1; this.across[v + 1] = -1;
      if (j) this.index.set([v - 2, v - 1, v, v - 1, v + 1, v], this.i), this.i += 6;
      this.v += 2;
    }
  }
  end() {
    const g = this.geometry;
    for (const name of ['position', 'tint', 'across']) g.attributes[name].needsUpdate = true;
    g.index.needsUpdate = true; g.setDrawRange(0, this.i);
  }
}

function trailMaterial(colour) {
  return new THREE.ShaderMaterial({
    uniforms: { colour: { value: new THREE.Color(colour) } },
    vertexShader: 'attribute float alpha; varying float vAlpha; void main(){ vAlpha = alpha; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: `uniform vec3 colour; varying float vAlpha;
void main(){
  gl_FragColor = vec4(colour, vAlpha);
  #include <colorspace_fragment>
}`,
    transparent: true, depthWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
  });
}

const STYLE = `
@font-face{font-family:'CMU Sans';src:url('${BASE}fonts/cmunss.ttf') format('truetype');font-weight:400;font-display:block}
@font-face{font-family:'CMU Sans';src:url('${BASE}fonts/cmunsx.ttf') format('truetype');font-weight:700;font-display:block}
.replay-world{position:absolute;inset:0;overflow:hidden;background:#030406;color:#dce9e2;font-family:'CMU Sans',sans-serif;--u:1;user-select:none}
.replay-world canvas{position:absolute;inset:0;width:100%;height:100%;display:block}
.replay-pane{position:absolute;top:0;bottom:0;pointer-events:none;overflow:hidden}
.replay-tags{position:absolute;inset:0;width:100%;height:100%;overflow:visible}
.replay-tags text{font-size:calc(var(--u)*21px);text-anchor:middle;paint-order:stroke;stroke:#071017;stroke-width:calc(var(--u)*5px);stroke-linejoin:round}
.replay-tags text.lander{fill:#dce9e2;font-size:calc(var(--u)*18px);opacity:.8}
.replay-hud{position:absolute;left:calc(var(--u)*64px);top:calc(var(--u)*60px);width:calc(var(--u)*470px);text-shadow:0 2px 10px #000}
.replay-label{font-size:calc(var(--u)*34px);font-weight:700;line-height:1.15;letter-spacing:.005em}
.replay-tick{margin-top:calc(var(--u)*8px);font-size:calc(var(--u)*20px);color:#8fa3a9}
.replay-score{margin-top:calc(var(--u)*34px);font-size:calc(var(--u)*72px);font-weight:700;line-height:1}
.replay-score small{font-size:.48em;font-weight:400;color:#b8c9c6;margin-left:.06em}
.replay-caption{margin-top:calc(var(--u)*8px);font-size:calc(var(--u)*20px);color:#8fa3a9}
.replay-chart{display:block;margin-top:calc(var(--u)*26px);width:calc(var(--u)*380px);height:calc(var(--u)*160px);overflow:visible}
.replay-chart text{font-size:15px;fill:#8fa3a9}
.replay-world.split .replay-hud{left:calc(var(--u)*44px);right:calc(var(--u)*44px);top:calc(var(--u)*40px);width:auto;display:grid;grid-template-columns:1fr auto;column-gap:calc(var(--u)*24px)}
.replay-world.split .replay-label{font-size:calc(var(--u)*30px);grid-column:1;grid-row:1}
.replay-world.split .replay-tick{grid-column:1;grid-row:2}
.replay-world.split .replay-stat{grid-column:2;grid-row:1/3;text-align:right}
.replay-world.split .replay-score{margin-top:0;font-size:calc(var(--u)*60px)}
.replay-world.split .replay-caption{margin-top:calc(var(--u)*4px);font-size:calc(var(--u)*18px)}
.replay-world.split .replay-chart{grid-column:1/3;grid-row:3;width:100%;height:calc(var(--u)*120px);margin-top:calc(var(--u)*18px)}
.replay-divider{position:absolute;top:0;bottom:0;left:50%;width:2px;margin-left:-1px;background:#a2cfc933}
`;
function injectStyle() {
  if (document.getElementById('replay-world-style')) return;
  const style = document.createElement('style'); style.id = 'replay-world-style'; style.textContent = STYLE; document.head.append(style);
}
const svgNS = 'http://www.w3.org/2000/svg';
const el = (tag, cls, parent, svg = false) => { const e = svg ? document.createElementNS(svgNS, tag) : document.createElement(tag); if (cls) e.setAttribute('class', cls); parent?.append(e); return e; };

class ReplayView {
  constructor(world, mission, index) {
    this.world = world; this.mission = mission; this.index = index;
    const side = this.side = mission.side, N = mission.N;
    this.scale = 2.8 * Math.sqrt(side / 64);
    const scene = this.scene = new THREE.Scene();
    scene.background = new THREE.Color(0x030406);
    scene.environment = world.environment; scene.environmentIntensity = .85;
    this.camera = new THREE.PerspectiveCamera(28, 1, 1, side * 40);
    scene.add(new THREE.HemisphereLight(0xcbd8ed, 0x565659, .65), new THREE.AmbientLight(0xbecbdf, .055));
    const sun = new THREE.DirectionalLight(0xfafaff, 3.4);
    sun.position.set(-16, 17, -10).normalize().multiplyScalar(side * 1.6);
    sun.castShadow = true; sun.shadow.intensity = .82; sun.shadow.mapSize.set(2048, 2048); sun.shadow.radius = 2.2; sun.shadow.blurSamples = 8;
    const e = side * .74;
    Object.assign(sun.shadow.camera, { left: -e, right: e, top: e, bottom: -e, near: 1, far: side * 4 });
    sun.shadow.normalBias = .03; sun.shadow.bias = -.0004;
    scene.add(sun, sun.target);
    // Knowledge masks: lit (R), direct glow (G), relay glow (B), hazard (A); finder tint premultiplied.
    this.litData = new Uint8Array(N * 4); this.knownData = new Uint8Array(N * 4);
    const texture = data => { const t = new THREE.DataTexture(data, side, side, THREE.RGBAFormat); t.magFilter = t.minFilter = THREE.LinearFilter; t.generateMipmaps = false; t.needsUpdate = true; return t; };
    this.litTex = texture(this.litData); this.knownTex = texture(this.knownData);
    for (const c of mission.hazards) this.litData[c * 4 + 3] = 255;
    this.hues = mission.trace.start.pos.map((_, r) => new THREE.Color(roverHues[r % roverHues.length]));
    // Additive effects use the film's deeper model colours so they keep their hue on lit ground.
    this.fx = this.hues.map((_, r) => new THREE.Color(colours[r % colours.length]));
    this.tintBytes = this.hues.map(c => [c.r, c.g, c.b].map(v => Math.round(v * 255)));
    this.uniforms = {
      uLit: { value: this.litTex }, uKnown: { value: this.knownTex }, uSide: { value: side }, uOrigin: { value: new THREE.Vector2(-side / 2, -side / 2) },
      uFog: { value: .13 }, uKnownLevel: { value: .38 }, uLitLevel: { value: 1.5 }, uGlowColour: { value: new THREE.Color(0xbff5e6).multiplyScalar(.36) }, uRelayColour: { value: new THREE.Color(0xf6d79c).multiplyScalar(.42) },
    };
    this.makeGround(); this.makeHazards(); this.makePois(); this.makeSubjects(); this.makeEffects();
    const half = side / 2;
    this.border = stroke([[-half, -half], [half, -half], [half, half], [-half, half], [-half, -half]].map(([x, z]) => new THREE.Vector3(x, .03, z)), { colour: 0xdce9e2, width: 1.6, opacity: .32, depthTest: true });
    scene.add(this.border);
    this.makeOverlay();
  }
  at(x, y, h = 0) { return new THREE.Vector3(x - this.side / 2 + .5, h, y - this.side / 2 + .5); }
  makeGround() {
    const side = this.side, size = side * 5, geometry = new THREE.PlaneGeometry(size, size, 220, 220);
    geometry.rotateX(-Math.PI / 2);
    const p = geometry.attributes.position, uv = geometry.attributes.uv, q = 9.5 / (side / 2);
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i), z = p.getZ(i), out = Math.max(Math.abs(x), Math.abs(z)) - side / 2;
      if (out > .5) p.setY(i, elevation(x * q, z * q) / q * ramp(out, .5, 8));
      uv.setXY(i, x / 3, z / 3);
    }
    geometry.computeVertexNormals();
    const { albedo, bump } = this.world.textures;
    this.groundMat = patchKnowledge(new THREE.MeshStandardMaterial({ color: 0x9b9fa6, map: albedo, bumpMap: bump, bumpScale: .012, roughness: .97 }), this.uniforms, 'ground');
    const ground = new THREE.Mesh(geometry, this.groundMat); ground.receiveShadow = true; this.scene.add(ground);
  }
  makeHazards() {
    const { side, mission } = this, rng = random(5801 + side * 31 + mission.hazards.length);
    const variants = [0, 1, 2, 3].map(v => {
      const geo = new THREE.SphereGeometry(1, 14, 10), a = geo.attributes.position;
      for (let j = 0; j < a.count; j++) { const x = a.getX(j), y = a.getY(j), z = a.getZ(j), f = 1 + .17 * Math.sin(x * 3.9 + z * 2.1 + v * 1.9) * Math.cos(y * 2.7 - x * .9 + v); a.setXYZ(j, x * f, y * f, z * f); }
      geo.computeVertexNormals(); return geo;
    });
    const matrices = variants.map(() => []), m = new THREE.Matrix4(), qn = new THREE.Quaternion(), e = new THREE.Euler();
    for (const c of mission.hazards) {
      const x = c % side, y = Math.floor(c / side), centre = this.at(x, y);
      for (let i = 0; i < 3; i++) {
        const big = i === 0, r = big ? .36 + rng() * .08 : .17 + rng() * .1, spread = big ? .12 : .3;
        const sy = .62 + rng() * .45, px = centre.x + (rng() - .5) * spread * 2, pz = centre.z + (rng() - .5) * spread * 2;
        e.set(rng() * .5, rng() * 6.3, rng() * .5); qn.setFromEuler(e);
        m.compose(new THREE.Vector3(px, r * sy * .5, pz), qn, new THREE.Vector3(r, r * sy, r * (.8 + rng() * .4)));
        matrices[Math.floor(rng() * 4) % 4].push(m.clone());
      }
    }
    this.rockMat = patchKnowledge(new THREE.MeshStandardMaterial({ color: 0x92969c, roughness: .96 }), this.uniforms, 'rock');
    this.useRockTexture();
    variants.forEach((geo, v) => {
      if (!matrices[v].length) return;
      const mesh = new THREE.InstancedMesh(geo, this.rockMat, matrices[v].length);
      matrices[v].forEach((mat, i) => mesh.setMatrixAt(i, mat));
      mesh.castShadow = mesh.receiveShadow = true; this.scene.add(mesh);
    });
  }
  useRockTexture() {
    if (!this.world.texturesLoaded || !this.rockMat || this.rockMat.map) return;
    this.rockMat.map = this.rockMat.bumpMap = this.world.rockTexture; this.rockMat.bumpScale = .012; this.rockMat.needsUpdate = true;
  }
  makePois() {
    const { side, mission } = this, n = mission.pois.length, s = this.poiScale = this.scale * .75;
    if (!n) return;
    const coreMat = patchKnowledge(new THREE.MeshPhysicalMaterial({ color: 0xcdb690, emissive: 0xffb761, emissiveIntensity: .85, metalness: .4, roughness: .28, clearcoat: .4, flatShading: true }), this.uniforms, 'beacon');
    this.cores = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 0), coreMat, n);
    const poolGeo = new THREE.PlaneGeometry(1, 1); poolGeo.rotateX(-Math.PI / 2);
    this.pools = new THREE.InstancedMesh(poolGeo, new THREE.MeshBasicMaterial({ map: this.world.glowTexture, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }), n);
    const glowGeo = new THREE.BufferGeometry(), glowPos = new Float32Array(n * 3);
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), black = new THREE.Color(0);
    mission.pois.forEach((c, i) => {
      const p = this.at(c % side, Math.floor(c / side));
      q.setFromEuler(new THREE.Euler(.4 + (c % 7) * .3, (c % 13) * .5, 0));
      m.compose(new THREE.Vector3(p.x, .5 * s, p.z), q, new THREE.Vector3(.14 * s, .14 * s, .14 * s)); this.cores.setMatrixAt(i, m);
      m.compose(new THREE.Vector3(p.x, .05, p.z), new THREE.Quaternion(), new THREE.Vector3(1.5, 1, 1.5)); this.pools.setMatrixAt(i, m); this.pools.setColorAt(i, black);
      glowPos.set([p.x, .5 * s, p.z], i * 3);
    });
    this.cores.castShadow = true;
    glowGeo.setAttribute('position', new THREE.BufferAttribute(glowPos, 3));
    glowGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3).setUsage(THREE.DynamicDrawUsage));
    this.glows = new THREE.Points(glowGeo, new THREE.PointsMaterial({ size: 10, sizeAttenuation: false, map: this.world.glowTexture, vertexColors: true, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false }));
    this.glows.frustumCulled = this.pools.frustumCulled = false;
    this.scene.add(this.cores, this.pools, this.glows);
  }
  makeSubjects() {
    const { mission } = this, s = this.scale, models = this.world.models;
    this.lander = models.lander(); this.lander.scale.setScalar(s); this.lander.position.copy(this.at(...mission.lander)); this.scene.add(this.lander);
    this.rovers = mission.trace.start.pos.map((_, r) => {
      const rover = models.rover(colours[r % colours.length]); rover.root.scale.setScalar(s); this.scene.add(rover.root);
      // A soft spot of the rover's colour under it keeps it findable on dark and lit ground.
      const glow = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ map: this.world.glowTexture, color: this.hues[r], transparent: true, opacity: .85, depthWrite: false, toneMapped: false }));
      glow.scale.setScalar(s * 2.1); glow.position.y = .05; glow.renderOrder = 1; this.scene.add(glow);
      return { ...rover, glow };
    });
  }
  makeEffects() {
    const scene = this.scene;
    // Fading ground ribbons behind each rover.
    this.trails = this.hues.map(hue => {
      const geo = new THREE.BufferGeometry(), M = TRAIL_SAMPLES, index = [];
      geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(M * 6), 3).setUsage(THREE.DynamicDrawUsage));
      geo.setAttribute('alpha', new THREE.BufferAttribute(new Float32Array(M * 2), 1).setUsage(THREE.DynamicDrawUsage));
      for (let j = 0; j < M - 1; j++) { const a = j * 2; index.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
      geo.setIndex(index);
      const mesh = new THREE.Mesh(geo, trailMaterial(hue)); mesh.frustumCulled = false; mesh.renderOrder = 2; scene.add(mesh);
      return mesh;
    });
    const ringGeo = new THREE.RingGeometry(.92, 1, 96, 1); ringGeo.rotateX(-Math.PI / 2);
    this.rings = new THREE.InstancedMesh(ringGeo, new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending, toneMapped: false }), RING_CAP);
    for (let i = 0; i < RING_CAP; i++) this.rings.setColorAt(i, new THREE.Color(0));
    this.rings.count = 0; this.rings.frustumCulled = false; this.rings.renderOrder = 5; scene.add(this.rings);
    this.arcs = new Ribbons(ARC_CAP); this.arcs.mesh.renderOrder = 6; scene.add(this.arcs.mesh);
    const dotGeo = new THREE.BufferGeometry();
    dotGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(DOT_CAP * 3), 3).setUsage(THREE.DynamicDrawUsage));
    // RGBA per dot: normal blending keeps a relayed packet's finder colour on top of the arc.
    dotGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(DOT_CAP * 4), 4).setUsage(THREE.DynamicDrawUsage));
    dotGeo.setDrawRange(0, 0);
    this.dots = new THREE.Points(dotGeo, new THREE.PointsMaterial({ size: 14, sizeAttenuation: false, map: this.world.dotTexture, vertexColors: true, transparent: true, depthTest: false, depthWrite: false, toneMapped: false }));
    this.dots.frustumCulled = false; this.dots.renderOrder = 7; scene.add(this.dots);
  }
  makeOverlay() {
    const pane = this.pane = el('div', 'replay-pane', this.world.hudLayer);
    this.tags = el('svg', 'replay-tags', pane, true);
    this.roverTags = this.hues.map((hue, r) => { const t = el('text', null, this.tags, true); t.textContent = `R${r + 1}`; t.setAttribute('fill', roverHues[r % roverHues.length]); return t; });
    this.landerTag = el('text', 'lander', this.tags, true); this.landerTag.textContent = 'Lander';
    const hud = el('div', 'replay-hud', pane);
    el('div', 'replay-label', hud).textContent = this.mission.label;
    this.tickText = el('div', 'replay-tick', hud);
    const stat = el('div', 'replay-stat', hud), score = el('div', 'replay-score', stat);
    this.scoreText = el('span', null, score); el('small', null, score).textContent = '%';
    el('div', 'replay-caption', stat).textContent = 'delivered to lander';
    this.chart = el('svg', 'replay-chart', hud, true);
    this.chart.setAttribute('aria-hidden', 'true');
  }
  layoutChart(width, height) {
    if (this.chartSize === `${width}x${height}`) return;
    this.chartSize = `${width}x${height}`;
    const svg = this.chart; svg.setAttribute('viewBox', `0 0 ${width} ${height}`); svg.replaceChildren();
    const pad = { l: 2, r: 46, t: 8, b: 6 }; this.chartBox = { x: pad.l, y: pad.t, w: width - pad.l - pad.r, h: height - pad.t - pad.b };
    const { x, y, w, h } = this.chartBox;
    for (const v of [0, .5, 1]) {
      const yy = y + h - v * h, line = el('line', null, svg, true);
      Object.entries({ x1: x, x2: x + w, y1: yy, y2: yy, stroke: v ? '#dce9e2' : '#a2cfc9', 'stroke-opacity': v ? .16 : .45, 'stroke-width': 1.2 }).forEach(([k, val]) => line.setAttribute(k, val));
      if (v) { const t = el('text', null, svg, true); t.setAttribute('x', x + w + 8); t.setAttribute('y', yy + 5); t.textContent = `${v * 100}%`; }
    }
    this.chartFill = el('path', null, svg, true); this.chartFill.setAttribute('fill', '#dce9e2'); this.chartFill.setAttribute('fill-opacity', '.07');
    this.chartLine = el('path', null, svg, true);
    Object.entries({ fill: 'none', stroke: '#dce9e2', 'stroke-width': 2.4, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }).forEach(([k, val]) => this.chartLine.setAttribute(k, val));
    this.chartDot = el('circle', null, svg, true); this.chartDot.setAttribute('r', 4.5); this.chartDot.setAttribute('fill', '#dce9e2');
  }
  // Rebuild everything visible at tick tau.
  update(tau, ticks, pane, units) {
    // Poses clamp to this mission's end; glows, trails and radio effects run on
    // the shared tick so a mission that finished early settles instead of freezing.
    const m = this.mission, t = clamp(tau, 0, m.T);
    this.fillKnowledge(tau);
    const poses = this.rovers.map((_, r) => m.pose(r, t, {}));
    this.rovers.forEach((rover, r) => {
      const p = poses[r], w = this.at(p.x, p.y);
      rover.root.position.copy(w); rover.root.rotation.y = -p.angle * Math.PI / 2;
      rover.wheels.forEach(wheel => wheel.rotation.x = -p.dist / (this.scale * .185));
      rover.glow.position.set(w.x, .06, w.z);
    });
    this.fitCamera(tau, ticks, pane);
    this.pxPerUnit = this.unitPixels(pane);
    this.updateTrails(tau);
    this.updateSends(tau, units);
    this.updatePois();
  }
  fillKnowledge(t) {
    const m = this.mission, L = this.litData, K = this.knownData, tint = this.tintBytes;
    for (let c = 0; c < m.N; c++) {
      const la = m.landerAt[c], o = c * 4;
      let lit = 0, glow = 0;
      if (la === 0) lit = 1;
      else if (la < INF) {
        const age = t - (la - 1);
        if (age > 0) { lit = smooth(age); if (age < GLOW) glow = smooth(age / .6) * Math.exp(-age / 3.6) * (1 - age / GLOW); }
      }
      L[o] = lit * 255; L[o + 1] = m.relayed[c] ? 0 : glow * 255; L[o + 2] = m.relayed[c] ? glow * 255 : 0;
      const f = m.finder[c];
      let k = 0;
      if (f >= 0) { const fa = m.foundAt[c]; k = (fa === 0 ? 1 : clamp(t - (fa - 1), 0, 1)) * (1 - lit); }
      const b = tint[Math.max(0, f)];
      K[o] = b[0] * k; K[o + 1] = b[1] * k; K[o + 2] = b[2] * k; K[o + 3] = k * 255;
    }
    this.litTex.needsUpdate = this.knownTex.needsUpdate = true;
  }
  fitCamera(tau, ticks, pane) {
    const f = ticks ? clamp(tau / ticks, 0, 1) : 0, side = this.side, cam = this.camera;
    // Slow deterministic drift: a few degrees of pan and tilt over the mission.
    const az = THREE.MathUtils.degToRad(15 - 9 * smooth(f) + 1.2 * Math.sin(f * Math.PI * 3)), el = THREE.MathUtils.degToRad(57 - 4 * f);
    const dir = new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
    const safe = pane.safe, h = side / 2, pts = [];
    for (const y of [0, 1.4]) for (const [x, z] of [[-h, -h], [h, -h], [h, h], [-h, h]]) pts.push(new THREE.Vector3(x, y, z));
    cam.fov = 28; cam.aspect = safe.w / safe.h; cam.clearViewOffset(); cam.updateProjectionMatrix();
    const v = new THREE.Vector3(), target = new THREE.Vector3(0, 0, 0);
    // The projected map box (in the safe rectangle's NDC) at camera distance d.
    const box = d => {
      cam.position.copy(dir).multiplyScalar(d).add(target); cam.lookAt(target); cam.updateMatrixWorld();
      const b = { x0: Infinity, x1: -Infinity, y0: Infinity, y1: -Infinity, front: true };
      for (const p of pts) { v.copy(p).project(cam); b.x0 = Math.min(b.x0, v.x); b.x1 = Math.max(b.x1, v.x); b.y0 = Math.min(b.y0, v.y); b.y1 = Math.max(b.y1, v.y); b.front &&= v.z < 1; }
      return b;
    };
    let lo = side * .3, hi = side * 12;
    for (let i = 0; i < 26; i++) {
      const mid = (lo + hi) / 2, b = box(mid);
      if (b.front && b.x1 - b.x0 <= 2 && b.y1 - b.y0 <= 2) hi = mid; else lo = mid;
    }
    // Centre the box in the safe rectangle by sliding the view window.
    const b = box(hi), cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2;
    cam.near = Math.max(1, hi - side * 1.5); cam.far = hi + side * 6;
    cam.setViewOffset(safe.w, safe.h, -safe.x + cx * safe.w / 2, -safe.y - cy * safe.h / 2, pane.w, pane.h);
    cam.updateProjectionMatrix();
    this.focalPx = safe.h / 2 / Math.tan(THREE.MathUtils.degToRad(cam.fov / 2));
  }
  unitPixels(pane) {
    const a = new THREE.Vector3(-.5, 0, 0).project(this.camera), b = new THREE.Vector3(.5, 0, 0).project(this.camera);
    return Math.hypot((b.x - a.x) * pane.w / 2, (b.y - a.y) * pane.h / 2);
  }
  updateTrails(t) {
    const m = this.mission, p = {}, width = .3 * Math.max(1, this.scale * .6);
    this.trails.forEach((mesh, r) => {
      const pos = mesh.geometry.attributes.position, alpha = mesh.geometry.attributes.alpha, pts = [];
      for (let j = 0; j < TRAIL_SAMPLES; j++) { const tj = t - j * TRAIL_STEP; m.pose(r, Math.max(0, tj), p); pts.push([p.x - this.side / 2 + .5, p.y - this.side / 2 + .5, tj >= 0 ? 1 : 0]); }
      let tx = 0, tz = -1;
      for (let j = 0; j < TRAIL_SAMPLES; j++) {
        const a = pts[Math.max(0, j - 1)], b = pts[Math.min(TRAIL_SAMPLES - 1, j + 1)], dx = a[0] - b[0], dz = a[1] - b[1], len = Math.hypot(dx, dz);
        if (len > 1e-4) { tx = dx / len; tz = dz / len; }
        const nx = -tz * width / 2, nz = tx * width / 2, [x, z, valid] = pts[j];
        pos.setXYZ(j * 2, x + nx, .045, z + nz); pos.setXYZ(j * 2 + 1, x - nx, .045, z - nz);
        const fade = valid ? Math.pow(1 - j / (TRAIL_SAMPLES - 1), 1.6) * .62 * smooth(j / 3) : 0;
        alpha.setX(j * 2, fade); alpha.setX(j * 2 + 1, fade);
      }
      pos.needsUpdate = alpha.needsUpdate = true;
    });
  }
  anchor(target, rover = true) {
    if (!rover) return this.lander.position.clone().add(new THREE.Vector3(0, 1.45 * this.scale, 0));
    return this.rovers[target].root.position.clone().add(new THREE.Vector3(0, 1.08 * this.scale, 0));
  }
  updateSends(t, units) {
    const m = this.mission, s = this.scale, mat = new THREE.Matrix4(), colour = new THREE.Color(), white = new THREE.Color(0xffffff);
    const span = Math.max(RING, ARC, TRAVEL + 2, ARRIVE + TRAVEL), eye = this.camera.position;
    // World half-width that projects to `px` screen pixels at point p.
    const forward = this.camera.getWorldDirection(new THREE.Vector3()), probe = new THREE.Vector3();
    const halfWidth = px => p => px * units * .5 * Math.max(1, probe.subVectors(p, eye).dot(forward)) / this.focalPx;
    const core = halfWidth(3.4), halo = halfWidth(11);
    let rings = 0, dots = 0;
    this.arcs.begin();
    const dotPos = this.dots.geometry.attributes.position, dotCol = this.dots.geometry.attributes.color;
    const ring = (centre, radius, c, k) => {
      if (rings >= RING_CAP || k <= .003) return;
      mat.makeScale(radius, 1, radius).setPosition(centre.x, .08, centre.z); this.rings.setMatrixAt(rings, mat);
      this.rings.setColorAt(rings++, colour.copy(c).multiplyScalar(k));
    };
    const dot = (p, c, k) => { if (dots >= DOT_CAP || k <= .003) return; dotPos.setXYZ(dots, p.x, p.y, p.z); dotCol.setXYZW(dots++, c.r, c.g, c.b, Math.min(1, k)); };
    for (let i = m.firstSend(t, span); i < m.sends.length; i++) {
      const ev = m.sends[i], age = t - (ev.tick - 1);
      if (age < 0) break;
      const hue = this.fx[ev.from], weight = ev.useful ? 1 : .32;
      // Pulse at the sender, following it as it drives on.
      if (age < RING) {
        const u = age / RING, k = weight * smooth(age / .35) * Math.pow(1 - u, 1.4);
        ring(this.rovers[ev.from].root.position, s * (.55 + 1.45 * (1 - Math.pow(1 - u, 2.2))), hue, k * 1.1);
      }
      const receivers = [...(ev.toLander ? [null] : []), ...ev.to];
      const accents = ev.relays ? ev.finders.map(r => this.fx[r]) : [];
      for (const receiver of receivers) {
        const a = this.anchor(ev.from), b = receiver === null ? this.anchor(0, false) : this.anchor(receiver);
        const dist = a.distanceTo(b), mid = a.clone().lerp(b, .5); mid.y += 1.2 * s + dist * .22;
        const curve = new THREE.QuadraticBezierCurve3(a, mid, b);
        if (age < ARC) {
          const k = weight * smooth(age / .4) * Math.pow(1 - age / ARC, 1.3) * (receiver === null ? 1 : .75), points = curve.getPoints(ARC_STEPS);
          const shade = (j, gain) => { const e = gain * k * (.6 + .4 * Math.sin(Math.PI * j / ARC_STEPS)); return [hue.r, hue.g, hue.b, e]; };
          this.arcs.strip(points, eye, halo, j => shade(j, .3));
          this.arcs.strip(points, eye, core, j => shade(j, 1.15));
        }
        // Packet dots travel the arc. Relayed map cells ride in their finder's colour.
        if (ev.useful || receiver === null) {
          const relay = accents.length && receiver === null, train = relay ? Math.max(6, accents.length * 3) : 3;
          for (let j = 0; j < train; j++) {
            const u = (age - j * (relay ? .22 : .32)) / TRAVEL;
            if (u < 0 || u > 1) continue;
            const c = relay ? colour.copy(accents[j % accents.length]).lerp(white, .15) : colour.copy(hue).lerp(white, .4);
            dot(curve.getPoint(smooth(u) * .85 + u * .15), c, weight * (1 - Math.pow(u, 6)) * smooth(u / .08));
          }
        }
      }
      // The lander answers a delivery with a soft ring once the packet lands.
      if (ev.toLander && ev.carried) {
        const a2 = age - TRAVEL * .8;
        if (a2 > 0 && a2 < ARRIVE) ring(this.lander.position, s * (1 + 1.1 * (1 - Math.pow(1 - a2 / ARRIVE, 2))), ev.relays ? new THREE.Color(0xf6d79c) : new THREE.Color(0xbff5e6), .7 * Math.pow(1 - a2 / ARRIVE, 1.5) * smooth(a2 / .4));
      }
    }
    this.rings.count = rings; this.rings.instanceMatrix.needsUpdate = true; if (this.rings.instanceColor) this.rings.instanceColor.needsUpdate = true;
    this.arcs.end();
    this.dots.geometry.setDrawRange(0, dots); dotPos.needsUpdate = dotCol.needsUpdate = true;
    this.dots.material.size = 15 * units;
  }
  updatePois() {
    if (!this.cores) return;
    const m = this.mission, col = this.glows.geometry.attributes.color, c = new THREE.Color();
    m.pois.forEach((cell, i) => {
      const lit = this.litData[cell * 4] / 255;
      col.setXYZ(i, 1 * lit * .42, .62 * lit * .42, .3 * lit * .42);
      this.pools.setColorAt(i, c.setRGB(1 * lit * .24, .66 * lit * .24, .28 * lit * .24));
    });
    col.needsUpdate = true; this.pools.instanceColor.needsUpdate = true;
    this.glows.material.size = Math.max(6, this.pxPerUnit * 1.1);
  }
  updateOverlay(tau, pane, units) {
    const m = this.mission, t = clamp(tau, 0, m.T), v = new THREE.Vector3();
    this.pane.style.left = `${pane.x}px`; this.pane.style.width = `${pane.w}px`;
    // Tags are nudged upward, in a fixed order, until no two overlap.
    const placed = [], lineHeight = 23 * units;
    const place = (node, p, width) => {
      v.copy(p); v.project(this.camera);
      const x = (v.x * .5 + .5) * pane.w;
      let y = (-v.y * .5 + .5) * pane.h - 14 * units;
      for (let pass = 0; pass < 6; pass++) {
        const hit = placed.find(b => Math.abs(b.x - x) < (b.w + width) / 2 + 4 * units && Math.abs(b.y - y) < lineHeight);
        if (!hit) break;
        y = hit.y - lineHeight;
      }
      placed.push({ x, y, w: width });
      node.setAttribute('x', x.toFixed(1)); node.setAttribute('y', y.toFixed(1));
      node.style.display = v.z < 1 && x > 0 && x < pane.w && y > 0 && y < pane.h ? '' : 'none';
    };
    place(this.landerTag, this.lander.position.clone().add(new THREE.Vector3(0, 1.9 * this.scale, 0)), 58 * units);
    this.rovers.forEach((rover, r) => place(this.roverTags[r], rover.root.position.clone().add(new THREE.Vector3(0, 1.2 * this.scale, 0)), 28 * units));
    const shown = Math.floor(t + 1e-6);
    this.tickText.textContent = `tick ${shown} / ${m.horizon}`;
    const coverage = m.coverageAt(t);
    this.scoreText.textContent = (coverage * 100).toFixed(1);
    const split = this.world.views.length > 1;
    this.layoutChart(split ? Math.round(pane.w / units - 88) : 380, split ? 120 : 160);
    const { x, y, w, h } = this.chartBox, horizon = Math.max(m.horizon, m.T), X = k => x + k / horizon * w, Y = c => y + h - c * h;
    const pts = [];
    for (let k = 0; k <= Math.min(shown, m.T); k++) pts.push(`${X(k).toFixed(1)} ${Y(m.coverage[k]).toFixed(1)}`);
    if (t > shown) pts.push(`${X(t).toFixed(1)} ${Y(coverage).toFixed(1)}`);
    const d = `M${pts.join('L')}`;
    this.chartLine.setAttribute('d', d);
    this.chartFill.setAttribute('d', `${d}L${X(t).toFixed(1)} ${Y(0)}L${X(0)} ${Y(0)}Z`);
    this.chartDot.setAttribute('cx', X(t).toFixed(1)); this.chartDot.setAttribute('cy', Y(coverage).toFixed(1));
    return coverage;
  }
  dispose() {
    const seen = new Set();
    this.scene.traverse(o => {
      if (o.geometry && !seen.has(o.geometry)) { seen.add(o.geometry); o.geometry.dispose(); }
      for (const mat of [o.material].flat()) if (mat && !seen.has(mat)) { seen.add(mat); mat.dispose(); }
      if (o.isLight && o.shadow?.map) o.shadow.map.dispose();
    });
    this.litTex.dispose(); this.knownTex.dispose(); this.pane.remove();
  }
}

export class ReplayWorld {
  constructor(host) {
    injectStyle();
    this.host = host; this._visible = true; this.views = []; this.lastTick = null; this.texturesLoaded = false;
    if (getComputedStyle(host).position === 'static') host.style.position = 'relative';
    this.root = el('div', 'replay-world', host);
    const renderer = this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance', preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.07;
    renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.VSMShadowMap;
    renderer.setClearColor(0x030406, 1);
    renderer.domElement.setAttribute('role', 'img'); renderer.domElement.setAttribute('aria-label', 'Recorded rover mission replay');
    this.root.append(renderer.domElement);
    this.hudLayer = el('div', null, this.root);
    this.divider = el('div', 'replay-divider', this.root); this.divider.hidden = true;
    // Reflected regolith keeps shaded metal readable against the black sky.
    const envCanvas = document.createElement('canvas'); envCanvas.width = 256; envCanvas.height = 128;
    const ec = envCanvas.getContext('2d'), gradient = ec.createLinearGradient(0, 0, 0, 128);
    gradient.addColorStop(0, '#030407'); gradient.addColorStop(.48, '#141820'); gradient.addColorStop(.52, '#9a9c9e'); gradient.addColorStop(1, '#626568');
    ec.fillStyle = gradient; ec.fillRect(0, 0, 256, 128);
    const env = new THREE.CanvasTexture(envCanvas); env.colorSpace = THREE.SRGBColorSpace; env.mapping = THREE.EquirectangularReflectionMapping;
    const pmrem = new THREE.PMREMGenerator(renderer); this.environment = pmrem.fromEquirectangular(env).texture; env.dispose(); pmrem.dispose();
    this.textures = surfaceTextures(); this.models = makeModels(this.textures);
    // Ground UVs are in world units / 3, so one regolith tile spans three map cells.
    for (const t of [this.textures.albedo, this.textures.bump]) t.repeat.set(1, 1);
    this.rockTexture = new THREE.Texture(); this.rockTexture.colorSpace = THREE.SRGBColorSpace; this.rockTexture.wrapS = this.rockTexture.wrapT = THREE.RepeatWrapping; this.rockTexture.repeat.set(2, 2); this.rockTexture.anisotropy = 8;
    const glowCanvas = document.createElement('canvas'); glowCanvas.width = glowCanvas.height = 128;
    const gc = glowCanvas.getContext('2d'), radial = gc.createRadialGradient(64, 64, 0, 64, 64, 64);
    radial.addColorStop(0, '#ffffffee'); radial.addColorStop(.16, '#ffffffb0'); radial.addColorStop(.42, '#ffffff38'); radial.addColorStop(1, '#ffffff00');
    gc.fillStyle = radial; gc.fillRect(0, 0, 128, 128); this.glowTexture = new THREE.CanvasTexture(glowCanvas);
    // Packet dots: a disc tinted by vertex colour inside a dark rim, legible on lit and dark ground.
    const dotCanvas = document.createElement('canvas'); dotCanvas.width = dotCanvas.height = 64;
    const dc = dotCanvas.getContext('2d');
    dc.fillStyle = '#071017d0'; dc.beginPath(); dc.arc(32, 32, 30, 0, Math.PI * 2); dc.fill();
    dc.fillStyle = '#ffffff'; dc.beginPath(); dc.arc(32, 32, 21, 0, Math.PI * 2); dc.fill();
    this.dotTexture = new THREE.CanvasTexture(dotCanvas); this.dotTexture.colorSpace = THREE.SRGBColorSpace;
    const textures = this.textures.ready.then(result => {
      for (const t of [this.textures.albedo, this.textures.bump]) t.repeat.set(1, 1);
      this.rockTexture.image = this.textures.albedo.image; this.rockTexture.needsUpdate = true;
      this.texturesLoaded = true; this.materialSource = result; this.views.forEach(v => v.useRockTexture());
    });
    const fonts = document.fonts ? Promise.all(['400', '700'].map(w => document.fonts.load(`${w} 20px "CMU Sans"`))).catch(() => {}) : Promise.resolve();
    this.ready = Promise.all([textures, fonts]).then(() => { if (this.lastTick !== null) this.render(this.lastTick); return true; });
    this.resizeObserver = new ResizeObserver(() => { if (this.resize() && this.lastTick !== null) this.render(this.lastTick); });
    this.resizeObserver.observe(host);
    this.resize();
  }
  get visible() { return this._visible; }
  set visible(value) {
    this._visible = !!value; this.root.style.display = this._visible ? '' : 'none';
    if (this._visible && this.lastTick !== null) { this.resize(); this.render(this.lastTick); }
  }
  get ticks() { return this.missions?.reduce((a, m) => Math.max(a, m.T), 0) || 0; }
  get horizon() { return this.missions?.reduce((a, m) => Math.max(a, m.horizon), 0) || 0; }
  load(traces) {
    traces = [traces].flat().filter(Boolean);
    if (!traces.length || traces.length > 2) throw new Error('ReplayWorld.load expects one or two traces');
    if (traces.length === 2 && JSON.stringify(traces[0].terrain) !== JSON.stringify(traces[1].terrain)) console.warn('ReplayWorld: the two traces use different maps');
    this.views.forEach(v => v.dispose());
    this.missions = traces.map(t => new Mission(t));
    this.views = this.missions.map((m, i) => new ReplayView(this, m, i));
    this.root.classList.toggle('split', this.views.length > 1); this.root.classList.toggle('single', this.views.length === 1);
    this.divider.hidden = this.views.length < 2;
    this.width = 0; this.resize();
    return { ticks: this.ticks, horizon: this.horizon, labels: this.missions.map(m => m.label) };
  }
  resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return false;
    const ratio = Math.min(devicePixelRatio, 2);
    if (w === this.width && h === this.height && ratio === this.ratio) return false;
    this.width = w; this.height = h; this.ratio = ratio;
    this.renderer.setPixelRatio(ratio); this.renderer.setSize(w, h, false);
    // HUD sizes are authored for 1920x1080; the film's host is shorter (caption strip below).
    this.units = Math.min(w / 1920, h / 1000); this.root.style.setProperty('--u', this.units.toFixed(4));
    const n = Math.max(1, this.views.length), gap = n > 1 ? 1 : 0, pw = Math.floor(w / n);
    this.panes = Array.from({ length: n }, (_, i) => {
      const x = i * pw + (i ? gap : 0), width = (i === n - 1 ? w - i * pw : pw) - gap;
      // The map is framed inside a safe rectangle that leaves the HUD clear.
      const safe = n > 1
        ? { x: width * .04, y: h * .275, w: width * .92, h: h * .7 }
        : { x: width * .28, y: h * .035, w: width * .705, h: h * .93 };
      return { x, y: 0, w: width, h, safe };
    });
    return true;
  }
  render(tick) {
    this.lastTick = tick;
    if (!this._visible || !this.views.length) return null;
    if (!this.width) this.resize();
    if (!this.width) return null;
    const r = this.renderer, H = this.height, ticks = this.ticks, tau = clamp(Number(tick) || 0, 0, ticks);
    r.setScissorTest(false); r.setViewport(0, 0, this.width, H); r.clear();
    r.setScissorTest(true);
    const coverage = this.views.map((view, i) => {
      const p = this.panes[i];
      view.update(tau, ticks, p, this.units);
      r.setViewport(p.x, 0, p.w, H); r.setScissor(p.x, 0, p.w, H);
      r.render(view.scene, view.camera);
      return view.updateOverlay(tau, p, this.units);
    });
    r.setScissorTest(false);
    return { tick: tau, ticks, coverage };
  }
  dispose() {
    this.resizeObserver.disconnect();
    this.views.forEach(v => v.dispose()); this.views = [];
    const { albedo, bump, solar, foilBump } = this.textures;
    [albedo, bump, solar, foilBump, this.rockTexture, this.glowTexture, this.dotTexture, this.environment].forEach(t => t?.dispose());
    Object.values(this.models.materials).forEach(m => m.dispose());
    this.renderer.dispose(); this.root.remove();
  }
}
