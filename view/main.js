// Draws the world at true scale: one unit is one metre, one cell is 20 metres.
import * as T from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import * as B from './bodies.js';

const $ = i => document.getElementById(i), CELL = 20, COLS = 12, UP = 2, NF = 11;
const COL = ['#d8c39b', '#b5814f', '#8a7565', '#d4513c', '#ffbe55', '#7fc0ee'];
const LABEL = ['Hares', 'Grazers', 'Giants', 'Hunters', 'Beings', 'The other people'];
const KIND = { hare: 'Hare', grazer: 'Grazer', giant: 'Giant', hunter: 'Hunter', being: 'Being', other: 'One of the other people' };
let S = 320, H = null, HH = null, WL = null, GN = 0, MASK = null, LEVEL = null, DEEP = null, head = null, F = null, serial = -1, sel = null, follow = false, frame = 0, before = null;

const R = new T.WebGLRenderer({ antialias: true });
R.setPixelRatio(Math.min(devicePixelRatio, 2)); R.shadowMap.enabled = true; R.shadowMap.type = T.PCFSoftShadowMap; R.toneMapping = T.ACESFilmicToneMapping; document.body.prepend(R.domElement);
const scene = new T.Scene(); scene.fog = new T.Fog(0x9db6bf, 3000, 20000);
const cam = new T.PerspectiveCamera(45, 1, 1, 60000); cam.position.set(1900, 1900, 5900);
const ctl = new OrbitControls(cam, R.domElement); ctl.target.set(3300, 20, 3000); ctl.enableDamping = true; ctl.maxPolarAngle = 1.54; ctl.minDistance = 2.5; ctl.maxDistance = 9000; ctl.zoomSpeed = 1.6;
const sun = new T.DirectionalLight(0xffffff, 3); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
const sky = new T.HemisphereLight(0xcfe3ee, 0x6b614c, 1.2); scene.add(sun, sun.target, sky);
const size = () => { R.setSize(innerWidth, innerHeight); cam.aspect = innerWidth / innerHeight; cam.updateProjectionMatrix(); }; addEventListener('resize', size); size();
const rnd = (a, b) => { const s = Math.sin(a * 127.1 + b * 311.7) * 43758.5453; return s - Math.floor(s); };
const clamp = (v, a, b) => Math.min(b, Math.max(a, v)), smooth = (a, b, v) => { v = clamp((v - a) / (b - a), 0, 1); return v * v * (3 - 2 * v); };

// ---- the sky
const dome = new T.Mesh(new T.SphereGeometry(40000, 24, 16), new T.ShaderMaterial({ side: T.BackSide, depthWrite: false, depthTest: false, fog: false, uniforms: { lo: { value: new T.Color() }, hi: { value: new T.Color() } },
  vertexShader: 'varying float v; void main(){v=normalize(position).y; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader: 'varying float v; uniform vec3 lo,hi; void main(){gl_FragColor=vec4(mix(lo,hi,pow(clamp(v,0.,1.),.55)),1.);\n#include <tonemapping_fragment>\n#include <colorspace_fragment>\n}' })); dome.renderOrder = -10; dome.frustumCulled = false; scene.add(dome);

// ---- the ground
const cell = (a, x, y) => a[clamp(y, 0, S - 1) * S + clamp(x, 0, S - 1)];
const cub = (a, b, c, d, t) => b + .5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));
const cubic = (A, x, y) => { x -= .5; y -= .5; const i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j, r = []; for (let k = -1; k < 3; k++) r.push(cub(cell(A, i - 1, j + k), cell(A, i, j + k), cell(A, i + 1, j + k), cell(A, i + 2, j + k), u)); return cub(r[0], r[1], r[2], r[3], v); };
const linear = (A, x, y) => { x -= .5; y -= .5; const i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j; return (cell(A, i, j) * (1 - u) + cell(A, i + 1, j) * u) * (1 - v) + (cell(A, i, j + 1) * (1 - u) + cell(A, i + 1, j + 1) * u) * v; };
function hgt(x, y) { // height in metres under a point given in cells, exactly on the drawn surface
  x = clamp(x * UP, 0, GN - 1.001); y = clamp(y * UP, 0, GN - 1.001); const i = x | 0, j = y | 0, u = x - i, v = y - j, k = j * GN + i, b = HH[k + 1], c = HH[k + GN];
  return u + v <= 1 ? HH[k] + (b - HH[k]) * u + (c - HH[k]) * v : HH[k + GN + 1] + (c - HH[k + GN + 1]) * (1 - u) + (b - HH[k + GN + 1]) * (1 - v);
}
function surface(x, y) { // height of the water above a point, or far below if dry
  const i = clamp(y | 0, 0, S - 1) * S + clamp(x | 0, 0, S - 1); if (H[i] < head.sea) return head.sea; if (LEVEL[i]) return LEVEL[i]; if (!F[9][i]) return -1e3;
  return WL[clamp(Math.round(y * UP), 0, GN - 1) * GN + clamp(Math.round(x * UP), 0, GN - 1)];
}
const NOISE = `float hh(vec2 p){p=fract(p*vec2(.1031,.1030));p+=dot(p,p.yx+33.33);return fract((p.x+p.y)*p.x*7.31);}
float nn(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(hh(i),hh(i+vec2(1,0)),f.x),mix(hh(i+vec2(0,1)),hh(i+vec2(1,1)),f.x),f.y);}`;
const VARY = s => { s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vW; varying vec3 vNw;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvW=position; vNw=normal;'); };
const tex = new T.DataTexture(new Uint8Array(4), 1, 1), gmat = new T.MeshStandardMaterial({ map: tex, roughness: 1 });
gmat.onBeforeCompile = s => {
  VARY(s); s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vW; varying vec3 vNw;\n' + NOISE).replace('#include <map_fragment>', `
  vec2 wb=vec2(nn(vW.xz*.05),nn(vW.zx*.05+7.))-.5; diffuseColor*=texture2D(map,vMapUv+wb*.0045);
  float dd=length(vViewPosition), fine=1.-smoothstep(30.,260.,dd), mid=1.-smoothstep(400.,3000.,dd);
  float n1=nn(vW.xz*.013)*.5+nn(vW.xz*.06)*.5*mid+.25*(1.-mid), n2=nn(vW.xz*.55)*.5+nn(vW.xz*2.3)*.5;
  float steep=smoothstep(.80,.64,normalize(vNw).y+(nn(vW.xz*.05)-.5)*.12);
  vec3 rock=mix(vec3(.23,.21,.185),vec3(.37,.345,.31),nn(vec2(vW.y*.22+nn(vW.xz*.03)*5.,vW.x*.012)));
  diffuseColor.rgb=mix(diffuseColor.rgb,rock,steep*step(0.,vW.y)); diffuseColor.rgb*=(.74+.5*n1)*mix(1.,.7+.6*n2,fine);`);
};
const wt = { value: 0 };
const waterMat = (o, river) => {
  const m = new T.MeshStandardMaterial({ color: 0x2c6478, roughness: .14, metalness: .12, transparent: true, opacity: o });
  m.onBeforeCompile = s => {
    s.uniforms.t = wt; s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vQ;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvQ=(modelMatrix*vec4(position,1.)).xyz;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform float t; varying vec3 vQ;\n' + NOISE).replace('#include <normal_fragment_maps>', `
    float wd=length(vViewPosition), wa=.11*(1.-smoothstep(60.,1800.,wd))+.012; vec2 q=vQ.xz*${river ? '.5' : '.22'};
    vec3 wn=vec3(nn(q+t*.35)-nn(q.yx*1.7-t*.3),0.,nn(q*1.3-t*.28)-nn(q.yx*.8+t*.4)); normal=normalize(normal+wa*3.*(viewMatrix*vec4(wn,0.)).xyz);`);
  }; return m;
};
const sea = new T.Mesh(new T.PlaneGeometry(90000, 90000).rotateX(-Math.PI / 2), waterMat(.9, 0)); scene.add(sea);
const floorM = new T.Mesh(new T.PlaneGeometry(90000, 90000).rotateX(-Math.PI / 2), new T.MeshBasicMaterial({ color: 0x14303c })); floorM.position.y = -62; scene.add(floorM);
let chunks = [], river = null, freshKey = '';
const rmat = waterMat(.86, 1);
function makeGround() {
  chunks.forEach(c => { scene.remove(c); c.geometry.dispose(); }); chunks = []; GN = S * UP + 1; HH = new Float32Array(GN * GN); WL = new Float32Array(GN * GN); freshKey = '';
  const wetn = new Float32Array(S * S); for (let i = 0; i < S * S; i++) wetn[i] = MASK[i] || LEVEL[i] ? 1 : 0;
  for (let j = 0; j < GN; j++) for (let i = 0; i < GN; i++) {
    const x = i / UP, y = j / UP, h = cubic(H, x, y), m = linear(wetn, x, y), k = j * GN + i; let lev = 0;
    for (const a of [-.5, .5]) for (const b of [-.5, .5]) lev = Math.max(lev, cell(LEVEL, Math.floor(x + a), Math.floor(y + b)));
    const rough = h > 2 ? (rnd(i * 1.3, j * 1.7) - .5) * Math.min(1.6, .15 + h * .004) * (1 - m) : 0;
    HH[k] = h + rough - (h > -1 ? (.55 + Math.max(.5, linear(DEEP, x, y) / Math.max(.35, m))) * smooth(.2, .6, m) : 0); WL[k] = lev ? lev : h - .55; if (lev && m > .6) HH[k] = Math.min(HH[k], lev - 1);
  }
  const nor = new Float32Array(GN * GN * 3), d = CELL / UP;
  for (let j = 0; j < GN; j++) for (let i = 0; i < GN; i++) { const k = j * GN + i, x = HH[j * GN + Math.max(0, i - 1)] - HH[j * GN + Math.min(GN - 1, i + 1)], z = HH[Math.max(0, j - 1) * GN + i] - HH[Math.min(GN - 1, j + 1) * GN + i], l = Math.hypot(x, 2 * d, z); nor[k * 3] = x / l; nor[k * 3 + 1] = 2 * d / l; nor[k * 3 + 2] = z / l; }
  const Q = 64, idx = []; for (let j = 0; j < Q; j++) for (let i = 0; i < Q; i++) { const a = j * (Q + 1) + i, b = a + 1, c = a + Q + 1; idx.push(a, c, b, b, c, c + 1); }
  for (let cj = 0; cj < GN - 1; cj += Q) for (let ci = 0; ci < GN - 1; ci += Q) {
    const p = new Float32Array((Q + 1) ** 2 * 3), n = new Float32Array(p.length), u = new Float32Array((Q + 1) ** 2 * 2); let o = 0;
    for (let j = 0; j <= Q; j++) for (let i = 0; i <= Q; i++, o++) { const a = Math.min(GN - 1, ci + i), b = Math.min(GN - 1, cj + j), k = b * GN + a; p[o * 3] = a * d; p[o * 3 + 1] = HH[k]; p[o * 3 + 2] = b * d; n.set(nor.subarray(k * 3, k * 3 + 3), o * 3); u[o * 2] = a / (GN - 1); u[o * 2 + 1] = b / (GN - 1); }
    const g = new T.BufferGeometry(); g.setAttribute('position', new T.BufferAttribute(p, 3)); g.setAttribute('normal', new T.BufferAttribute(n, 3)); g.setAttribute('uv', new T.BufferAttribute(u, 2)); g.setIndex(idx);
    const m = new T.Mesh(g, gmat); m.receiveShadow = m.castShadow = true; scene.add(m); chunks.push(m);
  }
  tex.image = { data: new Uint8Array(S * S * 4), width: S, height: S }; tex.magFilter = T.LinearFilter; tex.minFilter = T.LinearMipmapLinearFilter; tex.generateMipmaps = true; tex.anisotropy = 8; tex.colorSpace = T.SRGBColorSpace; tex.dispose();
}
function makeRivers() { // only the rivers that are running now
  const fw = F[9]; let key = 0; for (let i = 0; i < fw.length; i++) if (fw[i]) key = (key * 31 + i) | 0; if (key === freshKey) return; freshKey = key;
  if (river) { scene.remove(river); river.geometry.dispose(); }
  const id = new Map(), p = [], ix = [], d = CELL / UP, at = (i, j) => { const k = j * GN + i; let v = id.get(k); if (v === undefined) { v = p.length / 3; id.set(k, v); p.push(i * d, WL[k], j * d); } return v; };
  for (let j = 0; j < GN - 1; j++) for (let i = 0; i < GN - 1; i++) { const x = i / UP | 0, y = j / UP | 0; let w = 0; for (let a = -1; a < 2 && !w; a++) for (let b = -1; b < 2; b++) if (cell(fw, x + a, y + b)) { w = 1; break; } if (w) { const a = at(i, j), b = at(i + 1, j), c = at(i, j + 1); ix.push(a, c, b, b, c, at(i + 1, j + 1)); } }
  const g = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(p, 3)); g.setIndex(ix); g.computeVertexNormals(); river = new T.Mesh(g, rmat); river.receiveShadow = true; scene.add(river);
}
const mix = (a, b, k) => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
function paint() {
  const d = tex.image.data, [gr, fr, gn, tr, , , , , ash, fw, wet] = F, dry = head.season < -.2 ? [158, 143, 92] : [120, 138, 68];
  for (let i = 0; i < S * S; i++) {
    const h = H[i]; let c;
    if (h < head.sea) c = mix([150, 140, 104], [32, 62, 74], clamp((head.sea - h) / 14, 0, 1));
    else {
      c = mix([188, 164, 120], [124, 104, 76], wet[i] / 255); c = mix(c, dry, Math.min(1, gr[i] / 130)); c = mix(c, [190, 164, 80], Math.min(.55, gn[i] / 300)); c = mix(c, [92, 114, 54], Math.min(.6, fr[i] / 220)); c = mix(c, [62, 76, 42], Math.min(.8, tr[i] / 190)); c = mix(c, [36, 32, 30], ash[i] / 255 * .8);
      const t = head.warm - .0135 * h; if (t < 1) c = mix(c, [236, 240, 244], Math.min(.95, (1 - t) / 5)); if (h < head.sea + 2.5) c = mix(c, [208, 192, 150], .7); if (fw[i] || MASK[i]) c = mix(c, [112, 100, 74], .75);
    }
    d.set([c[0], c[1], c[2], 255], i * 4);
  }
  tex.needsUpdate = true;
}

// ---- growing things. Single trees stand near the viewer; farther off each wooded cell is drawn as one clump.
const O = new T.Object3D(), tint = new T.Color(), v3 = new T.Vector3(), NEAR = 420, centre = { value: new T.Vector3(1e6, 0, 0) }, nearR = { value: 0 };
const vmat = () => new T.MeshStandardMaterial({ color: 0xffffff, roughness: .95, vertexColors: true });
const many = (g, n, shadow, mat = vmat()) => { const m = new T.InstancedMesh(g, mat, n); m.castShadow = !!shadow; m.receiveShadow = true; m.frustumCulled = false; m.setColorAt(0, new T.Color(1, 1, 1)); m.count = 0; scene.add(m); return m; };
const done = (m, n) => { m.count = n; m.instanceMatrix.needsUpdate = m.instanceColor.needsUpdate = true; };
const farMat = vmat(); farMat.onBeforeCompile = s => { s.uniforms.uC = centre; s.uniforms.uR = nearR; s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nuniform vec3 uC; uniform float uR;').replace('#include <begin_vertex>', '#include <begin_vertex>\nif(distance(instanceMatrix[3].xz,uC.xz)<uR) transformed*=0.;'); };
const NT = 14000, far = [many(B.CLUMP, 70000, 0, farMat), many(B.PINES, 40000, 0, farMat)], trees = [many(B.BROAD, NT, 1), many(B.PINE, NT, 1)], bush = many(B.BUSH, 7000, 1), rock = many(B.ROCK, 3000, 1), tmat = vmat(), tuft = many(B.TUFT, 42000, 0, tmat); tmat.side = T.DoubleSide; tmat.onBeforeCompile = s => { s.fragmentShader = s.fragmentShader.replace('#include <normal_fragment_begin>', 'vec3 normal=normalize(vNormal); vec3 nonPerturbedNormal=normal;'); };
const pineAt = (i, r) => H[i] > 150 + 90 * r ? 1 : 0, leaf = (r, k) => { const bare = head.season < -.45 && !k ? .6 : 0; return tint.setRGB(1 + bare * .5, 1 - bare * .1, 1 - bare * .35).multiplyScalar(.82 + .34 * r); };
const set = (m, n, x, z, y, s, ry, c, sy = s) => { O.position.set(x, y, z); O.rotation.set(0, ry, 0); O.scale.set(s, sy, s); O.updateMatrix(); m.setMatrixAt(n, O.matrix); m.setColorAt(n, c); };
let farAge = -1e9;
function plantFar() {
  const n = [0, 0], tr = F[3];
  for (let i = 0; i < S * S; i++) { const a = tr[i]; if (a < 45 || F[9][i] || H[i] < head.sea + 1) continue; const x = i % S, y = i / S | 0, r = rnd(x, y); if (r > a / 120) continue; const k = pineAt(i, r); set(far[k], n[k]++, (x + .1 + .8 * rnd(y, x * 3)) * CELL, (y + .1 + .8 * rnd(y * 5, x)) * CELL, hgt(x + .5, y + .5) - 1.2, .55 + a / 255 * .6, r * 6.3, leaf(r, k)); }
  far.forEach((m, k) => done(m, n[k])); farAge = performance.now();
}
let nearX = 1e9, nearY = 1e9, stale = true;
function plantNear() {
  const f = cam.position.distanceTo(ctl.target), on = f < 1400, X = ctl.target.x / CELL, Y = ctl.target.z / CELL; centre.value.copy(ctl.target); nearR.value = on ? NEAR : 0;
  if (!stale && Math.hypot(X - nearX, Y - nearY) < 1.5) return; nearX = X; nearY = Y; stale = false;
  const n = [0, 0]; let b = 0, q = 0, g = 0; const r = NEAR / CELL;
  if (on) for (let y = Math.max(0, Y - r | 0); y < Math.min(S, Y + r + 1); y++) for (let x = Math.max(0, X - r | 0); x < Math.min(S, X + r + 1); x++) {
    const i = y * S + x, e = Math.hypot(x + .5 - X, y + .5 - Y); if (e > r || H[i] < head.sea + .6) continue; const wet = F[9][i] || MASK[i];
    const num = wet ? 0 : F[3][i] / 255 * 7.5;
    for (let j = 0; j < num; j++) { if (j + rnd(x + j, y) > num) break; const u = rnd(x * 3 + j, y * 7.3), v = rnd(x * 5.1, y * 3 + j * 1.7), k = pineAt(i, rnd(x, y)); if (n[k] >= NT) break; const px = x + u, py = y + v, s = (.45 + .75 * rnd(x + j * 9, y * 2)) * (.6 + .4 * F[3][i] / 255); set(trees[k], n[k]++, px * CELL, py * CELL, hgt(px, py) - .1, s, u * 6.3, leaf(v, k), s * (.85 + .3 * u)); }
    const bn = wet ? 0 : F[1][i] / 255 * 5; for (let j = 0; j < bn && b < 7000; j++) { if (j + rnd(y, x + j) > bn) break; const px = x + rnd(x + j, y * 2.7), py = y + rnd(x * 2.3, y + j); set(bush, b++, px * CELL, py * CELL, hgt(px, py) - .05, .6 + .7 * rnd(px, py), px * 9, tint.setRGB(1, 1, 1)); }
    if (rnd(x * 1.9, y * 2.1) < .1 + H[i] / 1500 && q < 3000) { const px = x + rnd(x, 9.1 * y), py = y + rnd(x * 4.3, y); set(rock, q++, px * CELL, py * CELL, hgt(px, py), .4 + 1.5 * rnd(px, py) ** 3, px * 5, tint.setRGB(1, 1, 1)); }
    if (e < 4.2 && !wet) {
      const gn = Math.min(1, (F[0][i] + F[2][i]) / 150) * 1100, snow = head.warm - .0135 * H[i] < 0, c = head.season < -.2 ? [.30, .25, .12] : [.13, .19, .055];
      for (let j = 0; j < gn && g < 42000; j++) { const px = x + rnd(x * 1.7 + j, y + j * .37), py = y + rnd(x + j * .73, y * 1.3 + j), w = rnd(j, x + y); if (snow) tint.setRGB(.5, .52, .52); else if (F[2][i] > 60 && w > .6) tint.setRGB(.42, .31, .1); else tint.setRGB(c[0] * (.7 + .5 * w), c[1] * (.7 + .5 * w), c[2] * (.7 + .5 * w)); set(tuft, g++, px * CELL, py * CELL, hgt(px, py) - .02, .9 + .5 * w, w * 40, tint, .6 + 1.1 * w * F[0][i] / 255 + .3); }
    }
  }
  trees.forEach((m, k) => done(m, n[k])); done(bush, b); done(rock, q); done(tuft, g);
}
const bones = many(B.BONES, 4000, 1);
function boneView() { let k = 0; for (const [x, y] of head.bones) set(bones, k++, x * CELL, y * CELL, hgt(x, y), 1, x * 7, tint.setRGB(1, 1, 1)); done(bones, k); }

// ---- loose matter, held or lying, and ground that has been dug or piled
const TONE = ['#7a5c3e', '#6b4a31', '#b7a35e', '#9c6b47', '#e8e0ca', '#8b8881', '#39434a', '#a5674a', '#6f573f', '#cdb98a', '#6d4a44', '#9fd0dc', '#2b2a2c', '#c98a2b', '#a8433a', '#5d7a3a'].map(c => new T.Color(c));
const stuff = many(new T.DodecahedronGeometry(.62).scale(.8, .8, .8).toNonIndexed(), 4000, 1, new T.MeshStandardMaterial({ roughness: .85 })), earth = many(new T.BoxGeometry(.5, .5, .5), 6000, 1, new T.MeshStandardMaterial({ roughness: 1 })), HOLE = new T.Color('#1d1611');
function stuffView() {
  let n = 0; for (const [id, k, x, y, l, w, t, hol, by, worn] of head.stuff || []) {
    const p = by >= 0 ? pos.get(by) : null; if (by >= 0 && !p) continue; let X = x * CELL, Z = y * CELL, Y = 0;
    if (p) { const a = p.a, s = p.sc || 1, f = worn === 1 ? .05 : .22, q = worn === 1 ? 0 : (id % 2 ? .27 : -.27); X = p.x * CELL + (Math.cos(a) * f - Math.sin(a) * -q) * s; Z = p.y * CELL + (-Math.sin(a) * f + Math.cos(a) * q) * s; Y = (p.h || 0) + (worn === 1 ? 1.15 : .78) * s; O.rotation.set(0, a, .3); }
    else { X += (rnd(id, 2.2) - .5) * 2; Z += (rnd(id, 5.1) - .5) * 2; Y = hgt(X / CELL, Z / CELL) + Math.max(t, .03) * .4; O.rotation.set(0, id * 2.4, 0); }
    O.position.set(X, Y, Z); O.scale.set(Math.max(.04, l), Math.max(.03, t), Math.max(.03, w)); O.updateMatrix(); stuff.setMatrixAt(n, O.matrix); stuff.setColorAt(n++, TONE[k]);
  } done(stuff, n);
}
function earthView() {
  let n = 0; for (const [cx, cy, u, v, z, m] of head.dug || []) { if (n > 5900) break; const x = cx + (u + .5) / 40, y = cy + (v + .5) / 40, b = hgt(x, y), up = z - 14; O.rotation.set(0, 0, 0); O.position.set(x * CELL, up > 0 ? b + up * .25 : b - .22, y * CELL); O.scale.set(1, up > 0 ? up : 1, 1); O.updateMatrix(); earth.setMatrixAt(n, O.matrix); earth.setColorAt(n++, up > 0 ? TONE[[8, 8, 7, 9, 5, 0, 2][m]] : HOLE); } done(earth, n);
}

// ---- fire: tongues of flame and drifting smoke
const PX = { value: 900 }, lightU = { value: 1 };
const puff = (n, smoke) => {
  const g = new T.BufferGeometry(); g.setAttribute('position', new T.BufferAttribute(new Float32Array(n * 3), 3)); g.setAttribute('seed', new T.BufferAttribute(new Float32Array(n).map((_, i) => rnd(i, 4.2)), 1)); g.setDrawRange(0, 0);
  const m = new T.Points(g, new T.ShaderMaterial({ transparent: true, depthWrite: false, blending: smoke ? T.NormalBlending : T.AdditiveBlending, uniforms: { t: wt, px: PX, lit: lightU },
    vertexShader: `attribute float seed; uniform float t,px; varying float k,sd; void main(){ sd=seed; k=fract(t*${smoke ? '.09' : '1.1'}*(.7+.6*seed)+seed*17.); vec3 p=position;
      ${smoke ? 'p.y+=3.+k*75.; p.x+=k*k*60.+6.*sin(seed*40.+k*5.); p.z+=k*22.*sin(seed*9.); float s=7.+k*34.;' : 'p.y+=.4+k*3.6; p.x+=sin(t*5.+seed*50.)*.35*k; float s=4.2*(1.-k*.75)*(.5+seed*.8);'}
      vec4 m=modelViewMatrix*vec4(p,1.); gl_Position=projectionMatrix*m; gl_PointSize=clamp(s*px/-m.z,1.5,420.); }`,
    fragmentShader: `uniform float t,lit; varying float k,sd; ${NOISE} void main(){ vec2 q=gl_PointCoord*2.-1.; ${smoke ? 'float n=nn(gl_PointCoord*4.+sd*30.+t*.15); float a=smoothstep(1.,.1,length(q)+.5*(n-.5))*.26*(1.-k)*smoothstep(0.,.12,k); gl_FragColor=vec4(mix(vec3(.16,.14,.13),vec3(.42),k)*(.25+.75*lit),a);'
      : 'q.y=-q.y; float w=.62*(1.-smoothstep(-.6,1.,q.y))+.06; float n=nn(vec2(q.x*2.+sd*20.,q.y*2.-t*3.)); float a=smoothstep(w,w*.25,abs(q.x+.25*(n-.5)))*smoothstep(-1.,-.6,q.y)*smoothstep(1.,.2,q.y+n*.5); gl_FragColor=vec4(mix(vec3(1.,.72,.28),vec3(.95,.22,.04),clamp(k*1.3+abs(q.x),0.,1.)),a*(1.-k*.6));'} }` }));
  m.frustumCulled = false; m.renderOrder = smoke ? 4 : 3; scene.add(m); return m;
};
const flames = puff(24000, 0), smoke = puff(5000, 1), glow = new T.PointLight(0xff8a30, 0, 400, 1.2); scene.add(glow);
function burnView() {
  const p = flames.geometry.attributes.position, q = smoke.geometry.attributes.position; let n = 0, k = 0, best = 1e12; glow.intensity = 0;
  for (let i = 0; i < S * S; i++) if (F[7][i]) {
    const x = i % S, y = i / S | 0; for (let j = 0; j < 14 && n < 24000; j++) { const a = x + rnd(i, j), b = y + rnd(j * 3.1, i); p.setXYZ(n++, a * CELL, hgt(a, b), b * CELL); }
    for (let j = 0; j < 3 && k < 5000; j++) q.setXYZ(k++, (x + rnd(j, i)) * CELL, hgt(x + .5, y + .5), (y + rnd(i * 2, j)) * CELL);
    const d = Math.hypot((x + .5) * CELL - ctl.target.x, (y + .5) * CELL - ctl.target.z); if (d < best) { best = d; glow.position.set((x + .5) * CELL, hgt(x + .5, y + .5) + 5, (y + .5) * CELL); glow.intensity = 900; }
  }
  flames.geometry.setDrawRange(0, n); smoke.geometry.setDrawRange(0, k); p.needsUpdate = q.needsUpdate = true;
}

// ---- creatures
const MAX = [9000, 4000, 900, 900, 4000, 4000], ADULT = [5, 55, 950, 48, 55, 66];
const herd = B.BODIES.map((g, k) => {
  const mat = vmat(), gait = new T.InstancedBufferAttribute(new Float32Array(MAX[k] * 2), 2); g.setAttribute('gait', gait);
  mat.onBeforeCompile = s => { s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute vec2 limb; attribute vec2 gait;').replace('#include <begin_vertex>', '#include <begin_vertex>\nif(limb.x!=0.&&position.y<limb.y){float a=sin(gait.x)*limb.x*gait.y*.55,l=limb.y-position.y; transformed.x+=sin(a)*l; transformed.y+=l*(1.-cos(a));}'); };
  const m = many(g, MAX[k], 1, mat); m.userData.gait = gait; return m;
});
const DOTS = 16000, dg = new T.BufferGeometry(); dg.setAttribute('position', new T.BufferAttribute(new Float32Array(DOTS * 3), 3)); dg.setAttribute('tone', new T.BufferAttribute(new Float32Array(DOTS * 4), 4));
const dots = new T.Points(dg, new T.ShaderMaterial({ transparent: true, depthWrite: false, uniforms: { pr: { value: R.getPixelRatio() } },
  vertexShader: 'attribute vec4 tone; varying vec4 c; uniform float pr; void main(){vec4 m=modelViewMatrix*vec4(position,1.); gl_Position=projectionMatrix*m; gl_Position.z-=.0006*gl_Position.w; c=vec4(tone.rgb,smoothstep(130.,320.,-m.z)); gl_PointSize=tone.a*pr;}',
  fragmentShader: 'varying vec4 c; void main(){float r=length(gl_PointCoord-.5)*2.; if(r>1.||c.a<.02)discard; gl_FragColor=vec4(mix(c.rgb,vec3(.08,.07,.05),smoothstep(.62,.8,r)),c.a*smoothstep(1.,.85,r));\n#include <colorspace_fragment>\n}' })); dots.frustumCulled = false; dots.renderOrder = 6; scene.add(dots);
const DC = COL.map(c => new T.Color(c)), DS = [4, 5.5, 8, 7, 8, 8];
const ring = new T.Mesh(new T.RingGeometry(.62, .7, 48).rotateX(-Math.PI / 2), new T.MeshBasicMaterial({ color: 0xffd27a, transparent: true, opacity: .85, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4 })); ring.visible = false; scene.add(ring);
const pos = new Map(), idx = herd.map(() => []); let rows = null, lastT = -1, lastAt = 0, gap = .15, glide = 0, want = 9;
function receive() { // new positions arrive: walk everyone there over the time until the next ones
  const now = performance.now() / 1000; if (head.t === lastT) return; gap = clamp(gap * .6 + .4 * (now - lastAt), .06, 1.4); lastAt = now; lastT = head.t;
  for (let i = 0; i < rows.length; i += COLS) {
    const id = rows[i], ox = (rnd(id, 1.3) - .5) * .42, oy = (rnd(id, 7.9) - .5) * .42, x = rows[i + 1] + ox, y = rows[i + 2] + oy; let p = pos.get(id);
    if (!p) { p = { x, y, a: -rows[i + 3], w: rnd(id, 3) * 6, v: 0 }; pos.set(id, p); } p.tx = x; p.ty = y; p.left = gap * 1.08; p.i = i; p.s = lastT;
  }
  for (const [k, p] of pos) if (p.s !== lastT) pos.delete(k);
}
function beasts(dt) {
  if (!rows) return; const n = herd.map(() => 0), dp = dg.attributes.position, dc = dg.attributes.tone; let nd = 0; idx.forEach(a => a.length = 0);
  for (const [id, p] of pos) {
    const i = p.i, l = rows[i + 4]; if (n[l] >= MAX[l]) continue; const k = p.left > dt ? dt / p.left : 1, mx = (p.tx - p.x) * k, my = (p.ty - p.y) * k; p.x += mx; p.y += my; p.left = Math.max(0, p.left - dt);
    const v = Math.hypot(mx, my) * CELL / dt; p.v += (v - p.v) * Math.min(1, dt * 6); if (v > .15) { let da = Math.atan2(-my, mx) - p.a; da = Math.atan2(Math.sin(da), Math.cos(da)); p.a += da * Math.min(1, dt * 6); }
    const s = Math.cbrt(rows[i + 5] / ADULT[l]), bed = hgt(p.x, p.y), y = Math.max(bed, surface(p.x, p.y) - 1.25 * Math.cbrt(rows[i + 5] / 55)), sleep = rows[i + 6] === 6 && p.v < .3, X = p.x * CELL, Z = p.y * CELL; p.h = y; p.sc = s;
    const cd = (X - cam.position.x) ** 2 + (y - cam.position.y) ** 2 + (Z - cam.position.z) ** 2;
    if (cd < 810000) {
      p.w += Math.min(11, p.v * 2.6 / Math.sqrt(s)) * dt; const go = Math.min(1, p.v / 1.2), m = herd[l], q = n[l]++;
      O.position.set(X, y + (sleep ? (l > 3 ? .16 * s : -.38 * s * (l ? 1 : .3)) : Math.abs(Math.cos(p.w)) * .03 * go * s), Z); O.rotation.set(0, p.a, sleep && l > 3 ? 1.5 : 0); O.scale.set(s, s, s * (.82 + .3 * Math.min(1.2, rows[i + 8]))); O.updateMatrix(); m.setMatrixAt(q, O.matrix);
      const hurt = 1 - rows[i + 9], ill = rows[i + 10] > 0 ? 1 : 0; tint.setRGB(1, 1 - .5 * hurt - .1 * ill, 1 - .5 * hurt - .35 * ill); m.setColorAt(q, tint); m.userData.gait.setXY(q, p.w, sleep ? 0 : go);
    }
    idx[l].push(id); if (cd > 16000 && nd < DOTS) { const c = DC[l]; dp.setXYZ(nd, X, y + 1.5, Z); dc.setXYZW(nd++, c.r, c.g, c.b, sel === id ? 13 : DS[l] * (rows[i + 7] < 1 ? .75 : 1)); }
    if (sel === id) {
      ring.visible = true; ring.position.set(X, y + .06, Z); ring.scale.setScalar(Math.max(.5, s) * [.6, 1.3, 2.6, 1.2, 1, 1][l]);
      if (follow) {
        v3.set(X, y + [.2, .8, 1.5, .6, 1.15, 1.15][l] * s, Z).sub(ctl.target); const q = glide > 0 ? 1 - Math.exp(-dt * 5) : 1 - Math.exp(-dt * 12); v3.multiplyScalar(q); ctl.target.add(v3); cam.position.add(v3);
        if (glide > 0) { glide -= dt; v3.copy(cam.position).sub(ctl.target); const len = v3.length(), to = len + (want - len) * (1 - Math.exp(-dt * 4)); v3.normalize(); const e = Math.asin(clamp(v3.y, -1, 1)), e2 = e + (.3 - e) * (1 - Math.exp(-dt * 3)), hz = Math.hypot(v3.x, v3.z) || 1; v3.set(v3.x / hz * Math.cos(e2), Math.sin(e2), v3.z / hz * Math.cos(e2)).multiplyScalar(to); cam.position.copy(ctl.target).add(v3); }
      }
    }
  }
  herd.forEach((m, j) => { done(m, n[j]); m.userData.gait.needsUpdate = true; }); dg.setDrawRange(0, nd); dp.needsUpdate = dc.needsUpdate = true;
}

// ---- live data
async function poll(full) {
  const r = await fetch('/state' + (full ? '?f' : '')); if (!r.ok) throw 0; const b = await r.arrayBuffer(), n = new DataView(b).getUint32(0, true), h = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))); let again = false;
  if (h.serial !== serial) {
    const q = await (await fetch('/land')).arrayBuffer(); S = h.S; H = new Float32Array(q, 0, S * S); LEVEL = new Float32Array(q, S * S * 4, S * S); MASK = new Uint8Array(q, S * S * 8, S * S); DEEP = new Float32Array(q.slice(S * S * 9)); pos.clear(); shut(); makeGround(); serial = h.serial; farAge = -1e9; again = !full; if (again) F = null;
  }
  if (!h.hist && head) { h.hist = head.hist; h.stuff = head.stuff; h.dug = head.dug; } head = h; rows = new Float32Array(b, 4 + n, h.n * COLS); receive();
  if (h.fields) { const o = 4 + n + h.n * COLS * 4; F = []; for (let i = 0; i < NF; i++) F.push(new Uint8Array(b, o + i * S * S, S * S)); paint(); makeRivers(); if (performance.now() - farAge > 9000) plantFar(); stale = true; burnView(); boneView(); earthView(); spark(); }
  $('msg').style.display = h.building ? 'block' : 'none'; hud(); return again;
}
LABEL.forEach((l, i) => {
  const b = document.createElement('button'); b.className = 'row'; b.title = 'Follow one of them'; b.innerHTML = `<i class="dot" style="background:${COL[i]}"></i><span>${l}</span><span class="num" id="c${i}">0</span>`;
  b.onclick = () => { const a = idx[i]; if (a.length) pick(a[Math.random() * a.length | 0]); }; $('rows').append(b);
});
const pace = s => s < 1 ? s.toFixed(2) + ' s per day' : s < 90 ? s.toFixed(s < 10 ? 1 : 0) + ' s per day' : (s / 60).toFixed(1) + ' min per day';
function hud() {
  const y = head.t / head.year, f = y % 1, d = (head.t % head.day) / head.day, se = f < .25 ? 'Late winter' : f < .5 ? 'Spring' : f < .75 ? 'Summer' : 'Autumn', part = head.light < .15 ? 'night' : d < .35 ? 'morning' : d < .65 ? 'midday' : 'evening';
  $('yr').textContent = 'Year ' + Math.floor(y);
  $('sub').innerHTML = `${se}, ${part}<br>${head.warm.toFixed(0)} °C at the coast${head.storm ? ', stormy' : ''}<br>${head.rain < .75 ? 'Dry years' : head.rain > 1.3 ? 'Wet years' : 'Normal rain'}${head.sea < -5 ? ', sea very low' : ''}${head.fires ? '<br>Wildfire burning' : ''}`;
  head.count.forEach((c, i) => $('c' + i).textContent = c ? c.toLocaleString() : 'gone'); $('rate').textContent = head.speed ? pace(head.day / Math.max(.5, head.real)) : 'Paused';
  document.querySelectorAll('[data-s]').forEach(q => q.classList.toggle('on', +q.dataset.s === head.speed));
}
function spark() {
  const g = $('spark').getContext('2d'), h = head.hist; g.clearRect(0, 0, 480, 140); if (!h || h.length < 2) return;
  COL.forEach((col, i) => { const mx = Math.max(1, ...h.map(r => r[i + 1])); g.strokeStyle = col; g.lineWidth = i > 3 ? 4 : 2; g.globalAlpha = i > 3 ? 1 : .65; g.beginPath(); h.forEach((r, k) => { const x = k / (h.length - 1) * 476 + 2, y = 134 - r[i + 1] / mx * 126; k ? g.lineTo(x, y) : g.moveTo(x, y); }); g.stroke(); }); g.globalAlpha = 1;
}
const post = u => fetch(u, { method: 'POST', headers: { 'X-World': '1' } }), pacing = s => { if (head) head.speed = s; post('/speed?x=' + s); };
function shut() { if (sel !== null && before !== null && head && head.speed === 1) pacing(before); before = null; sel = null; follow = false; ring.visible = false; $('one').style.display = 'none'; }
async function card() {
  if (sel === null) return; const id = sel, d = await (await fetch('/one?id=' + id)).json(), e = $('one'); if (sel !== id) return;
  if (d.dead) { e.innerHTML = '<h2>Died</h2><p>This one is no longer alive.</p><button class="b" id="cl">Close</button>'; ring.visible = false; follow = false; }
  else {
    const bar = (l, v) => `<span>${l}</span><div class="m"><i style="width:${clamp(v, 0, 1) * 100}%"></i></div>`, top = e.scrollTop;
    e.innerHTML = `<h2>${KIND[d.kind]}, ${d.sex}</h2><p>${d.age.toFixed(1)} years old${d.age < d.mature ? ' (young)' : ''}, ${d.mass.toFixed(d.mass < 10 ? 1 : 0)} kg. ${d.doing[0].toUpperCase() + d.doing.slice(1)}${d.sick ? ', sick' : ''}${d.pregnant ? ', pregnant' : ''}.<br>Generation ${d.gen}, ${d.kids} living ${d.kids === 1 ? 'child' : 'children'}.</p>
      <p><button class="b" id="fo">${follow ? 'Stop following' : 'Follow'}</button> <button class="b" id="cl">Close</button></p><div class="g">${bar('Fed', d.full)}${bar('Watered', d.water)}${bar('Rested', 1 - d.tired)}${bar('Health', d.health)}</div>${d.holding.length ? `<p style="margin-top:10px">Holding ${d.holding.join(' and ')}.</p>` : ''}<h2 style="margin-top:12px">Born with</h2><div class="g">${d.genes.map(g => bar(g[0], g[1])).join('')}</div>`; e.scrollTop = top;
    $('fo').onclick = () => { follow = !follow; glide = follow ? 2 : 0; card(); };
  }
  e.style.display = 'block'; $('cl').onclick = shut;
}
function pick(id) { // click on anyone: the camera goes to them and stays with them, and time slows to walking pace
  if (sel === null && head.speed > 1) { before = head.speed; pacing(1); } sel = id; follow = true; glide = 2.2; const p = pos.get(id), l = p ? rows[p.i + 4] : 4; want = [3.5, 8, 15, 7, 7.5, 7.5][l]; card();
  if (p) { const t = new T.Vector3(p.x * CELL, hgt(p.x, p.y) + 1, p.y * CELL); if (ctl.target.distanceTo(t) > 60) { v3.copy(cam.position).sub(ctl.target).normalize().multiplyScalar(70); ctl.target.copy(t); cam.position.copy(t).add(v3); } }
}
let dn = null; R.domElement.addEventListener('pointerdown', e => { dn = [e.clientX, e.clientY]; glide = 0; });
R.domElement.addEventListener('pointerup', e => {
  if (!dn || Math.hypot(e.clientX - dn[0], e.clientY - dn[1]) > 5 || !rows) return; let best = null, bd = 1e9;
  for (const [id, p] of pos) { const s = p.sc || 1; v3.set(p.x * CELL, (p.h || 0) + .8 * s, p.y * CELL); const dist = v3.distanceTo(cam.position); v3.project(cam); if (v3.z > 1) continue; const reach = Math.max(14, PX.value * s * 1.1 / dist), d = Math.hypot((v3.x + 1) / 2 * innerWidth - e.clientX, (1 - v3.y) / 2 * innerHeight - e.clientY); if (d < reach && d + dist * .002 < bd) { bd = d + dist * .002; best = id; } }
  if (best !== null) pick(best);
});
addEventListener('keydown', e => { if (e.key === 'Escape') shut(); });
document.querySelectorAll('[data-s]').forEach(b => b.onclick = () => { before = null; pacing(+b.dataset.s); });
$('nw').onclick = () => { $('msg').style.display = 'block'; post('/new?seed=' + (Math.random() * 1e6 | 0)); };
(async () => {
  let n = 0;
  for (;;) { try { const again = await poll(n % 24 === 0); n = again ? 0 : n + 1; if (n % 8 === 0 && $('cl')?.offsetParent && sel !== null) card(); } catch (e) { if (e) console.warn(e); await new Promise(r => setTimeout(r, 400)); } await new Promise(r => setTimeout(r, 80)); }
})();

// ---- drawing
let last = performance.now(), L = .8; const cN = new T.Color('#0f1828'), cD = new T.Color('#b4cbd3'), cE = new T.Color('#dda273'), hN = new T.Color('#070c18'), hD = new T.Color('#4f86b4'), moon = new T.Color('#8fa9d8'), lo = dome.material.uniforms.lo.value, hi = dome.material.uniforms.hi.value;
function draw(now) {
  const dt = clamp((now - last) / 1000, .001, .1); last = now; frame++; wt.value = now / 1000; ctl.update(); if (!head || !H || !F) { R.render(scene, cam); return; }
  beasts(dt); L += (head.light - L) * Math.min(1, dt * 3); lightU.value = L;
  const floor = Math.max(head.sea, hgt(cam.position.x / CELL, cam.position.z / CELL)) + .7; if (cam.position.y < floor) cam.position.y = floor; if (!follow) { const g = Math.max(head.sea, hgt(ctl.target.x / CELL, ctl.target.z / CELL)), dy = (g + 1 - ctl.target.y) * Math.min(1, dt * 4); ctl.target.y += dy; cam.position.y += dy; }
  const f = cam.position.distanceTo(ctl.target), high = cam.position.y - floor; cam.near = clamp(Math.min(f * .05, high * .25 + .15), .15, 40); cam.updateProjectionMatrix(); PX.value = innerHeight * R.getPixelRatio() / 2 / Math.tan(cam.fov * Math.PI / 360);
  const d = (head.t % head.day) / head.day, a = (d - .25) * Math.PI * 2, up = Math.max(.2, Math.sin(a)), low = Math.max(0, 1 - Math.abs(L - .45) * 2.6);
  lo.copy(cN).lerp(cD, L).lerp(cE, low * .5); hi.copy(hN).lerp(hD, L); if (head.storm) { lo.multiplyScalar(.8); hi.lerp(lo, .6); } scene.fog.color.copy(lo); scene.fog.near = 900 + f * .8; scene.fog.far = 11000 + f * 2.2; dome.position.copy(cam.position); sea.position.x = floorM.position.x = cam.position.x; sea.position.z = floorM.position.z = cam.position.z;
  const r = clamp(f * .9, 22, 2600), sh = sun.shadow.camera; sun.target.position.copy(ctl.target); sun.position.set(ctl.target.x + Math.cos(a) * 3000, ctl.target.y + up * 3000, ctl.target.z + 1100);
  if (Math.abs(sh.right - r) > r * .08) { sh.left = sh.bottom = -r; sh.right = sh.top = r; sh.near = 100; sh.far = 7000; sh.updateProjectionMatrix(); sun.shadow.bias = -.00012 - r * 1e-7; sun.shadow.normalBias = r * .0018; }
  sun.intensity = 1.1 + 2.15 * L; sun.color.setRGB(1, .93 - .2 * low, .84 - .42 * low).lerp(moon, 1 - Math.min(1, L * 2.2)); sky.intensity = 1.25 + .25 * L; sea.position.y += (head.sea - sea.position.y) * Math.min(1, dt); plantNear(); if (f < 400) stuffView(); else stuff.count = 0; R.render(scene, cam);
}
const tick = now => { requestAnimationFrame(tick); draw(now); }; requestAnimationFrame(tick);
window.__v = { cam, ctl, pick, idx, draw, shut, pos, hgt, R, get head() { return head; }, get F() { return F; } };
