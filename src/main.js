import '@fontsource-variable/schibsted-grotesk/wght.css';
import './style.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { createStudio, LIGHTS } from './studio.js';
import { Cloth, SUBSTEPS } from './cloth.js';
import { PIECES } from './pieces.js';
import { createTools, TOOLS } from './tools.js';
import { Body, Surface } from './body.js';
import { FABRICS, PATTERNS, COLORS, dress } from './fabrics.js';

const $ = id => document.getElementById(id), stage = $('stage'), calm = matchMedia('(prefers-reduced-motion: reduce)');
const state = { piece: 'xaile', pose: 'pe', fabric: 'la', pattern: 'xadrez', color: COLORS[0][0], light: 'retrato', wind: 0, windDir: 0, slow: false, turn: false, compare: false, ref: 'portrait' };
const VIEWS = { corpo: ['Corpo', [0, 0.77, 0], 2.02, 0], busto: ['Busto', [0, 1.35, 0], 0.76, 0], rosto: ['Rosto', [0, 1.49, 0.02], 0.35, 0], perfil: ['Perfil', [0, 1.42, 0], 0.6, 78], costas: ['Costas', [0, 0.77, 0], 2.02, 180] };
const WIDE = { abertos: 0.9, acenar: 0.68 };                                                        // poses that need more room at the sides
const REFS = { portrait: ['Retrato', '/refs/retrato.webp', 'Arrasta a linha para comparar. O modelo é visto da mesma posição de onde o retrato foi tirado.'], photo: ['Fotografia original', '/refs/foto.jpg', 'Arrasta a linha para comparar. Nesta fotografia há um sorriso e o modelo tem expressão neutra, por isso a boca e as bochechas não coincidem.'] };

let studio, controls, field, cameras, cloth, mesh, dirty = true, tween = null, quiet = 0, saved = null, tools = null, film = null, body = null;
const wake = () => { dirty = true; quiet = 0; };

function segmented(id, items, key, onPick) {
  const box = $(id);
  for (const [value, label, note, color] of items) {
    const b = document.createElement('button'); b.type = 'button'; b.setAttribute('role', 'radio'); b.dataset.value = value;
    if (color) { b.style.setProperty('--c', color); b.setAttribute('aria-label', label); b.title = label; } else { b.textContent = label; if (note) { const s = document.createElement('small'); s.textContent = note; b.append(s); } }
    b.onclick = () => { state[key] = value; mark(); onPick(value); }; box.append(b);
  }
  const mark = () => { for (const b of box.children) { const on = b.dataset.value === String(state[key]); b.setAttribute('aria-checked', on); b.tabIndex = on ? 0 : -1; } };
  box.addEventListener('keydown', e => {
    const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key]; if (!d) return; e.preventDefault(); e.stopPropagation();
    const l = [...box.children], next = l[(l.indexOf(document.activeElement) + d + l.length) % l.length]; next.focus(); next.click();
  });
  mark(); return mark;
}

// The drawable form of the cloth. Built again whenever a cut changes the mesh.
function shape() {
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(cloth.x, 3).setUsage(THREE.DynamicDrawUsage)); g.setAttribute('uv', new THREE.BufferAttribute(cloth.uvs, 2)); g.setIndex(new THREE.BufferAttribute(cloth.indices, 1));
  g.computeVertexNormals(); g.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0.9, 0), 3); g.userData.version = cloth.version; return g;
}
function changed() {
  if (cloth && mesh.geometry.userData.version !== cloth.version) { mesh.geometry.dispose(); mesh.geometry = shape(); }
  $('release').disabled = !cloth?.fastened; $('undo').disabled = !tools.canUndo; wake();                // nothing left to undo or unfasten
}

function wear(id) {
  if (mesh) { studio.scene.remove(mesh); mesh.geometry.dispose(); } cloth = null; const none = id === 'nenhuma'; $('fabric-box').hidden = $('motion-box').hidden = none;
  if (!none) {
    const pose = body.id; body.snap('pe'); cloth = new Cloth(PIECES[id].build(), field, body);                // garments are put on standing, then she goes back to her pose
    if (pose !== 'pe') body.go(pose); mesh = new THREE.Mesh(shape(), mesh?.material ?? new THREE.MeshPhysicalMaterial({ side: THREE.DoubleSide })); mesh.castShadow = mesh.receiveShadow = true; studio.scene.add(mesh); restyle(); breeze();
    if (calm.matches) hurry();
  }
  $('tools').hidden = none; tools.forget(); changed();
}
// Everything at once, for people who prefer no motion.
function hurry() { for (let i = 0; i < 150; i++) { body.step(1 / 60, SUBSTEPS); cloth?.step(1 / 60); } if (cloth) { mesh.geometry.attributes.position.needsUpdate = true; mesh.geometry.computeVertexNormals(); } studio.setStool(body.surface.stool); wake(); }
async function pose(id) {
  try { await body.ready(id); } catch (e) { console.error(e); return; } if (state.pose !== id || body.id === id) return;
  body.go(id); const view = $('views').querySelector('[aria-pressed=true]'); if (view) goTo(view.dataset.view); if (calm.matches) hurry(); wake();
}
function restyle() { if (!cloth) return; dress(mesh.material, state); const f = FABRICS[state.fabric]; Object.assign(cloth, { bend: f.bend, weight: f.weight, damping: f.damping, friction: f.friction }); wake(); }
function breeze() {
  const a = state.windDir * Math.PI / 180, s = state.wind; if (cloth) cloth.wind = [-Math.sin(a) * s, s * 0.06, -Math.cos(a) * s];
  $('wind-out').value = s === 0 ? 'Parado' : s < 3 ? 'Brisa' : s < 7 ? 'Vento' : 'Forte'; const d = state.windDir, m = Math.abs(d); $('dir-out').value = m <= 30 ? 'De frente' : m >= 150 ? 'De trás' : d > 0 ? 'Da direita' : 'Da esquerda'; wake();
}

function goTo(id, instant = calm.matches) {
  const [, at, size, turn] = VIEWS[id], { camera } = studio, head = body.head(state.pose), t = at.map((v, i) => v + head[i] * (size > 1 ? (i === 1 ? 0.45 : 0) : 1)), fov = Math.tan(camera.fov * Math.PI / 360), wide = Math.max(1, (size > 1 ? WIDE[state.pose] ?? 0.62 : 0.95) / camera.aspect), dist = size / 2 / fov * wide, a = turn * Math.PI / 180;
  const to = { p: new THREE.Vector3(t[0] + Math.sin(a) * dist, t[1] + dist * 0.035, t[2] + Math.cos(a) * dist), t: new THREE.Vector3(...t) }; for (const b of $('views').children) b.setAttribute('aria-pressed', b.dataset.view === id);
  if (instant) { camera.position.copy(to.p); controls.target.copy(to.t); controls.update(); tween = null; } else {
    const polar = p => new THREE.Spherical().setFromVector3(p), from = polar(camera.position.clone().sub(controls.target)), end = polar(to.p.clone().sub(to.t)); let turnBy = end.theta - from.theta; turnBy = Math.atan2(Math.sin(turnBy), Math.cos(turnBy)); tween = { from, end, turnBy, t0: controls.target.clone(), t1: to.t, k: 0 };
  }
  wake();
}

function compare(on) {
  state.compare = on; $('compare').hidden = $('refs').hidden = $('ref-note').hidden = !on; $('ref-note').textContent = REFS[state.ref][2]; $('views').hidden = $('atelier').hidden = on; $('tools').hidden = on || !cloth; $('compare-toggle').setAttribute('aria-pressed', on); $('compare-toggle').textContent = on ? 'Voltar ao ateliê' : 'Comparar com a fotografia';
  const { camera } = studio; controls.enabled = !on; tween = null; if (mesh) mesh.visible = !on; studio.setExact(on);
  if (on) { if (!saved) { saved = { p: camera.position.clone(), t: controls.target.clone(), fov: camera.fov, body: body.state() }; body.snap('pe'); studio.setStool(null); } $('ref').src = REFS[state.ref][1]; frame(); } else if (saved) { camera.fov = saved.fov; camera.position.copy(saved.p); controls.target.copy(saved.t); camera.updateProjectionMatrix(); controls.update(); body.restore(saved.body); studio.setStool(body.surface.stool); saved = null; }
  resize();
}
// Put the camera exactly where the photograph was taken from, and the photograph exactly over the view.
function frame() {
  const c = cameras[state.ref], { camera } = studio, W = stage.clientWidth, H = stage.clientHeight, h = Math.min(H, W / c.aspect), w = h * c.aspect, box = $('compare');
  camera.position.fromArray(c.position); camera.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(...[c.right, c.up, c.back].map(v => new THREE.Vector3(...v)))); camera.fov = 2 * Math.atan(Math.tan(c.fov * Math.PI / 360) * H / h) * 180 / Math.PI; camera.updateProjectionMatrix();
  Object.assign(box.style, { width: w + 'px', height: h + 'px', left: (W - w) / 2 + 'px', top: (H - h) / 2 + 'px' }); wake();
}
function wipe() { const v = +$('wipe').value; $('ref').style.clipPath = `inset(0 ${100 - v}% 0 0)`; $('divider').style.left = v + '%'; }

function resize() { const w = stage.clientWidth, h = stage.clientHeight; if (!w || !h) return; studio.resize(w, h); if (state.compare) frame(); wake(); }

function simulate(dt) {
  if (state.compare || tools.frozen) return; const moving = field.moving; if (!moving && (!cloth || (quiet > 1.2 && !cloth.grab && state.wind === 0))) return;
  simulate.debt = Math.min((simulate.debt ?? 0) + dt * (state.slow ? 0.2 : 1), 1 / 30); let moved = false; while (simulate.debt >= 1 / 60) { body.step(1 / 60, SUBSTEPS); cloth?.step(1 / 60); simulate.debt -= 1 / 60; moved = true; }
  if (moving) { studio.setStool(field.stool); dirty = true; quiet = 0; } if (!cloth) return;
  if (moved || state.slow) { mesh.geometry.attributes.position.needsUpdate = true; mesh.geometry.computeVertexNormals(); dirty = true; }
  let fast = 0; for (let i = 0; i < cloth.v.length; i += 3) fast = Math.max(fast, Math.abs(cloth.v[i]), Math.abs(cloth.v[i + 1]), Math.abs(cloth.v[i + 2])); quiet = fast < 0.06 ? quiet + dt : 0;
}

function loop() {
  let last = performance.now();
  studio.renderer.setAnimationLoop(now => {
    const dt = Math.min((now - last) / 1000, 0.1); last = now; simulate(dt);
    if (tween) { const w = tween; w.k = Math.min(1, w.k + dt / 0.9); const e = 1 - (1 - w.k) ** 3, s = new THREE.Spherical(w.from.radius + (w.end.radius - w.from.radius) * e, w.from.phi + (w.end.phi - w.from.phi) * e, w.from.theta + w.turnBy * e); controls.target.lerpVectors(w.t0, w.t1, e); studio.camera.position.setFromSpherical(s).add(controls.target); if (w.k === 1) tween = null; dirty = true; }
    controls.autoRotate = (state.turn || !!film) && !tween; controls.autoRotateSpeed = film ? 60 / FILM : 3; if (!state.compare && controls.update(dt)) dirty = true;
    if (dirty || film) { tools.place(); if (film) tools.hide(true); studio.renderer.render(studio.scene, studio.camera); dirty = false; }
  });
}

function save(blob, name) { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); }
function capture() {
  tools.hide(true); studio.renderer.render(studio.scene, studio.camera); studio.renderer.domElement.toBlob(b => save(b, `tina-${state.compare ? 'rosto' : state.piece}.png`), 'image/png'); wake();
}
// One full turn around the model, recorded in the browser.
const FILM = 6;
function record() {
  if (film) return film.stop(); const b = $('film'), type = ['video/mp4;codecs=avc1.42E01E', 'video/webm;codecs=vp9', 'video/webm'].find(t => MediaRecorder.isTypeSupported(t)), parts = [], stream = studio.renderer.domElement.captureStream(30); if (state.compare) compare(false);
  film = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 9e6 }); film.ondataavailable = e => parts.push(e.data); let left = FILM; const tick = setInterval(() => { b.textContent = `A gravar, faltam ${--left} s`; if (left <= 0) film?.stop(); }, 1000);
  film.onstop = () => { clearInterval(tick); for (const t of stream.getTracks()) t.stop(); film = null; b.textContent = 'Gravar vídeo'; b.setAttribute('aria-pressed', false); save(new Blob(parts, { type }), `tina-${state.piece}.${type.startsWith('video/mp4') ? 'mp4' : 'webm'}`); wake(); };
  b.textContent = `A gravar, faltam ${left} s`; b.setAttribute('aria-pressed', true); film.start();
}
function surprise() { for (const id of ['pieces', 'fabrics', 'patterns', 'colors']) { const l = [...$(id).children].filter(b => b.dataset.value !== 'nenhuma' && b.getAttribute('aria-checked') !== 'true'); l[Math.floor(Math.random() * l.length)].click(); } }

// Positions and bone weights of every vertex of the model, in one list.
function skinOf(root) {
  const all = []; root.traverse(o => { if (o.isSkinnedMesh) all.push(o.geometry.attributes); }); const n = all.reduce((s, a) => s + a.position.count, 0), out = { position: new Float32Array(n * 3), joint: new Uint8Array(n * 4), weight: new Float32Array(n * 4) }; let o = 0;
  for (const { position: p, skinIndex: j, skinWeight: w } of all) { out.position.set(p.array, o * 3); out.joint.set(j.array, o * 4); for (let i = 0; i < w.count; i++) for (let k = 0; k < 4; k++) out.weight[(o + i) * 4 + k] = w.getComponent(i, k); o += p.count; } return out;
}

async function start() {
  try { studio = createStudio($('view')); } catch (e) { console.error(e); throw new Error('Este browser não consegue mostrar 3D neste computador (WebGL indisponível). Experimenta noutro, por exemplo no Firefox.'); }
  const { camera, renderer } = studio; controls = new OrbitControls(camera, renderer.domElement); Object.assign(controls, { enableDamping: true, dampingFactor: 0.08, minDistance: 0.45, maxDistance: 9, maxPolarAngle: Math.PI * 0.53, zoomToCursor: true, screenSpacePanning: true });
  controls.addEventListener('start', () => { tween = null; for (const b of $('views').children) b.setAttribute('aria-pressed', false); });
  const loader = new GLTFLoader(), bar = $('progress');
  const [gltf, sdf, cams, poses] = await Promise.all([loader.loadAsync('/models/avatar.glb', e => { if (e.total) bar.style.transform = `scaleX(${e.loaded / e.total})`; }), Surface.load('/models', 'collider'), fetch('/models/cameras.json').then(r => r.json()), fetch('/models/poses.json').then(r => r.json())]);
  field = sdf; cameras = cams; studio.avatar = gltf.scene; studio.addAvatar(gltf.scene); studio.setLight(state.light); body = new Body(poses, field, skinOf(gltf.scene), gltf.scene);

  segmented('pieces', [...Object.entries(PIECES).map(([k, p]) => [k, p.name, p.note]), ['nenhuma', 'Sem peça', 'Só o modelo']], 'piece', wear); segmented('poses', Object.entries(poses.poses).map(([k, p]) => [k, p.name]), 'pose', pose); segmented('fabrics', Object.entries(FABRICS).map(([k, f]) => [k, f.name]), 'fabric', restyle);
  segmented('patterns', Object.entries(PATTERNS), 'pattern', restyle); segmented('colors', COLORS.map(([c, n]) => [c, n, '', c]), 'color', restyle); segmented('lights', Object.entries(LIGHTS).map(([k, l]) => [k, l.name]), 'light', v => { studio.setLight(v); document.documentElement.dataset.light = v; wake(); });
  segmented('refs', Object.entries(REFS).map(([k, r]) => [k, r[0]]), 'ref', () => compare(true));
  Object.entries(VIEWS).forEach(([k, v], i) => { const b = document.createElement('button'); b.textContent = v[0]; b.dataset.view = k; b.title = `Tecla ${i + 1}`; b.onclick = () => goTo(k); $('views').append(b); });
  $('wind').oninput = e => { state.wind = +e.target.value; breeze(); }; $('wind-dir').oninput = e => { state.windDir = +e.target.value; breeze(); };
  $('reset').onclick = () => tools.reset(); $('release').onclick = () => tools.release(); $('undo').onclick = () => tools.undo(); $('surprise').onclick = surprise; $('turn').onclick = e => { state.turn = !state.turn; e.currentTarget.setAttribute('aria-pressed', state.turn); wake(); };
  if ($('view').captureStream && window.MediaRecorder) $('film').onclick = record; else $('film').hidden = true; $('slow').onclick = e => { state.slow = !state.slow; e.currentTarget.setAttribute('aria-pressed', state.slow); wake(); };
  $('compare-toggle').onclick = () => compare(!state.compare); $('wipe').oninput = wipe; $('shot').onclick = capture;
  tools = createTools({ canvas: renderer.domElement, line: $('cut-line'), tip: $('tip'), say: t => { const h = $('tool-hint'); h.textContent = t; h.classList.remove('fresh'); void h.offsetWidth; h.classList.add('fresh'); }, studio, controls, field, cloth: () => cloth, mesh: () => mesh, body, off: () => state.compare, wake, changed });
  const pick = id => { tools.use(id); for (const b of $('tool-list').children) b.setAttribute('aria-pressed', b.dataset.tool === id); };
  for (const [id, [name, letter, icon]] of Object.entries(TOOLS)) { const b = document.createElement('button'); b.innerHTML = `${icon}<span>${name}</span>`; b.dataset.tool = id; b.title = `Tecla ${letter.toUpperCase()}`; b.onclick = () => pick(id); $('tool-list').append(b); } pick('desapertar');
  addEventListener('keydown', e => {
    if (e.target.matches('input')) return; if ((e.metaKey || e.ctrlKey) && e.key === 'z' && !state.compare) { e.preventDefault(); return tools.undo(); } if (e.metaKey || e.ctrlKey || e.altKey) return;
    const own = Object.keys(TOOLS).find(k => TOOLS[k][1] === e.key.toLowerCase()); if (own && cloth && !state.compare) pick(own); if (e.key === 'z' && !state.compare) tools.undo();
    const v = Object.keys(VIEWS)[+e.key - 1]; if (v && !state.compare) goTo(v); if (e.key === 'r' && !state.compare) tools.reset(); if (e.key === 'Escape' && state.compare) compare(false);
  });
  new ResizeObserver(resize).observe(stage); resize(); wipe(); wear(state.piece); goTo('corpo', true); loop(); tools.place(); renderer.render(studio.scene, camera); $('loading').hidden = true; window.__ready = true; (async () => { for (const id in poses.poses) await body.ready(id); })().catch(() => {});
  if (import.meta.env.DEV) window.__app = { state, studio, controls, get cloth() { return cloth; }, get tools() { return tools; }, get body() { return body; }, wear, pose, goTo, compare, restyle, breeze, simulate, wake, draw() { if (mesh) { mesh.geometry.attributes.position.needsUpdate = true; mesh.geometry.computeVertexNormals(); } studio.renderer.render(studio.scene, studio.camera); } };
}
start().catch(e => { console.error(e); $('loading').classList.add('failed'); $('loading-text').textContent = e.message.startsWith('Este browser') ? e.message : 'Não foi possível carregar o modelo. Atualiza a página para tentar de novo.'; });
