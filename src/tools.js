// What the pointer does on the stage: undo fasteners, pull, cut and pin the cloth.
import * as THREE from 'three';
import { cutCloth } from './cut.js';

const svg = d => `<svg viewBox="0 0 24 24" aria-hidden="true">${d}</svg>`;
export const TOOLS = {
  desapertar: ['Desapertar', 'd', svg('<circle cx="12" cy="12" r="8"/><path d="M9.5 9.5h.01M14.5 9.5h.01M9.5 14.5h.01M14.5 14.5h.01"/>'), 'Toca num fecho para o abrir. Arrasta o tecido para o puxar.'],
  cortar: ['Cortar', 'c', svg('<circle cx="6" cy="6.5" r="2.5"/><circle cx="6" cy="17.5" r="2.5"/><path d="M8.2 8 20 16.5M8.2 16 20 7.5"/>'), 'Traça uma linha sobre o tecido. O corte abre quando largares.'],
  prender: ['Prender', 'p', svg('<circle cx="15.5" cy="7.5" r="3.5"/><path d="M13 10 4.5 19.5"/>'), 'Toca no tecido para pôr um alfinete, ou puxa-o e larga onde o queres preso.'],
};
const ROOM = 7000, DEEP = 12;                                                                   // most vertices a garment may reach; steps of undo

export function createTools({ canvas, line, tip, say, studio, controls, field, cloth, mesh, body, off, wake, changed }) {
  const ray = new THREE.Raycaster(), at = new THREE.Vector2(), plane = new THREE.Plane(), hit = new THREE.Vector3(), p3 = new THREE.Vector3(), q3 = new THREE.Vector3(), { camera, scene } = studio;
  let tool = 'desapertar', past = [], act = null, hover = null;

  const grad = [0, 0, 0];

  // --- fasteners you can see ---------------------------------------------------------------
  const brass = new THREE.MeshStandardMaterial({ color: '#d2a552', metalness: 0.75, roughness: 0.34 }), red = new THREE.MeshStandardMaterial({ color: '#d02c3a', roughness: 0.3 }), rope = new THREE.MeshStandardMaterial({ color: '#c9a765', roughness: 0.8 });
  const stud = new THREE.LatheGeometry([[0, 0.0016], [0.0055, 0.0016], [0.0082, 0.0042], [0.0104, 0.0038], [0.0112, 0.0012], [0.0104, 0]].reverse().map(p => new THREE.Vector2(p[0] * 1.15, p[1] * 1.15)), 28), head = new THREE.SphereGeometry(0.0062, 18, 12);
  // A cord between two points of the cloth: it sags a little and rests on the body.
  const hang = (a, b, sag) => { const l = []; for (let i = 0; i <= 12; i++) { const t = i / 12, p = a.clone().lerp(b, t); p.y -= sag * 4 * t * (1 - t); for (let k = 0; k < 4; k++) { const d = field.sample(p.x, p.y, p.z, grad) - 0.008, n = Math.hypot(...grad); if (d >= 0 || n < 1e-6) break; p.x -= grad[0] / n * d; p.y -= grad[1] / n * d; p.z -= grad[2] / n * d; } l.push(p); } return new THREE.CatmullRomCurve3(l); };
  const c = document.createElement('canvas'); c.width = c.height = 96; const g = c.getContext('2d'); for (const [w, s] of [[13, 'rgba(29,34,56,.55)'], [7, '#fffdf8']]) { g.lineWidth = w; g.strokeStyle = s; g.beginPath(); g.arc(48, 48, 38, 0, 7); g.stroke(); }
  const ringMat = new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), sizeAttenuation: false, transparent: true, depthWrite: false, toneMapped: false }), group = new THREE.Group(), marks = []; ringMat.map.colorSpace = THREE.SRGBColorSpace; scene.add(group);
  function mark(i) {
    if (marks[i]) return marks[i]; const m = { knob: new THREE.Mesh(stud, brass), cord: new THREE.Mesh(new THREE.BufferGeometry(), rope), ends: [new THREE.Vector3(9, 9, 9), new THREE.Vector3()], mid: new THREE.Vector3(), ring: new THREE.Sprite(ringMat), at: new THREE.Vector3() }; m.knob.castShadow = m.cord.castShadow = true; group.add(m.knob, m.cord, m.ring); return marks[i] = m;
  }
  const up = new THREE.Vector3(0, 1, 0), vertex = (v, i) => { const x = cloth().x; return v.set(x[i * 3], x[i * 3 + 1], x[i * 3 + 2]); };
  // Puts every button where its piece of cloth is. Called before each frame is drawn.
  function place() {
    const k = cloth(), ties = k && !off() ? k.ties : [], normals = mesh()?.geometry.attributes.normal, px = 2 * Math.tan(camera.fov * Math.PI / 360) / canvas.clientHeight;
    for (let i = 0; i < Math.max(ties.length, marks.length); i++) {
      const m = mark(i), t = ties[i]; m.tie = t; m.knob.visible = !!t; m.ring.visible = !!t?.on && tool === 'desapertar' && !act?.clean; m.cord.visible = false; if (!t) continue;
      vertex(m.at, t.at); const link = t.on && t.links[0], n = p3.fromBufferAttribute(normals, t.at); if (field.sample(m.at.x, m.at.y, m.at.z, grad) < 0.5 && n.x * grad[0] + n.y * grad[1] + n.z * grad[2] < 0) n.negate();
      if (link) { vertex(q3, link[1]); const long = q3.distanceTo(m.at); if (long > 0.025) {
        m.cord.visible = true; if (m.ends[0].distanceTo(m.at) + m.ends[1].distanceTo(q3) > 0.002) { m.ends[0].copy(m.at); m.ends[1].copy(q3); const line = hang(m.at, q3, long * 0.2); m.cord.geometry.dispose(); m.cord.geometry = new THREE.TubeGeometry(line, 24, 0.0024, 7); line.getPoint(0.5, m.mid); }
        m.at.copy(m.mid); if (field.sample(m.at.x, m.at.y, m.at.z, grad) < 0.5) n.fromArray(grad).normalize();
      } else m.at.lerp(q3, 0.5); }
      m.knob.geometry = t.mine ? head : stud; m.knob.material = t.mine ? red : brass; m.knob.position.copy(m.at).addScaledVector(n, t.mine ? 0.004 : 0.0015); m.knob.quaternion.setFromUnitVectors(up, n); m.knob.scale.setScalar(m.tie === hover ? 1.35 : 1);
      m.ring.position.copy(m.at).add(q3.copy(camera.position).sub(m.at).setLength(0.06)); m.ring.scale.setScalar(px * (m.tie === hover ? 34 : 24));
    }
  }

  // --- what is under the pointer -------------------------------------------------------------
  const spot = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }, aim = ([x, y]) => { at.set(x / canvas.clientWidth * 2 - 1, 1 - y / canvas.clientHeight * 2); ray.setFromCamera(at, camera); };
  const project = (x, y, z) => { p3.set(x, y, z).applyMatrix4(camera.matrixWorldInverse); const w = -p3.z; p3.applyMatrix4(camera.projectionMatrix); return [(p3.x + 1) / 2 * canvas.clientWidth, (1 - p3.y) / 2 * canvas.clientHeight, w]; };
  const surface = () => ray.intersectObject(mesh())[0], bare = far => field.march(ray.ray.origin, ray.ray.direction, far) >= far;
  const touch = s => { aim(s); const h = surface(); return h && bare(h.distance - 0.03) ? h : null; };
  // Generous target: a finger covers much more than a button.
  function fastener(s, wide) {
    let best = null, near = wide; for (const m of marks) { if (!m.tie || !(m.tie.on)) continue; const [x, y, w] = project(m.at.x, m.at.y, m.at.z), d = Math.hypot(x - s[0], y - s[1]); if (w <= 0 || d >= near) continue; aim([x, y]); const far = m.at.distanceTo(camera.position), h = surface(); if (!bare(far - 0.03) || (h && h.distance < far - 0.04)) continue; best = m.tie; near = d; } return best;
  }
  const beside = s => { const x = cloth().x; for (let i = 0; i < x.length; i += 3) { const [a, b] = project(x[i], x[i + 1], x[i + 2]); if (Math.hypot(a - s[0], b - s[1]) < 56) return true; } return false; };
  const closest = h => [h.face.a, h.face.b, h.face.c].sort((a, b) => vertex(p3, a).distanceToSquared(h.point) - vertex(q3, b).distanceToSquared(h.point))[0];

  // --- actions ---------------------------------------------------------------------------------
  const keep = () => { past.push({ cloth: cloth().save(), body: body.state() }); if (past.length > DEEP) past.shift(); };
  function undone(tie) { keep(); cloth().untie(tie); say(tie.mine ? 'Alfinete tirado.' : `${tie.name} ${/^(Broche|Botão|Cordão|Fecho|Atilho)/.test(tie.name) ? 'aberto' : 'aberta'}.`); hover = null; changed(); }
  function snip(path) {
    const k = cloth(); if (k.n > ROOM) return say('Esta peça já tem cortes a mais. Repõe-a para continuares a cortar.');
    const o = camera.position, before = { cloth: k.save(), body: body.state() }, reach = (x, y, z) => { const far = p3.set(x, y, z).distanceTo(o); ray.set(o, q3.copy(p3).sub(o).normalize()); if (!bare(far - 0.012)) return false; const h = surface(); return !h || h.distance > far - 0.12; };
    if (!cutCloth(k, path, project, reach)) return say('A linha não chegou para cortar. Traça-a por cima do tecido, de uma orla à outra.');
    past.push(before); if (past.length > DEEP) past.shift(); say('Tecido cortado.'); changed();
  }
  const draw = () => line.setAttribute('points', act?.path ? act.path.map(p => p.join()).join(' ') : '');

  canvas.addEventListener('pointerdown', e => {
    if (e.button || act || off() || !cloth()) return; const s = spot(e), finger = e.pointerType !== 'mouse';
    if (tool === 'cortar') { if (!beside(s)) return; act = { id: e.pointerId, path: [s] }; }
    else {
      const tie = fastener(s, finger ? 30 : 20), h = touch(s); if (!tie && !h) return; const v = h ? closest(h) : tie.at;
      act = { id: e.pointerId, from: s, tie, v, clean: false }; plane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(p3), h ? h.point : vertex(q3, v));
    }
    controls.enabled = false; canvas.setPointerCapture(e.pointerId); wake();
  }, { capture: true });
  canvas.addEventListener('pointermove', e => {
    const s = spot(e);
    if (!act) { if (e.pointerType !== 'mouse' || e.buttons || off() || !cloth()) return; const t = tool === 'cortar' ? null : fastener(s, 20); if (t !== hover) { hover = t; wake(); } tip.hidden = !t; if (t) { tip.textContent = t.mine ? 'Tirar alfinete' : `Abrir: ${t.name}`; tip.style.translate = `${s[0] + 16}px ${s[1] + 14}px`; } canvas.style.cursor = t ? 'pointer' : tool === 'cortar' ? (beside(s) ? 'crosshair' : '') : touch(s) ? 'grab' : ''; return; }
    if (e.pointerId !== act.id) return; tip.hidden = true;
    if (act.path) { const l = act.path.at(-1); if (Math.hypot(s[0] - l[0], s[1] - l[1]) >= 7) { act.path.push(s); draw(); } return; }
    if (!act.pull && Math.hypot(s[0] - act.from[0], s[1] - act.from[1]) > (e.pointerType === 'mouse' ? 5 : 9)) { act.pull = true; if (tool === 'prender') keep(); if (act.tie?.mine) cloth().untie(act.tie); cloth().startGrab(act.v); canvas.style.cursor = 'grabbing'; }
    if (act.pull) { aim(s); if (ray.ray.intersectPlane(plane, hit)) cloth().moveGrab(hit.x, hit.y, hit.z); wake(); }
  });
  const end = (e, drop) => {
    if (!act || e.pointerId !== act.id) return; const a = act, k = cloth(); act = null; controls.enabled = !off(); canvas.style.cursor = ''; draw(); hover = null; tip.hidden = true;
    if (k) {
      if (a.path) { const s = spot(e), l = a.path.at(-1); if (!drop) { if (Math.hypot(s[0] - l[0], s[1] - l[1]) > 2) a.path.push(s); if (a.path.length > 1) snip(a.path); } }
      else if (a.pull) { k.endGrab(); if (tool === 'prender' && !drop) { k.pin(a.v); say('Preso com um alfinete.'); changed(); } }
      else if (!drop && a.tie && (tool === 'desapertar' || a.tie.mine)) undone(a.tie);
      else if (!drop && tool === 'prender') { keep(); k.pin(a.v); say('Preso com um alfinete.'); changed(); }
    }
    wake();
  };
  canvas.addEventListener('pointerup', e => end(e)); canvas.addEventListener('pointercancel', e => end(e, true));

  return {
    place, get tool() { return tool; }, get frozen() { return !!act?.path; }, get canUndo() { return past.length > 0; },
    use(id) { tool = id; hover = null; tip.hidden = true; canvas.style.cursor = ''; say(TOOLS[id][3]); wake(); },
    undo() { const s = past.pop(), id = body.id; if (s) { cloth().load(s.cloth); if (!body.same(s.body)) { body.restore(s.body); if (body.id !== id) body.go(id); } say('Último passo desfeito.'); changed(); } },
    reset() { const k = cloth(); if (!k) return; keep(); k.reset(); if (body.id !== 'pe' || body.moving) { const { id } = body; body.snap('pe'); if (id !== 'pe') body.go(id); } say(TOOLS[tool][3]); changed(); },
    release() { const k = cloth(); if (!k?.fastened) return; keep(); k.release(); say('Está tudo desapertado.'); changed(); },
    forget() { past = []; act = null; hover = null; tip.hidden = true; draw(); say(TOOLS[tool][3]); },
    hide(on) { group.visible = !on || !!cloth(); for (const m of marks) if (on) m.ring.visible = false; },
  };
}
