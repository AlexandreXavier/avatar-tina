// The avatar's skeleton and what the cloth feels of it: holds a pose, or moves smoothly from one to another.
import { Quaternion, Vector3 } from 'three';
import { DistanceField } from './cloth.js';

const V = new Vector3(), Q = new Quaternion(), ease = k => k * k * k * (k * (k * 6 - 15) + 10), smooth = t => (t = Math.min(1, Math.max(0, t)), t * t * (3 - 2 * t));

const TRIM = 0.033;  // the outer rim of each bone's grid is too far from the skin to matter
const PAD = 0.005;   // on the move the joints are only approximate: keep the cloth a little further out

// The surface under the cloth. Standing still it is one exact grid of the whole body in that pose; on the move, one small grid per bone.
export class Surface extends DistanceField {
  constructor(rest, { cell, step, parts }, buffer) {
    super({ origin: [0, 0, 0], cell: 1, size: [2, 2, 2], step: 1 }, new ArrayBuffer(8)); this.still = rest; this.moving = false; this.pace = 0; this.mix = 1; this.drift = [0, 0, 0]; this.stool = null; this.only = -1;
    this.parts = parts.map(p => ({ bone: p.bone, grid: new DistanceField({ origin: p.origin, cell, size: p.size, step }, buffer.slice(p.at, p.at + p.size[0] * p.size[1] * p.size[2])), c: p.size.map((n, i) => p.origin[i] + (n - 1) * cell / 2), h: p.size.map(n => (n - 1) * cell / 2 - TRIM), r: Math.hypot(...p.size.map(n => (n - 1) * cell / 2 - TRIM)), m: new Float64Array(12), a: new Float64Array(12), d: new Float64Array(12), w: [0, 0, 0] }));
  }
  static async load(base, name) { const [rest, meta, buffer] = await Promise.all([DistanceField.load(`${base}/${name}`), fetch(`${base}/parts.json`).then(r => r.json()), fetch(`${base}/parts.bin`).then(r => r.arrayBuffer())]); return new Surface(rest, meta, buffer); }
  // One frame of movement: from these bone matrices to those, in `steps` equal parts.
  frame(from, to, steps) { let pace = 0; for (const p of this.parts) { const a = from[p.bone], b = to[p.bone]; for (let i = 0; i < 12; i++) { p.a[i] = a[i]; p.d[i] = (b[i] - a[i]) / steps; } const g = p.grid, o = g.origin; for (const x of [o[0], o[0] + g.nx * g.cell]) for (const y of [o[1], o[1] + g.ny * g.cell]) pace = Math.max(pace, Math.hypot(...[0, 4, 8].map(r => p.d[r] * x + p.d[r + 1] * y + p.d[r + 2] * o[2] + p.d[r + 3]))); } this.pace = pace; }
  at(step) { for (const p of this.parts) { const { m, a, d, c } = p; for (let i = 0; i < 12; i++) m[i] = a[i] + d[i] * step; for (let r = 0; r < 3; r++) p.w[r] = m[r * 4] * c[0] + m[r * 4 + 1] * c[1] + m[r * 4 + 2] * c[2] + m[r * 4 + 3]; } }
  // Which bones are close to a point, as bits: found once per frame, so that each substep only asks those (`only`).
  around(x, y, z) { let bits = 0; const l = this.parts; for (let i = 0; i < l.length; i++) { const { w, r } = l[i], a = x - w[0], b = y - w[1], c = z - w[2], R = r + 0.04; if (a * a + b * b + c * c < R * R) bits |= 1 << i; } return bits; }
  sample(x, y, z, g) {
    if (!this.moving) return this.still.sample(x, y, z, g);
    let best = 1, bx = 0, by = 0, bz = 0; const t = this.drift; t[0] = t[1] = t[2] = 0;
    for (let i = 0, bits = this.only; bits !== 0; i++, bits >>>= 1) {
      if ((bits & 1) === 0) continue; const p = this.parts[i]; if (p === undefined) break;
      const ux = x - p.w[0], uy = y - p.w[1], uz = z - p.w[2]; if (ux * ux + uy * uy + uz * uz > p.r * p.r) continue; const m = p.m, h = p.h, c = p.c;
      const ox = m[0] * ux + m[4] * uy + m[8] * uz; if (ox > h[0] || ox < -h[0]) continue; const oz = m[2] * ux + m[6] * uy + m[10] * uz; if (oz > h[2] || oz < -h[2]) continue; const oy = m[1] * ux + m[5] * uy + m[9] * uz; if (oy > h[1] || oy < -h[1]) continue;
      const lx = ox + c[0], ly = oy + c[1], lz = oz + c[2], s = p.grid.sample(lx, ly, lz, g); if (s >= best) continue;
      best = s; bx = m[0] * g[0] + m[1] * g[1] + m[2] * g[2]; by = m[4] * g[0] + m[5] * g[1] + m[6] * g[2]; bz = m[8] * g[0] + m[9] * g[1] + m[10] * g[2];
      if (s < 0.02) { const d = p.d; t[0] = d[0] * lx + d[1] * ly + d[2] * lz + d[3]; t[1] = d[4] * lx + d[5] * ly + d[6] * lz + d[7]; t[2] = d[8] * lx + d[9] * ly + d[10] * lz + d[11]; }
    }
    if (this.stool && this.stool.up > 0) {
      const s = this.stool, ux = x - s.x, uz = z - s.z, q = Math.hypot(ux, uz) || 1e-6, a = q - s.r, b = y - s.h * s.up, d = Math.min(Math.max(a, b), 0) + Math.hypot(Math.max(a, 0), Math.max(b, 0));
      if (d < best) { best = d; const side = d < 0 ? a > b : a > 0; const w = side ? 0.011 : 0; bx = ux / q * w; bz = uz / q * w; by = d < 0 ? (a > b ? 0 : 0.011) : b > 0 ? 0.011 * (a > 0 ? b / d : 1) : 0; t[0] = t[1] = t[2] = 0; }
    }
    if (best < 1) best -= PAD;
    if (this.mix > 0) { const s = this.still.sample(x, y, z, g), k = this.mix; if (s < 1 || best < 1) { if (s === 1) g[0] = g[1] = g[2] = 0; best = Math.min(best, 0.07) * (1 - k) + Math.min(s, 0.07) * k; bx = bx * (1 - k) + g[0] * k; by = by * (1 - k) + g[1] * k; bz = bz * (1 - k) + g[2] * k; } }
    g[0] = bx; g[1] = by; g[2] = bz; return best;
  }
}

export class Body {
  // rig: { bones, poses }; root: the model whose bones follow (optional); skin: { position, joint, weight } of its surface.
  constructor({ bones, poses }, surface, skin, root) {
    this.defs = bones; this.poses = poses; this.surface = surface; this.skin = skin; this.grids = { pe: surface.still }; this.bones = [];
    root?.traverse(o => { if (o.isSkinnedMesh) { o.frustumCulled = false; this.bones = bones.map(b => o.skeleton.getBoneByName(b.name)); } });
    this.off = bones.map(b => new Vector3(...b.at).sub(b.parent < 0 ? V.set(0, 0, 0) : V.fromArray(bones[b.parent].at)));
    this.goal = Object.fromEntries(Object.entries(poses).map(([id, p]) => [id, { root: new Vector3(...p.root), q: bones.map(b => new Quaternion(...p.q[b.name])) }]));
    this.now = this.#copy(this.goal.pe); this.m = this.#matrices(this.now); this.id = 'pe'; this.k = 1; this.#show();
  }
  #copy(s) { return { root: s.root.clone(), q: s.q.map(q => q.clone()) }; }
  // For each bone, the 3x4 matrix that takes a point from the resting body to where it is now.
  #matrices({ root, q }) {
    const at = [], turn = []; return this.defs.map((b, i) => {
      const p = b.parent; turn[i] = p < 0 ? q[i].clone() : turn[p].clone().multiply(q[i]); at[i] = p < 0 ? this.off[i].clone().add(root) : this.off[i].clone().applyQuaternion(turn[p]).add(at[p]);
      const e = [new Vector3(1, 0, 0), new Vector3(0, 1, 0), new Vector3(0, 0, 1)].map(v => v.applyQuaternion(turn[i])), t = at[i].clone().sub(V.fromArray(b.at).applyQuaternion(turn[i])); return Float64Array.of(e[0].x, e[1].x, e[2].x, t.x, e[0].y, e[1].y, e[2].y, t.y, e[0].z, e[1].z, e[2].z, t.z);
    });
  }
  #show() { this.bones.forEach((o, i) => { o.quaternion.copy(this.now.q[i]); if (this.defs[i].parent < 0) o.position.copy(this.off[i]).add(this.now.root); }); this.bones[0]?.updateMatrixWorld(true); }
  get moving() { return this.k < 1; }
  // How far the head has moved from where it is when standing, in this pose.
  head(id = this.id) { const m = this.#matrices(this.goal[id])[this.defs.findIndex(b => b.name === 'head')], [x, y, z] = this.defs.find(b => b.name === 'head').at; return [0, 4, 8].map((r, i) => m[r] * x + m[r + 1] * y + m[r + 2] * z + m[r + 3] - [x, y, z][i]); }
  async ready(id) { this.grids[id] ??= await DistanceField.load(`${this.base ?? '/models'}/pose-${id}`); }
  // Its grid must be loaded first (see `ready`).
  go(id, seconds = 1.5) {
    const s = this.surface; this.from = this.#copy(this.now); this.was = this.moving ? null : s.still; this.id = id; this.k = 0; this.seconds = seconds; s.moving = true; s.frame(this.m, this.m, 1); s.at(0); this.#stool(); this.#mix();
  }
  snap(id) { this.id = id; this.k = 1; this.now = this.#copy(this.goal[id]); this.m = this.#matrices(this.now); this.#rest(); this.#show(); }
  #rest() { const s = this.surface; s.moving = false; s.pace = 0; s.still = this.grids[this.id]; this.up = this.poses[this.id].stool ? 1 : 0; }
  // The seat comes up once the legs are out of its way, and leaves before they come back.
  #stool() { const to = this.poses[this.id].stool; this.up0 = this.k === 0 ? this.up ?? 0 : this.up0; this.up = to ? Math.max(this.up0, smooth((this.k - 0.5) / 0.45)) : this.up0 * (1 - smooth(this.k / 0.35)); const any = Object.values(this.poses).find(p => p.stool)?.stool; this.surface.stool = any ? { ...any, up: this.up } : null; }
  // Blends from the exact grid of the old pose to the moving parts, and from those to the grid of the new pose.
  #mix() { const t = this.k * this.seconds, s = this.surface, out = this.was ? 1 - smooth(t / 0.3) : 0, into = smooth(1 - (this.seconds - t) / 0.35); if (into > 0) { s.still = this.grids[this.id]; s.mix = into; } else { if (this.was) s.still = this.was; s.mix = out; } }
  // Moves on by dt seconds; the cloth then follows in `steps` parts. False when there is nothing left to do.
  step(dt, steps = 1) {
    if (this.k >= 1) { if (this.surface.moving) this.#rest(); return false; } this.k = Math.min(1, this.k + dt / this.seconds); const b = this.goal[this.id], e = ease(this.k);
    this.now.q.forEach((q, i) => q.slerpQuaternions(this.from.q[i], b.q[i], e)); this.now.root.lerpVectors(this.from.root, b.root, e); const m = this.#matrices(this.now); this.surface.frame(this.m, m, steps); this.last = this.m; this.m = m; this.#stool(); this.#mix(); this.#show(); return true;
  }
  state() { return { id: this.id, now: this.#copy(this.now) }; }
  same(s) { return s.now.root.distanceTo(this.now.root) < 1e-4 && s.now.q.every((q, i) => Math.abs(q.dot(this.now.q[i])) > 0.999999); }
  // Back to a recorded position, still or halfway through a movement.
  restore(s) { this.k = 1; this.id = s.id; this.now = this.#copy(s.now); this.m = this.#matrices(this.now); this.#rest(); if (!this.same({ now: this.goal[s.id] })) { this.go(s.id, 0.6); } this.#show(); }

  // Ties points to the skin nearest to them (`arms`: may that be an arm? A garment's own fasteners belong to the torso). Returns, per point, its place on the resting body and the bones that carry it.
  bind(points, arms = points.map(() => true)) {
    const { position: P, joint: J, weight: W } = this.skin, m = this.last && this.moving ? this.last : this.m, n = P.length / 3, best = points.map(() => [Infinity, 0]); this.limb ??= this.#limbs();
    for (let v = 0; v < n; v++) { let x = 0, y = 0, z = 0; const a = P[v * 3], b = P[v * 3 + 1], c = P[v * 3 + 2]; for (let k = 0; k < 4; k++) { const w = W[v * 4 + k]; if (w === 0) continue; const q = m[J[v * 4 + k]]; x += w * (q[0] * a + q[1] * b + q[2] * c + q[3]); y += w * (q[4] * a + q[5] * b + q[6] * c + q[7]); z += w * (q[8] * a + q[9] * b + q[10] * c + q[11]); } points.forEach((p, i) => { if (this.limb[v] && !arms[i]) return; const d = (p[0] - x) ** 2 + (p[1] - y) ** 2 + (p[2] - z) ** 2; if (d < best[i][0]) { best[i][0] = d; best[i][1] = v; } }); }
    return points.map((p, i) => { const v = best[i][1], on = [0, 1, 2, 3].map(k => [J[v * 4 + k], W[v * 4 + k]]).filter(([, w]) => w > 0), A = this.#blend(on, m), [a, b, c, d, e, f, g, h, q] = [A[0], A[1], A[2], A[4], A[5], A[6], A[8], A[9], A[10]], D = a * (e * q - f * h) - b * (d * q - f * g) + c * (d * h - e * g), x = p[0] - A[3], y = p[1] - A[7], z = p[2] - A[11];
      return { on, at: [((e * q - f * h) * x + (c * h - b * q) * y + (b * f - c * e) * z) / D, ((f * g - d * q) * x + (a * q - c * g) * y + (c * d - a * f) * z) / D, ((d * h - e * g) * x + (b * g - a * h) * y + (a * e - b * d) * z) / D] }; });
  }
  #limbs() { const own = this.defs.map(b => /^(arm|fore|hand)/.test(b.name)), { joint: J, weight: W } = this.skin; return Uint8Array.from({ length: W.length / 4 }, (_, v) => +([0, 1, 2, 3].reduce((s, k) => s + (own[J[v * 4 + k]] ? W[v * 4 + k] : 0), 0) > 0.05)); }
  #blend(on, m) { const A = new Float64Array(12); for (const [b, w] of on) for (let i = 0; i < 12; i++) A[i] += w * m[b][i]; return A; }
  // Where a tied point is, a share of the way through this frame.
  carry({ on, at: [x, y, z] }, share) { const f = m => { const A = this.#blend(on, m); return [0, 4, 8].map(r => A[r] * x + A[r + 1] * y + A[r + 2] * z + A[r + 3]); }, b = f(this.m); if (share === 1 || !this.last) return b; const a = f(this.last); return b.map((v, i) => a[i] + (v - a[i]) * share); }
}
