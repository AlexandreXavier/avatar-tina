// Cloth simulation on an arbitrary triangle mesh.
// Position-based dynamics with compliance (XPBD), small substeps, one constraint pass each.
// The body is a signed distance grid baked from the avatar mesh, so cloth rests on the real shape.

export class DistanceField {
  constructor(meta, buffer) {
    this.moving = false; this.pace = 0; this.drift = [0, 0, 0];                                      // see Surface in body.js
    this.origin = meta.origin; this.cell = meta.cell; [this.nx, this.ny, this.nz] = meta.size;
    const q = new Int8Array(buffer); this.d = new Float32Array(q.length);
    for (let i = 0; i < q.length; i++) this.d[i] = q[i] * meta.step;
  }
  static async load(base) {
    const [meta, buffer] = await Promise.all([fetch(base + '.json').then(r => r.json()), fetch(base + '.bin').then(r => r.arrayBuffer())]);
    return new DistanceField(meta, buffer);
  }
  // Trilinear distance; writes the gradient into g. Returns a large value outside the grid.
  sample(x, y, z, g) {
    const { nx, ny, nz, d, cell } = this, inv = 1 / cell;
    const fx = (x - this.origin[0]) * inv, fy = (y - this.origin[1]) * inv, fz = (z - this.origin[2]) * inv;
    const i = Math.floor(fx), j = Math.floor(fy), k = Math.floor(fz);
    if (i < 0 || j < 0 || k < 0 || i >= nx - 1 || j >= ny - 1 || k >= nz - 1) return 1;
    const a = fx - i, b = fy - j, c = fz - k, s = nx * ny, o = k * s + j * nx + i;
    const d000 = d[o], d100 = d[o + 1], d010 = d[o + nx], d110 = d[o + nx + 1], d001 = d[o + s], d101 = d[o + s + 1], d011 = d[o + s + nx], d111 = d[o + s + nx + 1];
    const x00 = d000 + (d100 - d000) * a, x10 = d010 + (d110 - d010) * a, x01 = d001 + (d101 - d001) * a, x11 = d011 + (d111 - d011) * a;
    const y0 = x00 + (x10 - x00) * b, y1 = x01 + (x11 - x01) * b;
    g[0] = ((d100 - d000) * (1 - b) + (d110 - d010) * b) * (1 - c) + ((d101 - d001) * (1 - b) + (d111 - d011) * b) * c;
    g[1] = (x10 - x00) * (1 - c) + (x11 - x01) * c; g[2] = y1 - y0;
    return y0 + (y1 - y0) * c;
  }
  // Distance along a ray to the body surface, or Infinity. Much cheaper than testing every triangle.
  march(o, d, far) {
    const g = [0, 0, 0]; let t = 0;
    for (let i = 0; i < 400 && t < far; i++) { const s = this.sample(o.x + d.x * t, o.y + d.y * t, o.z + d.z * t, g); if (s < 0.002) return t; t += s === 1 ? 0.03 : Math.max(s * 0.8, 0.003); }
    return Infinity;
  }
}

const GRAVITY = -9.81, THICKNESS = 0.007, BETWEEN = 0.005; export const SUBSTEPS = 7;

export class Cloth {
  // piece: { positions, pattern?, uvs, indices, ties:[{ name, at, pins?:[vertex], links?:[[a,b,length]] }], bands:[{ ring:[vertex], closed }] }
  // A tie is one fastener (button, brooch, strap): it holds vertices still, or two vertices together, until it is undone.
  // body: the figure that moves under the cloth (optional). It carries whatever is pinned to it.
  constructor(piece, field, body) {
    this.field = field; this.body = body; this.held = null; this.start = Float32Array.from(piece.positions); this.pattern = Float32Array.from(piece.pattern ?? piece.positions); this.x = Float32Array.from(this.start); this.v = new Float32Array(this.x.length);
    this.indices = piece.indices; this.uvs = piece.uvs; this.bands = piece.bands ?? []; this.ties = (piece.ties ?? []).map(t => ({ pins: [], links: [], on: true, ...t }));
    this.wind = [0, 0, 0]; this.stretch = 2e-6; this.bend = 3e-3; this.damping = 1.2; this.friction = 0.5; this.weight = 0.2; this.time = 0; this.age = 0; this.grab = null; this.version = 0;
    this.#clearPins(); this.x.set(this.start); this.#build(); this.origin = this.save();
  }
  // Everything that depends on the shape of the mesh. Runs again after each cut.
  #build() {
    this.n = this.x.length / 3; this.prev = Float32Array.from(this.x); this.w = new Float32Array(this.n); this.near = new Float32Array(this.n); this.bits = new Int32Array(this.n);
    this.#samples(); this.#constraints(this.pattern); this.#seams(this.pattern, this.bands); this.#fasten(); this.version++;
  }
  #fasten() {
    this.held = null; this.w.fill(1); const pair = [], most = [], from = [], x = this.x;
    for (const t of this.ties) if (t.on) { for (const p of t.pins) this.w[p] = 0; for (const [a, b, l] of t.links) { pair.push(a, b); most.push(l); from.push(this.age + Math.hypot(x[a * 3] - x[b * 3], x[a * 3 + 1] - x[b * 3 + 1], x[a * 3 + 2] - x[b * 3 + 2]) / 0.3); } }
    this.lPair = Uint32Array.from(pair); this.lMost = Float32Array.from(most); this.lFrom = Float32Array.from(from); this.lRest = new Float32Array(most.length);
  }

  // A full copy of the garment as it is now, for "undo".
  save() { return { x: this.x.slice(), v: this.v.slice(), start: this.start, pattern: this.pattern, uvs: this.uvs, indices: this.indices, bands: this.bands, ties: this.ties.map(t => ({ ...t, pins: [...t.pins] })), age: this.age }; }
  load(s) { this.endGrab(); Object.assign(this, s, { x: s.x.slice(), v: s.v.slice(), ties: s.ties.map(t => ({ ...t, pins: [...t.pins] })) }); this.#build(); }

  // Fastening points must sit on the surface, never inside it.
  #clearPins() {
    const g = [0, 0, 0], s = this.start;
    for (const p of this.ties.flatMap(t => t.pins)) for (let k = 0; k < 12; k++) {
      const i = p * 3, d = this.field.sample(s[i], s[i + 1], s[i + 2], g) - THICKNESS, l = Math.hypot(...g); if (d >= 0 || l < 1e-6) break;
      for (let a = 0; a < 3; a++) s[i + a] -= g[a] / l * d;
    }
  }

  #constraints(rest) {
    const dist = (a, b) => Math.hypot(rest[a * 3] - rest[b * 3], rest[a * 3 + 1] - rest[b * 3 + 1], rest[a * 3 + 2] - rest[b * 3 + 2]);
    const edges = new Map(), t = this.indices, stretch = [], bend = [];
    for (let i = 0; i < t.length; i += 3) for (let e = 0; e < 3; e++) {
      const a = t[i + e], b = t[i + (e + 1) % 3], c = t[i + (e + 2) % 3], key = a < b ? a * this.n + b : b * this.n + a, seen = edges.get(key);
      if (seen === undefined) { edges.set(key, c); stretch.push(a, b); } else bend.push(seen, c);
    }
    this.sPair = Uint32Array.from(stretch); this.bPair = Uint32Array.from(bend);
    const lengths = p => { const r = new Float32Array(p.length / 2); for (let i = 0; i < r.length; i++) r[i] = dist(p[i * 2], p[i * 2 + 1]); return r; };
    this.sRest = lengths(this.sPair); this.bRest = lengths(this.bPair);
  }

  // A sewn neckline: two points on it can never be further apart than the seam between them.
  // Spans of 1, 2, 4… stitches carry the load around the whole ring in a single pass.
  #seams(rest, bands) {
    const pair = [], most = [];
    for (const { ring, closed } of bands) {
      const n = ring.length, at = [0]; for (let i = 0; i < n; i++) { const a = ring[i] * 3, b = ring[(i + 1) % n] * 3; at.push(at[i] + Math.hypot(rest[a] - rest[b], rest[a + 1] - rest[b + 1], rest[a + 2] - rest[b + 2])); }
      for (let k = n >> 1; k >= 1; k >>= 1) for (let i = 0; i < (closed ? n : n - k); i++) { const j = i + k, l = j <= n ? at[j] - at[i] : at[n] - at[i] + at[j - n]; pair.push(ring[i], ring[j % n]); most.push(closed ? Math.min(l, at[n] - l) : l); }
    }
    this.tPair = Uint32Array.from(pair); this.tMost = Float32Array.from(most);
  }
  #hold() {
    const { x, w, tPair: t, tMost: m } = this;
    for (let c = 0; c < m.length; c++) {
      const a = t[c * 2], b = t[c * 2 + 1], sum = w[a] + w[b], i = a * 3, j = b * 3, dx = x[i] - x[j], dy = x[i + 1] - x[j + 1], dz = x[i + 2] - x[j + 2], l2 = dx * dx + dy * dy + dz * dz; if (sum === 0 || l2 <= m[c] * m[c]) continue;
      const l = Math.sqrt(l2), s = (m[c] - l) / (l * sum), p = s * w[a], q = s * w[b];
      x[i] += dx * p; x[i + 1] += dy * p; x[i + 2] += dz * p; x[j] -= dx * q; x[j + 1] -= dy * q; x[j + 2] -= dz * q;
    }
  }

  reset() { this.load(this.origin); }
  get fastened() { return this.ties.some(t => t.on); }
  untie(tie) { if (tie.mine) this.ties.splice(this.ties.indexOf(tie), 1); else { tie.on = false; this.#spring(tie); } this.#fasten(); }
  release() { this.ties = this.ties.filter(t => !t.mine); for (const t of this.ties) if (t.on) { t.on = false; this.#spring(t); } this.#fasten(); }
  // An opened button lets both edges jump apart a little.
  #spring({ links }) {
    const { x, v, indices: t } = this, R = 0.09; for (const [a, b] of links) for (const p of [a, b]) {
      const o = [x[p * 3], x[p * 3 + 1], x[p * 3 + 2]], d = [0, 0, 0], side = new Set([p]);
      for (let ring = 0; ring < 4; ring++) { const more = []; for (let i = 0; i < t.length; i += 3) if (side.has(t[i]) || side.has(t[i + 1]) || side.has(t[i + 2])) more.push(t[i], t[i + 1], t[i + 2]); for (const q of more) side.add(q); }
      for (const q of side) for (let k = 0; k < 3; k += 2) d[k] += x[q * 3 + k] - o[k]; const l = Math.hypot(d[0], d[2]) || 1;
      for (const q of side) { const f = 1 - Math.hypot(x[q * 3] - o[0], x[q * 3 + 1] - o[1], x[q * 3 + 2] - o[2]) / R; if (f > 0) { v[q * 3] += d[0] / l * f * 1.3; v[q * 3 + 2] += d[2] / l * f * 1.3 + f * 0.5; } }
    }
  }
  // A loose pin put in by hand: holds the cloth where it is now.
  pin(vertex) { this.endGrab(); this.ties.push({ name: 'Alfinete', at: vertex, pins: [vertex], links: [], on: true, mine: true }); this.v.fill(0, vertex * 3, vertex * 3 + 3); this.#fasten(); }

  startGrab(vertex) { this.grab = { vertex, w: this.w[vertex], target: [this.x[vertex * 3], this.x[vertex * 3 + 1], this.x[vertex * 3 + 2]] }; this.w[vertex] = 0; }
  moveGrab(x, y, z) { if (this.grab) this.grab.target = [x, Math.max(y, 0.01), z]; }
  endGrab() { if (this.grab) { this.w[this.grab.vertex] = this.grab.w; if (this.grab.w === 0) this.held = null; this.grab = null; } }

  #solve(pair, rest, compliance, dt) {
    const x = this.x, w = this.w, alpha = compliance / (dt * dt);
    for (let c = 0, m = rest.length; c < m; c++) {
      const a = pair[c * 2], b = pair[c * 2 + 1], wa = w[a], wb = w[b], sum = wa + wb; if (sum === 0) continue;
      const i = a * 3, j = b * 3, dx = x[i] - x[j], dy = x[i + 1] - x[j + 1], dz = x[i + 2] - x[j + 2], l = Math.sqrt(dx * dx + dy * dy + dz * dz); if (l < 1e-9) continue;
      const s = -(l - rest[c]) / (l * (sum + alpha));
      x[i] += dx * s * wa; x[i + 1] += dy * s * wa; x[i + 2] += dz * s * wa; x[j] -= dx * s * wb; x[j + 1] -= dy * s * wb; x[j + 2] -= dz * s * wb;
    }
  }

  // Air drag and wind act along each triangle normal, so folds billow instead of sliding.
  #air(dt) {
    const { x, v, w, indices: t } = this, [wx, wy, wz] = this.wind, T = this.time, k = 0.9 * dt / this.weight;
    const gust = 0.65 + 0.35 * Math.sin(T * 1.7) * Math.sin(T * 0.63 + 1);
    for (let i = 0; i < t.length; i += 3) {
      const a = t[i] * 3, b = t[i + 1] * 3, c = t[i + 2] * 3, ux = x[b] - x[a], uy = x[b + 1] - x[a + 1], uz = x[b + 2] - x[a + 2], sx = x[c] - x[a], sy = x[c + 1] - x[a + 1], sz = x[c + 2] - x[a + 2];
      let nx = uy * sz - uz * sy, ny = uz * sx - ux * sz, nz = ux * sy - uy * sx; const l = Math.sqrt(nx * nx + ny * ny + nz * nz); if (l < 1e-12) continue; nx /= l; ny /= l; nz /= l;
      const swirl = 0.35 * Math.sin(x[a] * 5 + x[a + 1] * 4 + T * 3.1), rx = (wx + wz * swirl) * gust - (v[a] + v[b] + v[c]) / 3, ry = wy * gust - (v[a + 1] + v[b + 1] + v[c + 1]) / 3, rz = (wz - wx * swirl) * gust - (v[a + 2] + v[b + 2] + v[c + 2]) / 3;
      const f = Math.max(-0.5, Math.min(0.5, (nx * rx + ny * ry + nz * rz) * k));
      for (let q = 0, p = a; q < 3; p = ++q === 1 ? b : c) if (w[p / 3] > 0) { v[p] += nx * f; v[p + 1] += ny * f; v[p + 2] += nz * f; }
    }
  }

  // Points between the vertices (middle of each edge and of each face), so that fingers cannot poke through.
  #samples() {
    const seen = new Set(), t = this.indices, list = [], reach = [], P = this.start, gap = (a, b) => Math.hypot(P[a * 3] - P[b * 3], P[a * 3 + 1] - P[b * 3 + 1], P[a * 3 + 2] - P[b * 3 + 2]);
    for (let f = 0; f < t.length; f += 3) {
      const e = [t[f], t[f + 1], t[f + 2]], long = Math.max(gap(e[0], e[1]), gap(e[1], e[2]), gap(e[2], e[0])); list.push(...e); reach.push(long);
      for (let k = 0; k < 3; k++) { const a = Math.min(e[k], e[(k + 1) % 3]), b = Math.max(e[k], e[(k + 1) % 3]), key = a * this.n + b; if (!seen.has(key)) { seen.add(key); list.push(a, b, b); reach.push(gap(a, b)); } }
    }
    this.mid = Uint32Array.from(list); this.reach = Float32Array.from(reach);
  }
  #collideBetween() {
    const { x, w, field, near, mid, reach } = this, g = [0, 0, 0];
    for (let s = 0, o = 0; s < reach.length; s++, o += 3) {
      const a = mid[o], b = mid[o + 1], c = mid[o + 2]; const edge = b === c, na = near[a], nb = near[b], nc = near[c]; if ((na > nb ? (na > nc ? na : nc) : nb > nc ? nb : nc) > reach[s] * (edge ? 0.5 : 0.6)) continue;      // cannot touch the body
      const wa = edge ? 0.5 : 1 / 3, wb = edge ? 0.5 : 1 / 3, wc = edge ? 0 : 1 / 3, i = a * 3, j = b * 3, k = c * 3;
      if (field.moving) field.only = this.bits[a] | this.bits[b] | this.bits[c]; const d = field.sample(x[i] * wa + x[j] * wb + x[k] * wc, x[i + 1] * wa + x[j + 1] * wb + x[k + 1] * wc, x[i + 2] * wa + x[j + 2] * wb + x[k + 2] * wc, g) - BETWEEN; if (d >= 0) continue;
      const l = Math.hypot(g[0], g[1], g[2]), m = w[a] * wa * wa + w[b] * wb * wb + w[c] * wc * wc; if (l < 1e-6 || m === 0) continue;
      const push = Math.min(-d, 0.004) / (l * m), pa = push * w[a] * wa, pb = push * w[b] * wb, pc = push * w[c] * wc;
      for (let q = 0; q < 3; q++) { x[i + q] += g[q] * pa; x[j + q] += g[q] * pb; if (!edge) x[k + q] += g[q] * pc; }
    }
  }

  #collide() {
    const { x, prev, w, field, n, near } = this, g = [0, 0, 0], mu = this.friction, { moving, pace, drift } = field, away = 0.03 + (moving ? pace * 2 : 0);
    for (let p = 0; p < n; p++) {
      if (w[p] === 0) { near[p] = 0; continue; } const i = p * 3;
      if (near[p] > away) near[p] -= 0.012 + pace;                                                      // far from the body: nothing to test yet (a vertex moves at most 12 mm)
      else {
      if (moving) field.only = this.bits[p]; const d = field.sample(x[i], x[i + 1], x[i + 2], g) - THICKNESS; near[p] = Math.min(d, 0.066);
      if (d < 0) {
        const l = Math.hypot(g[0], g[1], g[2]);
        if (l > 1e-6) {
          const nx = g[0] / l, ny = g[1] / l, nz = g[2] / l, push = Math.min(-d, 0.02); x[i] += nx * push; x[i + 1] += ny * push; x[i + 2] += nz * push;
          let mx = x[i] - prev[i], my = x[i + 1] - prev[i + 1], mz = x[i + 2] - prev[i + 2]; if (moving) { mx -= drift[0]; my -= drift[1]; mz -= drift[2]; } const along = mx * nx + my * ny + mz * nz, tx = mx - nx * along, ty = my - ny * along, tz = mz - nz * along, slide = Math.hypot(tx, ty, tz);
          const hold = slide < push * mu * 2 ? 1 : Math.min(1, mu * (push + 2e-4) / (slide + 1e-9)); x[i] -= tx * hold; x[i + 1] -= ty * hold; x[i + 2] -= tz * hold;
        }
      }
      }
      if (x[i + 1] < 0.004) { x[i + 1] = 0.004; x[i] += (prev[i] - x[i]) * 0.6; x[i + 2] += (prev[i + 2] - x[i + 2]) * 0.6; }
    }
  }

  // The body is moving: its surface goes one substep further and takes the pinned points along.
  #follow(s) {
    const { field, body, x, w } = this; field.at(s); if (s === 1) for (let p = 0; p < this.n; p++) this.bits[p] = field.around(x[p * 3], x[p * 3 + 1], x[p * 3 + 2]); if (!body) return;
    if (!this.held) { const mine = new Map(this.ties.filter(t => t.on).flatMap(t => t.pins.map(p => [p, !!t.mine]))), pins = [...mine.keys()]; this.held = body.bind(pins.map(p => [x[p * 3], x[p * 3 + 1], x[p * 3 + 2]]), [...mine.values()]).map((h, i) => ({ ...h, p: pins[i], aside: [0, 0, 0], pass: 0 })); }
    const g = [0, 0, 0]; for (const h of this.held) if (w[h.p] === 0 && this.grab?.vertex !== h.p) {
      const at = body.carry(h, s / SUBSTEPS), o = h.aside; for (let k = 0; k < 3; k++) { o[k] *= 0.997; at[k] += o[k]; }                 // an arm in the way pushes a pinned point aside; it comes back once there is room
      field.only = -1; const d = field.sample(at[0], at[1], at[2], g) - THICKNESS, l = Math.hypot(g[0], g[1], g[2]); if (h.pass > 0) h.pass--; else if (d < 0 && l > 1e-6) for (let k = 0; k < 3; k++) { const m = g[k] / l * Math.min(-d, 0.005); o[k] += m; at[k] += m; }
      if (Math.hypot(...o) > 0.07) { h.pass = 100; o.fill(0); }                                                               // carried too far: let the arm go by for a moment
      x.set(at, h.p * 3);
    }
  }

  step(frame) {
    const dt = frame / SUBSTEPS, { x, prev, v, w, n } = this; this.time += frame; this.age += frame;
    this.#air(frame); const settle = this.age < 0.8 ? 6 : 0, keep = Math.exp(-(this.damping + settle) * dt), vmax = 0.012 / dt;
    for (let c = 0; c < this.lRest.length; c++) this.lRest[c] = Math.max(this.lMost[c], (this.lFrom[c] - this.age) * 0.3);           // fasteners close gently
    for (let s = 0; s < SUBSTEPS; s++) {
      if (this.field.moving) this.#follow(s + 1);
      if (this.grab) { const i = this.grab.vertex * 3, t = this.grab.target; for (let a = 0; a < 3; a++) x[i + a] += Math.max(-0.01, Math.min(0.01, t[a] - x[i + a])); }
      for (let p = 0; p < n; p++) {
        const i = p * 3; if (w[p] === 0) { prev[i] = x[i]; prev[i + 1] = x[i + 1]; prev[i + 2] = x[i + 2]; continue; }
        v[i + 1] += GRAVITY * dt; const sp = Math.sqrt(v[i] * v[i] + v[i + 1] * v[i + 1] + v[i + 2] * v[i + 2]), lim = sp > vmax ? vmax / sp : 1;
        const go = lim * dt; prev[i] = x[i]; prev[i + 1] = x[i + 1]; prev[i + 2] = x[i + 2]; x[i] += v[i] * go; x[i + 1] += v[i + 1] * go; x[i + 2] += v[i + 2] * go;
      }
      this.#solve(this.sPair, this.sRest, this.stretch, dt); this.#solve(this.bPair, this.bRest, this.bend, dt);
      this.#solve(this.lPair, this.lRest, 0, dt);
      this.#hold();
      this.#collide(); if (s % 3 === 0) this.#collideBetween();
      const back = keep / dt; for (let i = 0, m = n * 3; i < m; i++) v[i] = (x[i] - prev[i]) * back;
    }
    if (this.field.moving) this.field.only = -1;
  }

  // Mean stretch and deepest penetration: used by the self-check.
  health() {
    let s = 0, deep = 0, bad = 0; const g = [0, 0, 0], x = this.x;
    for (let c = 0; c < this.sRest.length; c++) { const a = this.sPair[c * 2] * 3, b = this.sPair[c * 2 + 1] * 3; s += Math.abs(Math.hypot(x[a] - x[b], x[a + 1] - x[b + 1], x[a + 2] - x[b + 2]) / this.sRest[c] - 1); }
    for (let p = 0; p < this.n; p++) { if (!Number.isFinite(x[p * 3])) bad++; deep = Math.min(deep, this.field.sample(x[p * 3], x[p * 3 + 1], x[p * 3 + 2], g)); }
    let speed = 0; for (let i = 0; i < this.v.length; i++) speed = Math.max(speed, Math.abs(this.v[i]));
    return { stretch: s / this.sRest.length, penetration: -deep, bad, speed };
  }
}
