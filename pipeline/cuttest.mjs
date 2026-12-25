// node cuttest.mjs <peça>: do the cuts open the cloth, keep it sound, and can they be undone?
import fs from 'fs'; import { Cloth, DistanceField } from '../src/cloth.js'; import { cutCloth } from '../src/cut.js'; import { PIECES } from '../src/pieces.js'; import { FABRICS } from '../src/fabrics.js';
const b = fs.readFileSync('../public/models/collider.bin'), f = new DistanceField(JSON.parse(fs.readFileSync('../public/models/collider.json')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), id = process.argv[2], F = 1000, C = [0, 0.9, 5];
const project = (x, y, z) => [x / (C[2] - z) * F, -(y - C[1]) / (C[2] - z) * F, C[2] - z], px = (x, y) => [x / 4.8 * F, -(y - C[1]) / 4.8 * F];
const reach = (x, y, z) => { const d = [x - C[0], y - C[1], z - C[2]], l = Math.hypot(...d); return f.march({ x: C[0], y: C[1], z: C[2] }, { x: d[0] / l, y: d[1] / l, z: d[2] / l }, l) >= l - 0.012; };
const parts = c => { const up = Int32Array.from({ length: c.n }, (_, i) => i), top = i => { while (up[i] !== i) i = up[i] = up[up[i]]; return i; }; for (let t = 0; t < c.indices.length; t += 3) { up[top(c.indices[t])] = top(c.indices[t + 1]); up[top(c.indices[t])] = top(c.indices[t + 2]); } return new Set([...c.indices].map(top)).size; };
const area = c => { let s = 0; const p = c.pattern, t = c.indices; for (let i = 0; i < t.length; i += 3) { const [a, b, d] = [t[i] * 3, t[i + 1] * 3, t[i + 2] * 3], u = [0, 1, 2].map(k => p[b + k] - p[a + k]), v = [0, 1, 2].map(k => p[d + k] - p[a + k]); s += Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]) / 2; } return s; };
const edges = c => { const m = new Map(); for (let t = 0; t < c.indices.length; t += 3) for (let e = 0; e < 3; e++) { const a = c.indices[t + e], b = c.indices[t + (e + 1) % 3], k = Math.min(a, b) + '_' + Math.max(a, b); m.set(k, (m.get(k) ?? 0) + 1); } let edge = 0, bad = 0; for (const n of m.values()) { if (n === 1) edge++; if (n > 2) bad++; } return { edge, bad }; };
const run = (c, s) => { for (let i = 0; i < s * 60; i++) c.step(1 / 60); }, lines = {
  'a direito': [px(-0.8, 0.98), px(0.8, 0.98)], 'na vertical, pela gola': [px(0.06, 1.6), px(0.09, 0.2)], 'em curva': Array.from({ length: 14 }, (_, i) => px(-0.3 + i * 0.045, 1.02 + 0.09 * Math.sin(i * 0.6))),
  'parcial': [px(-0.2, 1.1), px(-0.17, 0.95)], 'círculo': Array.from({ length: 21 }, (_, i) => px(-0.2 + 0.05 * Math.cos(i / 20 * 6.3), 1.1 + 0.05 * Math.sin(i / 20 * 6.3))), 'fora': [px(-1.5, 1.9), px(1.5, 1.9)] };
let fail = 0; const say = [];
for (const [name, line] of Object.entries(lines)) {
  const c = new Cloth(PIECES[id].build(), f), fab = FABRICS.la; Object.assign(c, { bend: fab.bend, weight: fab.weight, damping: fab.damping, friction: fab.friction }); run(c, 1.5);
  const old = c.save(), n = c.n, a0 = area(c), e0 = edges(c), p0 = parts(c), t = performance.now(), did = cutCloth(c, line, project, reach), ms = performance.now() - t, e1 = edges(c), a1 = area(c), p1 = parts(c); run(c, 1.5);
  const h = c.health(), n1 = c.n; c.load(old); const back = c.n === n && c.x.every((q, i) => q === old.x[i]);
  const ok = h.bad === 0 && h.penetration < 0.004 && e1.bad === 0 && Math.abs(a1 / a0 - 1) < 0.02 && back && (did ? e1.edge > e0.edge : name === 'fora' || (id === 'capa' && name.startsWith('na vertical')) || name === 'parcial' || name === 'círculo'); if (!ok) fail++;
  say.push(`${ok ? 'ok   ' : 'FALHA'} ${id} ${name}: ${did ? 'cortou' : 'sem corte'} partes ${p0}→${p1} vértices ${n}→${n1} orla +${e1.edge - e0.edge} área ${(a1 / a0 * 100).toFixed(1)}% estica ${(h.stretch * 100).toFixed(1)}% fura ${(h.penetration * 1000).toFixed(1)}mm inv ${h.bad} ${ms.toFixed(0)}ms desfaz ${back}`);
}
console.log(say.join('\n')); process.exitCode = fail ? 1 : 0;
