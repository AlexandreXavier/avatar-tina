// node poketest.mjs <peça> [cloth.js]: does the body poke through between the vertices of the cloth? (24 samples per face)
import fs from 'fs'; import { PIECES } from '../src/pieces.js'; import { FABRICS } from '../src/fabrics.js';
const { Cloth, DistanceField } = await import(process.argv[3] ?? '../src/cloth.js'), id = process.argv[2];
const b = fs.readFileSync('../public/models/collider.bin'), f = new DistanceField(JSON.parse(fs.readFileSync('../public/models/collider.json')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), g = [0, 0, 0];
const bary = []; for (let i = 0; i <= 6; i++) for (let j = 0; j <= 6 - i; j++) bary.push([i / 6, j / 6, 1 - (i + j) / 6]);
const poke = c => { let deep = 0, faces = 0; for (let t = 0; t < c.indices.length; t += 3) { const v = [0, 1, 2].map(k => c.indices[t + k] * 3); let m = 0; for (const w of bary) { const p = [0, 1, 2].map(a => c.x[v[0] + a] * w[0] + c.x[v[1] + a] * w[1] + c.x[v[2] + a] * w[2]); m = Math.max(m, -f.sample(...p, g)); } if (m > 0) faces++; deep = Math.max(deep, m); } return { deep, faces }; };
const out = [];
for (const [k, fab] of Object.entries(FABRICS).filter(([k]) => !process.argv[4] || process.argv[4].includes(k))) for (const wind of [0, 1]) {
  const c = new Cloth(PIECES[id].build(), f); Object.assign(c, { bend: fab.bend, weight: fab.weight, damping: fab.damping, friction: fab.friction }); let worst = 0, faces = 0, ms = 0;
  for (let i = 0; i < 240; i++) { c.wind = wind ? [0, 0, -5] : [0, 0, 0]; const t = performance.now(); c.step(1 / 60); ms += performance.now() - t; if (i > 90 && i % 15 === 0) { const r = poke(c); worst = Math.max(worst, r.deep); faces = Math.max(faces, r.faces); } }
  const h = c.health(); out.push(`${id} ${k}${wind ? ' vento' : ''}: fura ${(worst * 1000).toFixed(1)}mm em ${faces} faces; estica ${(h.stretch * 100).toFixed(1)}% inválidos ${h.bad} ${(ms / 240).toFixed(1)}ms/quadro`);
}
console.log(out.join('\n'));
