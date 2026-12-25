// node fabrictest.mjs <peça>: does the garment stay on the body in every fabric?
import fs from 'fs'; import { Cloth, DistanceField } from '../src/cloth.js'; import { PIECES } from '../src/pieces.js'; import { FABRICS } from '../src/fabrics.js';
const b = fs.readFileSync('../public/models/collider.bin'), f = new DistanceField(JSON.parse(fs.readFileSync('../public/models/collider.json')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
const id = process.argv[2], secs = Number(process.argv[3] ?? 8);
for (const [k, fab] of Object.entries(FABRICS)) {
  const c = new Cloth(PIECES[id].build(), f); Object.assign(c, { bend: fab.bend, weight: fab.weight, damping: fab.damping, friction: fab.friction });
  const mid = () => { let s = 0, lo = 9, hi = -9; for (let i = 1; i < c.x.length; i += 3) { s += c.x[i]; lo = Math.min(lo, c.x[i]); hi = Math.max(hi, c.x[i]); } return [s / (c.x.length / 3), lo, hi].map(v => v.toFixed(2)).join('/'); };
  const out = [mid()]; for (let s = 1; s <= secs; s++) { for (let i = 0; i < 60; i++) c.step(1 / 60); if (s === 2 || s === 4 || s === secs) out.push(mid()); }
  const h = c.health(); console.log(`${id} ${k}: média/baixo/alto ${out.join(' → ')} veloc ${h.speed.toFixed(2)} penetr ${(h.penetration * 1000).toFixed(1)}mm inválidos ${h.bad}`);
}
