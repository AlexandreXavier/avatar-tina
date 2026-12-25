// node simplify.mjs name triangles : reads gen/name_{pos,nrm,uv,idx,lock}.bin, writes gen/name_low_*.bin
import fs from 'fs'; import { MeshoptSimplifier as S } from 'meshoptimizer/simplifier';
await S.ready; const [,, n, tris] = process.argv, rd = (k, T) => { const b = fs.readFileSync(`gen/${n}_${k}.bin`); return new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const pos = rd('pos', Float32Array), nrm = rd('nrm', Float32Array), uv = rd('uv', Float32Array), idx = rd('idx', Uint32Array), lock = rd('lock', Uint8Array), nv = pos.length / 3, at = new Float32Array(nv * 5);
for (let i = 0; i < nv; i++) { at.set(nrm.subarray(i*3, i*3+3), i*5); at.set(uv.subarray(i*2, i*2+2), i*5+3); }
const [out, err] = S.simplifyWithAttributes(idx, pos, 3, at, 5, [.5, .5, .5, 1, 1], lock, Math.min(idx.length, tris * 3), .02, ['LockBorder']);
fs.writeFileSync(`gen/${n}_low_idx.bin`, Buffer.from(out.buffer, out.byteOffset, out.byteLength)); console.log(n, idx.length / 3, '→', out.length / 3, 'error', err.toFixed(5));
