// Cuts the cloth along a line drawn on the screen.
// 1. every mesh edge the line crosses gets a vertex at the crossing, so the line becomes a path of mesh edges;
// 2. the cloth is opened along that path by giving each side its own copy of the vertices.
// `line`: [[px, py], …]; `project(x, y, z)`: [px, py, depth]; `reach(x, y, z)`: is this point of the cloth under the scissors?
const M = 1 << 21, key = (a, b) => a < b ? a * M + b : b * M + a, SNAP = 0.15, SHORT = 0.004, GAP = 0.0022;

export function cutCloth(cloth, line, project, reach) {
  const x = Array.from(cloth.x), v = Array.from(cloth.v), start = Array.from(cloth.start), pattern = Array.from(cloth.pattern), uvs = Array.from(cloth.uvs), per3 = [x, v, start, pattern], screen = [];
  let tri = Array.from(cloth.indices), rings = cloth.bands.map(b => ({ ring: [...b.ring], closed: b.closed }));
  const count = () => x.length / 3, see = i => { [screen[i * 3], screen[i * 3 + 1], screen[i * 3 + 2]] = project(x[i * 3], x[i * 3 + 1], x[i * 3 + 2]); }; for (let i = 0; i < count(); i++) see(i);
  const blend = (a, b, t, to) => { for (const l of per3) for (let k = 0; k < 3; k++) l[to * 3 + k] = l[a * 3 + k] * (1 - t) + l[b * 3 + k] * t; for (let k = 0; k < 2; k++) uvs[to * 2 + k] = uvs[a * 2 + k] * (1 - t) + uvs[b * 2 + k] * t; see(to); return to; };
  const fixed = new Set(cloth.ties.flatMap(t => [...t.pins, t.at, ...t.links.flatMap(l => [l[0], l[1]])])), cuts = new Set(), tips = new Set();
  const sides = new Map(); for (let t = 0; t < tri.length; t += 3) for (let e = 0; e < 3; e++) { const k = key(tri[t + e], tri[t + (e + 1) % 3]); sides.set(k, (sides.get(k) ?? 0) + 1); }
  for (const [k, c] of sides) if (c === 1) { fixed.add(k % M); fixed.add(Math.floor(k / M)); }                                    // the outline keeps its shape

  for (let s = 1; s < line.length; s++) {
    const [sx, sy] = line[s - 1], dx = line[s][0] - sx, dy = line[s][1] - sy, lo = [Math.min(sx, sx + dx), Math.min(sy, sy + dy)], hi = [Math.max(sx, sx + dx), Math.max(sy, sy + dy)], at = new Map(), seen = new Set(), slide = [];
    for (let t = 0; t < tri.length; t += 3) for (let e = 0; e < 3; e++) {
      const a = Math.min(tri[t + e], tri[t + (e + 1) % 3]), b = Math.max(tri[t + e], tri[t + (e + 1) % 3]), k = key(a, b); if (seen.has(k)) continue; seen.add(k);
      const ax = screen[a * 3], ay = screen[a * 3 + 1], aw = screen[a * 3 + 2], bx = screen[b * 3], by = screen[b * 3 + 1], bw = screen[b * 3 + 2];
      if (aw <= 0 || bw <= 0 || Math.max(ax, bx) < lo[0] || Math.min(ax, bx) > hi[0] || Math.max(ay, by) < lo[1] || Math.min(ay, by) > hi[1]) continue;
      const ex = bx - ax, ey = by - ay, den = dx * ey - dy * ex; if (Math.abs(den) < 1e-9) continue;
      const u = ((ax - sx) * ey - (ay - sy) * ex) / den, q = ((ax - sx) * dy - (ay - sy) * dx) / den; if (u < 0 || u >= 1 || q < 0 || q > 1) continue;
      const m = (q / bw) / ((1 - q) / aw + q / bw), p = [0, 1, 2].map(i => x[a * 3 + i] * (1 - m) + x[b * 3 + i] * m); if (!reach(...p)) continue;
      const long = Math.hypot(...[0, 1, 2].map(i => pattern[a * 3 + i] - pattern[b * 3 + i])), edge = Math.min(0.5, Math.max(SNAP, SHORT / long));
      if (m <= edge) { at.set(k, a); slide.push([a, b, m]); } else if (m >= 1 - edge) { at.set(k, b); slide.push([b, a, 1 - m]); } else at.set(k, [a, b, m]);
    }
    if (!at.size) continue;
    const slid = new Set(), fresh = new Map(); for (const [k, p] of at) if (Array.isArray(p)) { const i = blend(p[0], p[1], p[2], count()); at.set(k, i); fresh.set(k, i); if (cuts.has(k)) { cuts.add(key(p[0], i)); cuts.add(key(i, p[1])); } }
    for (const [a, b, m] of slide) if (!fixed.has(a) && !slid.has(a)) { slid.add(a); blend(a, b, m, a); }                            // move the vertex to the line, so the edge of the cut is smooth
    const next = [];
    for (let t = 0; t < tri.length; t += 3) {
      const c = [tri[t], tri[t + 1], tri[t + 2]], on = [0, 1, 2].map(e => at.get(key(c[e], c[(e + 1) % 3]))), add = [0, 1, 2].map(e => fresh.get(key(c[e], c[(e + 1) % 3]))), points = [...new Set(on.filter(p => p !== undefined))];
      if (points.length === 2) cuts.add(key(points[0], points[1])); else if (points.length === 1) { for (const w of c) if (tips.has(w) && w !== points[0]) cuts.add(key(w, points[0])); }
      if (points.length === 1) tips.add(points[0]);
      const splits = [0, 1, 2].filter(e => add[e] !== undefined);
      if (!splits.length) next.push(...c);
      else if (splits.length === 1) { const e = splits[0], a = c[e], b = c[(e + 1) % 3], o = c[(e + 2) % 3], m = add[e]; next.push(a, m, o, m, b, o); }
      else { const e = [0, 1, 2].find(i => add[i] === undefined), a = c[(e + 2) % 3], b = c[e], d = c[(e + 1) % 3], n = add[(e + 2) % 3], m = add[(e + 1) % 3]; next.push(a, n, m, n, b, m, b, d, m); }
    }
    tri = next;
    for (const b of rings) { const out = []; b.ring.forEach((p, i) => { out.push(p); if (i < b.ring.length - 1 || b.closed) { const m = fresh.get(key(p, b.ring[(i + 1) % b.ring.length])); if (m !== undefined) out.push(m); } }); b.ring = out; }
  }

  const touched = new Set(), around = new Map(), copies = new Map(); for (const k of cuts) { touched.add(k % M); touched.add(Math.floor(k / M)); }
  for (let t = 0; t < tri.length; t++) if (touched.has(tri[t])) { if (!around.has(tri[t])) around.set(tri[t], []); around.get(tri[t]).push(Math.floor(t / 3)); }
  const sideways = [];
  for (const [p, fan] of around) {
    const left = new Set(fan), groups = []; while (left.size) {
      const todo = [left.values().next().value], group = []; left.delete(todo[0]);
      while (todo.length) { const f = todo.pop(); group.push(f); for (let e = 0; e < 3; e++) { const u = tri[f * 3 + e]; if (u === p || cuts.has(key(p, u))) continue; for (const o of left) if (tri[o * 3] === u || tri[o * 3 + 1] === u || tri[o * 3 + 2] === u) { left.delete(o); todo.push(o); } } }
      groups.push(group);
    }
    if (groups.length < 2) continue;
    groups.forEach((group, g) => {
      let i = p; if (g) { i = blend(p, p, 0, count()); if (!copies.has(p)) copies.set(p, [p]); copies.get(p).push(i); for (const f of group) for (let e = 0; e < 3; e++) { const u = tri[f * 3 + e]; if (u === p) tri[f * 3 + e] = i; else if (cuts.has(key(p, u))) cuts.add(key(i, u)); } }
      sideways.push([i, group]);
    });
  }
  if (!copies.size) return false;
  // Trim a hair's breadth off each side, so the cut can be seen.
  const trims = sideways.map(([i, group]) => { const both = [x, pattern].map(l => { const d = [0, 0, 0]; for (const f of group) for (let e = 0; e < 3; e++) for (let k = 0; k < 3; k++) d[k] += l[tri[f * 3 + e] * 3 + k] - l[i * 3 + k]; const n = Math.hypot(...d) || 1; return d.map(c => c / n * GAP); }); return [i, both]; });
  for (const [i, [a, b]] of trims) for (let k = 0; k < 3; k++) { x[i * 3 + k] += a[k]; pattern[i * 3 + k] += b[k]; }

  // Crumbs smaller than a fingernail (between folds) are swept away.
  const up = Int32Array.from({ length: count() }, (_, i) => i), top = i => { while (up[i] !== i) i = up[i] = up[up[i]]; return i; }, size = new Map(); for (let t = 0; t < tri.length; t += 3) { up[top(tri[t])] = top(tri[t + 1]); up[top(tri[t])] = top(tri[t + 2]); }
  for (let t = 0; t < tri.length; t += 3) { const [a, b, c] = [tri[t] * 3, tri[t + 1] * 3, tri[t + 2] * 3], m = [0, 1, 2].map(k => pattern[b + k] - pattern[a + k]), n = [0, 1, 2].map(k => pattern[c + k] - pattern[a + k]), k = top(tri[t]); size.set(k, (size.get(k) ?? 0) + Math.hypot(m[1] * n[2] - m[2] * n[1], m[2] * n[0] - m[0] * n[2], m[0] * n[1] - m[1] * n[0]) / 2); }
  tri = tri.filter((p, i) => size.get(top(p)) > 2e-4);

  // A neckline that has been cut through no longer holds together there.
  const joined = new Set(); for (let t = 0; t < tri.length; t += 3) for (let e = 0; e < 3; e++) joined.add(key(tri[t + e], tri[t + (e + 1) % 3])); const all = p => copies.get(p) ?? [p], bands = [];
  for (const { ring, closed } of rings) {
    const chains = []; for (let i = 0; i < ring.length - (closed ? 0 : 1); i++) {
      let found = null; const last = chains.at(-1)?.at(-1), from = all(ring[i]).sort((a, b) => (b === last) - (a === last)); for (const a of from) for (const b of all(ring[(i + 1) % ring.length])) if (!found && joined.has(key(a, b))) found = [a, b];
      if (!found) { chains.push([]); continue; } if (last === found[0]) chains.at(-1).push(found[1]); else chains.push(found);
    }
    const good = chains.filter(c => c.length > 1); if (closed && good.length === 1 && good[0][0] === good[0].at(-1)) bands.push({ ring: good[0].slice(0, -1), closed: true });
    else { if (closed && good.length > 1 && good.at(-1).at(-1) === good[0][0]) good[0] = [...good.pop(), ...good[0].slice(1)]; for (const c of good) bands.push({ ring: c }); }
  }
  const ties = cloth.ties.map(t => ({ ...t, pins: t.pins.flatMap(all) }));
  cloth.load({ ...cloth.save(), x: Float32Array.from(x), v: Float32Array.from(v), start: Float32Array.from(start), pattern: Float32Array.from(pattern), uvs: Float32Array.from(uvs), indices: Uint32Array.from(tri), bands, ties });
  return true;
}
