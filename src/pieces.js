// Garments, drawn as flat patterns and placed around the avatar in metres. All are worn over the clothes in the photo.
const TAU = Math.PI * 2;

// Regular grid of (nu × nv) vertices; `at(u, v)` gives the starting point, `flat(u, v)` the sewing pattern.
function grid(nu, nv, at, flat, { closed = false, skip } = {}) {
  const positions = [], pattern = [], uvs = [], indices = [], id = (i, j) => j * nu + (closed ? i % nu : i);
  for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) {
    const u = i / (closed ? nu : nu - 1), v = j / (nv - 1), p = at(u, v); positions.push(...p);
    const f = flat ? flat(u, v) : p; pattern.push(...f); uvs.push(f[0], f[2] ?? 0);
  }
  for (let j = 0; j < nv - 1; j++) for (let i = 0; i < nu - (closed ? 0 : 1); i++) {
    const a = id(i, j), b = id(i + 1, j), c = id(i, j + 1), d = id(i + 1, j + 1); if (skip?.(i, j)) continue;
    if ((i + j) % 2) indices.push(a, c, b, b, c, d); else indices.push(a, c, d, a, d, b);
  }
  return { positions: Float32Array.from(positions), pattern: Float32Array.from(pattern), uvs: Float32Array.from(uvs), indices: Uint32Array.from(indices), id };
}

// A ring sector lying flat around the neck; angle 0 is the front, the opening faces forward.
// `folds` waves run around it and grow towards the hem: extra cloth that falls into pleats.
function collar({ nu, nv, open, inner, outer, y, z = -0.012, drop = 0.1, folds = 9, wave = 0.05 }) {
  const at = (u, v) => {
    const a = open / 2 + u * (TAU - open), r = v, rx = inner[0] + (outer - inner[0]) * r, rz = inner[1] + (outer - inner[1]) * r;
    return [Math.sin(a) * rx, y - drop * r + wave * r * Math.sin(u * folds * TAU), z + Math.cos(a) * rz];
  };
  return grid(nu, nv, at, null);
}

const row = (g, nu, j) => Array.from({ length: nu }, (_, i) => g.id(i, j));

// Buttons down an opening: they join the first and the last column of the grid.
const buttons = (g, nu, rows) => rows.map((j, i) => ({ name: `Botão ${i + 1}`, at: g.id(0, j), links: [[g.id(0, j), g.id(nu - 1, j), 0.002]] }));

export const PIECES = {
  xaile: {
    name: 'Xaile', note: 'Meia-lua nos ombros',
    build() {
      const g = collar({ nu: 96, nv: 20, open: 0.62, inner: [0.135, 0.12], outer: 0.6, y: 1.43 }), a = g.id(0, 3), b = g.id(95, 3);
      const c = g.id(0, 1), ties = [{ name: 'Broche de cima', at: c, links: [[c, g.id(95, 1), 0.02]] }, { name: 'Broche de baixo', at: a, links: [[a, b, 0.012]] }];
      return { ...g, ties, bands: [{ ring: row(g, 96, 0) }, { ring: row(g, 96, 2) }] };
    },
  },
  poncho: {
    name: 'Poncho', note: 'Botões na diagonal',
    build() {
      const nu = 105, nv = 19, y = 1.43, at = (u, v) => {
        const a = (u + 0.1) * TAU, c = Math.sin(a), s = Math.cos(a), k = 0.62 / (Math.abs(c) + Math.abs(s)) * 1.28, r = v ** 0.94;
        return [c * (0.115 + (k - 0.115) * r), y - 0.1 * r + 0.05 * r * Math.sin(u * 11 * TAU), -0.012 + s * (0.1 + (k - 0.1) * r)];
      };
      const g = grid(nu, nv, at); return { ...g, ties: buttons(g, nu, [0, 2, 5, 8, 11, 14, 17]), bands: [{ ring: row(g, nu, 0) }] };
    },
  },
  manto: {
    name: 'Manto', note: 'Abotoado à frente',
    build() {
      const nu = 105, nv = 24, g = grid(nu, nv, (u, v) => { const a = u * TAU; return [Math.sin(a) * (0.13 + 0.6 * v), 1.43 - 0.12 * v + 0.06 * v * Math.sin(u * 9 * TAU), -0.012 + Math.cos(a) * (0.115 + 0.615 * v)]; });
      return { ...g, ties: buttons(g, nu, [1, 4, 8, 12, 16, 20]), bands: [{ ring: row(g, nu, 0) }, { ring: row(g, nu, 2) }] };
    },
  },
  capa: {
    name: 'Capa', note: 'Comprida, para trás',
    build() {
      const nu = 90, nv = 28, g = collar({ nu, nv, open: 1.9, inner: [0.135, 0.12], outer: 0.98, y: 1.415, drop: 0.16, folds: 8, wave: 0.075 });
      const pins = Array.from({ length: 10 }, (_, i) => g.id(Math.round(i / 9 * (nu - 1)), 0));
      return { ...g, ties: [{ name: 'Cordão', at: pins[0], links: [[pins[0], pins[9], 0.1]] }, { name: 'Fecho esquerdo', at: pins[1], pins: pins.slice(0, 5) }, { name: 'Fecho direito', at: pins[8], pins: pins.slice(5) }] };
    },
  },
  cachecol: {
    name: 'Cachecol', note: 'À volta do pescoço',
    build() {
      const nu = 100, nv = 10, len = 1.72, wide = 0.2, at = (u, v) => {
        const s = (u - 0.5) * len, side = Math.sign(s) || 1, a = Math.abs(s), arc = 0.3, w = v - 0.5;
        if (a < arc) { const t = a / arc * Math.PI * 0.62; return [side * Math.sin(t) * (0.125 + w * 0.12), 1.44 - 0.03 * (a / arc) - Math.abs(w) * 0.02, -0.02 - Math.cos(t) * (0.12 + w * 0.12)]; }
        const t = Math.PI * 0.62, d = a - arc; return [side * (Math.sin(t) * (0.125 + w * 0.12) - Math.min(d, 0.1) * 0.35), 1.41 - d * 0.96, -0.02 - Math.cos(t) * (0.12 + w * 0.12) + Math.min(d, 0.12) * 0.95];
      };
      const g = grid(nu, nv, at, (u, v) => [(u - 0.5) * len, 0, v * wide]), a = g.id(26, 5), b = g.id(nu - 27, 5); return { ...g, ties: [{ name: 'Broche', at: a, links: [[a, b, 0.05]] }] };
    },
  },
  avental: {
    name: 'Avental', note: 'Preso na cintura',
    build() {
      const nu = 34, nv = 46, high = 0.86, half = v => { const h = v * high; return h < 0.24 ? 0.115 + 0.115 * (h / 0.24) ** 2 : 0.23 + 0.03 * (h - 0.24); };
      const at = (u, v) => { const x = (u * 2 - 1) * half(v); return [x, 1.27 - v * high, 0.165 - x * x * 1.6]; }, flat = (u, v) => [(u * 2 - 1) * half(v), 0, v * high];
      const g = grid(nu, nv, at, flat), row = Math.round(0.24 / high * (nv - 1));
      const tie = (name, ...pins) => ({ name, at: pins[0], pins });
      return { ...g, ties: [tie('Alça direita', g.id(1, 0), g.id(0, 0)), tie('Alça esquerda', g.id(nu - 2, 0), g.id(nu - 1, 0)), tie('Atilho direito', g.id(0, row)), tie('Atilho esquerdo', g.id(nu - 1, row))] };
    },
  },
};
