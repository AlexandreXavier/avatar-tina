import * as THREE from 'three';

// How each fabric moves (bend compliance, weight, drag) and how it catches light.
export const FABRICS = {
  algodao: { name: 'Algodão', bend: 0.06, weight: 0.2, damping: 1.3, friction: 0.5, roughness: 0.86, sheen: 0.2, sheenRoughness: 0.8, weave: 1 },
  seda: { name: 'Seda', bend: 0.6, weight: 0.13, damping: 0.8, friction: 0.28, roughness: 0.34, sheen: 0.5, sheenRoughness: 0.35, weave: 0.15 },
  la: { name: 'Lã', bend: 0.025, weight: 0.36, damping: 1.7, friction: 0.7, roughness: 1, sheen: 0.25, sheenRoughness: 0.9, weave: 2.2 },
  linho: { name: 'Linho', bend: 0.03, weight: 0.19, damping: 1.3, friction: 0.55, roughness: 0.94, sheen: 0.1, sheenRoughness: 0.9, weave: 1.7 },
  ganga: { name: 'Ganga', bend: 0.007, weight: 0.42, damping: 1.6, friction: 0.6, roughness: 0.9, sheen: 0.08, sheenRoughness: 0.9, weave: 1.5 },
};
export const PATTERNS = { liso: 'Liso', xadrez: 'Xadrez', riscas: 'Riscas' };
export const COLORS = [['#23294a', 'Azul-noite'], ['#a8232f', 'Vermelho'], ['#ebe3d0', 'Creme'], ['#7d8596', 'Cinza-azulado'], ['#b9824f', 'Caramelo'], ['#3f5a4a', 'Verde-garrafa']];

const canvas = (size, draw) => { const c = document.createElement('canvas'); c.width = c.height = size; draw(c.getContext('2d'), size); return c; };
const texture = (c, repeat, srgb) => { const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.setScalar(repeat); t.anisotropy = 8; if (srgb) t.colorSpace = THREE.SRGBColorSpace; return t; };

function colorMap(pattern, color) {
  const base = new THREE.Color(color), light = base.getHSL({}).l > 0.6, tone = (l, s = 1) => { const h = base.getHSL({}); return '#' + new THREE.Color().setHSL(h.h, Math.min(1, h.s * s), Math.max(0, Math.min(1, h.l + l))).getHexString(); };
  if (pattern === 'riscas') return texture(canvas(256, (g, n) => { g.fillStyle = color; g.fillRect(0, 0, n, n); g.fillStyle = light ? '#23294a' : '#ebe3d0'; g.fillRect(0, 0, n * 0.3, n); }), 14, true);
  if (pattern === 'xadrez') return texture(canvas(512, (g, n) => {
    g.fillStyle = color; g.fillRect(0, 0, n, n);
    const bands = [[0.04, 0.2, tone(light ? -0.3 : 0.22, 0.7), 0.6], [0.52, 0.2, light ? '#a8232f' : '#11142a', 0.5], [0.3, 0.025, '#f4efe2', 0.85], [0.36, 0.025, '#c8313c', 0.85], [0.82, 0.03, '#c8313c', 0.8], [0.9, 0.015, '#f4efe2', 0.85]];
    for (const [at, w, c, a] of bands) { g.globalAlpha = a; g.fillStyle = c; g.fillRect(at * n, 0, w * n, n); g.globalAlpha = a * 0.72; g.fillRect(0, at * n, n, w * n); }
  }), 5.5, true);
  return null;
}
let weave;
function weaveMap() {
  return weave ??= texture(canvas(64, (g, n) => {
    const im = g.createImageData(n, n); for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const over = ((x >> 3) + (y >> 3)) & 1, a = ((over ? x : y) % 8) / 8 * Math.PI, b = ((over ? y : x) % 8) / 8 * Math.PI, h = 90 + 130 * Math.sin(b) * (0.7 + 0.3 * Math.sin(a)); im.data.set([h, h, h, 255], (y * n + x) * 4); }
    g.putImageData(im, 0, 0);
  }), 70, false);
}

export function dress(material, { fabric, pattern, color }) {
  const f = FABRICS[fabric]; material.map?.dispose(); material.map = colorMap(pattern, color); material.color.set(material.map ? '#ffffff' : color);
  material.roughness = f.roughness; material.sheen = f.sheen; material.sheenRoughness = f.sheenRoughness; material.sheenColor.set(color).lerp(new THREE.Color('#ffffff'), 0.15);
  material.bumpMap = weaveMap(); material.bumpScale = f.weave * 0.25; material.needsUpdate = true;
}
