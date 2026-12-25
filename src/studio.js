import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

// `own` = share of the light already present in the photo-based texture; the rest comes from the scene.
export const LIGHTS = {
  retrato: { name: 'Retrato', note: 'Luz suave, como na fotografia', bg: '#d3d5d6', own: 0.74, env: 0.22, fill: 1.5, key: 1.5, color: '#fff6ec', at: [0.9, 4, 2.6], shadow: 0.13 },
  janela: { name: 'Janela', note: 'Luz quente de lado', bg: '#cfc4b4', own: 0.4, env: 0.22, fill: 0.95, key: 2.7, color: '#ffdcb0', at: [3.6, 2.7, 1.5], shadow: 0.3 },
  palco: { name: 'Palco', note: 'Contraste, fundo escuro', bg: '#1b1e2c', own: 0.26, env: 0.14, fill: 0.3, key: 3.3, color: '#fff2e0', at: [-2, 4, 2.6], shadow: 0.55 },
};

export function createStudio(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.toneMapping = THREE.NeutralToneMapping; renderer.shadowMap.enabled = true;
  const scene = new THREE.Scene(); scene.background = new THREE.Color(); const pm = new THREE.PMREMGenerator(renderer); scene.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture; pm.dispose();
  const camera = new THREE.PerspectiveCamera(24, 1, 0.05, 40);
  const key = new THREE.DirectionalLight(); key.castShadow = true; key.shadow.mapSize.set(1536, 1536); key.shadow.bias = -0.0004; key.shadow.normalBias = 0.012; key.shadow.radius = 9;
  Object.assign(key.shadow.camera, { left: -1.2, right: 1.2, top: 1.3, bottom: -1.3, near: 0.5, far: 9 }); key.target.position.set(0, 0.85, 0); scene.add(key, key.target);
  const fill = new THREE.HemisphereLight('#ffffff', '#cfc8bd'); scene.add(fill);                      // diffuse only: no milky highlights on skin
  const floor = new THREE.Mesh(new THREE.CircleGeometry(6, 48).rotateX(-Math.PI / 2), new THREE.ShadowMaterial()); floor.receiveShadow = true; scene.add(floor);
  const c = document.createElement('canvas'); c.width = c.height = 128; const g = c.getContext('2d'), r = g.createRadialGradient(64, 64, 4, 64, 64, 62); r.addColorStop(0, 'rgba(0,0,0,.55)'); r.addColorStop(0.5, 'rgba(0,0,0,.2)'); r.addColorStop(1, 'rgba(0,0,0,0)'); g.fillStyle = r; g.fillRect(0, 0, 128, 128);
  const contact = new THREE.Mesh(new THREE.PlaneGeometry(0.78, 0.56).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false, toneMapped: false })); contact.position.set(0, 0.002, 0.02); scene.add(contact);

  const stool = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshStandardMaterial({ color: '#b98e62', roughness: 0.75 })); stool.castShadow = stool.receiveShadow = true; stool.visible = false; scene.add(stool);

  let skins = [], preset = LIGHTS.retrato, exact = false;
  const paint = () => {
    // In the comparison the texture is shown as is, without scene light. The skin never gets a tone curve: it would shift the photo's colours.
    const own = exact ? 1 : preset.own; for (const m of skins) { m.color.setScalar(1 - own); m.emissive.setScalar(own); m.needsUpdate = true; }
    scene.background.set(exact ? '#d3d5d6' : preset.bg); scene.environmentIntensity = exact ? 0 : preset.env; fill.intensity = exact ? 0 : preset.fill; key.intensity = exact ? 0 : preset.key; key.color.set(preset.color); key.position.set(...preset.at); floor.material.opacity = exact ? 0 : preset.shadow; contact.visible = !exact;
  };
  return {
    renderer, scene, camera,
    // A plain round stool; `up` is how far it has come out of the floor.
    setStool(s) {
      stool.visible = !!s && s.up > 0.01; if (!stool.visible) return;
      if (!stool.userData.r) { const { r, h } = s, e = 0.014, l = [[0, 0], [r - 0.006, 0], [r, 0.006]]; for (let i = 0; i <= 6; i++) { const a = i / 6 * Math.PI / 2; l.push([r - e + Math.cos(a) * e, h - e + Math.sin(a) * e]); } l.push([0, h]); stool.geometry = new THREE.LatheGeometry(l.map(p => new THREE.Vector2(...p)), 72); stool.userData.r = r; }
      stool.position.set(s.x, 0, s.z); stool.scale.y = s.up;
    },
    setLight(id) { preset = LIGHTS[id]; paint(); }, setExact(on) { exact = on; paint(); },
    addAvatar(root) {
      root.traverse(o => { if (!o.isMesh) return; o.castShadow = o.receiveShadow = true; const m = o.material; m.emissiveMap = m.map; m.map.anisotropy = 8; m.roughness = m.name === 'head' ? 0.72 : 0.85; m.normalScale.setScalar(m.name === 'head' ? 0.35 : 0.7); m.shadowSide = THREE.BackSide; m.toneMapped = false; skins.push(m); });
      scene.add(root); paint();
    },
    resize(w, h) { renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); },
  };
}
