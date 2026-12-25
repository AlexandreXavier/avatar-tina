"""retouch.py head|body : second pass on the baked textures. Hair, collar, neckline and neck; the face is never touched.
The portrait is split into layers (hair, skin, shirt, t-shirt band). Each surface only reads its own layer, whose colours are
carried past its outline, so nothing bleeds. The crown, which no photo shows, gets strands in the colours of the real hair."""
import os, sys, time, numpy as np, cv2; from PIL import Image; from scipy.spatial import cKDTree; from scipy import ndimage as nd; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
Image.MAX_IMAGE_PIXELS = None; t0 = time.time(); log = lambda *a: print('%5.1fs' % (time.time()-t0), *a, flush=True); n = sys.argv[1]
C = np.load('gen/photocam.npz'); N, f = int(C['N']), float(C['f']); Q = np.load('align.npz')['Q']; iod = np.linalg.norm(Q[473]-Q[468]); chin_row, brow_row = Q[152,1], Q[9,1]
photo = cv2.cvtColor(cv2.imread('views/head_full.png'), cv2.COLOR_BGR2RGB); clean = cv2.cvtColor(cv2.imread('gen/ears_vis.png'), cv2.COLOR_BGR2RGB)
def view(P): return ((P-C['t'])@C['R']/C['s'])@C['rot'].T+C['tr']
def pix(Y): return np.c_[N/2+f*Y[:,0]/-Y[:,2], N/2-f*Y[:,1]/-Y[:,2]]
def look(im, p):
    im = im.reshape(im.shape[0], im.shape[1], -1); x = np.clip(p[:,0], 0, im.shape[1]-1.001).astype('f4'); y = np.clip(p[:,1], 0, im.shape[0]-1.001).astype('f4'); i, j = x.astype(int), y.astype(int); a, b = (x-i)[:,None], (y-j)[:,None]
    return (im[j,i]*(1-a)+im[j,i+1]*a)*(1-b)+(im[j+1,i]*(1-a)+im[j+1,i+1]*a)*b
ss = lambda a, b, x: (lambda k: k*k*(3-2*k))(np.clip((x-a)/(b-a), 0, 1)); K_ = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k,k))
grow = lambda m, k: cv2.dilate(m.astype('u1'), K_(k)) > 0; shrink = lambda m, k: cv2.erode(m.astype('u1'), K_(k)) > 0
# --- layers of the portrait
H, S, V = (cv2.cvtColor(clean, cv2.COLOR_RGB2HSV).astype(int)[...,i] for i in range(3)); rows, cols = np.mgrid[:N,:N]; mid = Q[152,0]
bg0 = cv2.imread('gen/mask_bg.png', 0) > 0; pale = (((S < 52) & (V > 92)) | ((S < 60) & (V > 112))) & grow(bg0, 131) & (rows < chin_row+1.3*iod); bg = grow(bg0, 13) | grow(pale, 9); skin = cv2.imread('gen/mask_skin.png', 0) > 127
cream = (S < 62) & (V > 150) & (rows > chin_row+.55*iod) & (abs(cols-mid) < 1.15*iod) & ~skin; lab, k = nd.label(shrink(cream, 5)); size = np.bincount(lab.ravel()); size[0] = 0; tee = grow(lab == size.argmax(), 7) & cream
brown = cv2.morphologyEx(((H > 4) & (H < 27) & (S < 175) & (V < 185)).astype('u1'), cv2.MORPH_OPEN, K_(9)) > 0
red = grow(((H > 165) | (H < 4)) & (S > 90) & (V > 70), 21); blue = (H > 95) & (H < 165) & (V > 28)
shirt = (red | grow(cv2.morphologyEx(blue.astype('u1'), cv2.MORPH_OPEN, K_(5)), 15)) & ~grow(bg0, 7) & ~grow(skin, 9) & ~grow(tee, 5) & ~brown & (rows > chin_row+.12*iod)
lower = rows > brow_row
layers = {'hair': ~bg & ~shirt & ~grow(tee, 5) & ~(grow(skin, 7) & lower) & (rows < chin_row+1.6*iod), 'skin': ~bg & ~grow(shirt, 3) & ~grow(tee, 7), 'shirt': shirt, 'tee': shrink(tee, 5)}
deep = lambda m, k=9: shrink(m, k); label = np.zeros((N,N), 'f4')
for v, m_ in ((1, skin), (2, (brown | (V < 60)) & ~grow(skin, 5) & ~shirt & ~bg), (3, shirt), (5, tee)): label[deep(m_)] = v          # what the portrait shows, away from outlines
def spread(ok):                                                                          # keep the layer, carry its colours outwards
    ok = shrink(ok, 3); d, (i, j) = nd.distance_transform_edt(~ok, return_indices=True); im = clean[i, j].astype('f4'); soft = cv2.GaussianBlur(im, (0,0), 6); a = np.clip(d/12, 0, 1)[...,None]; return im*(1-a)+soft*a, d.astype('f4')
layers = {k: spread(v) for k, v in layers.items()}; hull = cv2.fillConvexPoly(np.zeros((N,N), 'u1'), cv2.convexHull(Q[:468].astype(np.int32)), 1); face = cv2.GaussianBlur(grow(hull, 15).astype('f4'), (0,0), 5)
cv2.imwrite('gen/layers.png', np.hstack([cv2.cvtColor(cv2.resize(l[0].astype('u1'), (700,700)), cv2.COLOR_RGB2BGR) for l in layers.values()])); log('layers')
# --- which surface does the portrait see
M = {k: dict(np.load(f'gen/{k}_cut.npz')) for k in ('head','body')}; cam = (-C['tr']@C['rot'])*C['s']@C['R'].T+C['t']; D = N//2; rng = np.random.default_rng(1)
def depth():
    Z = np.full(D*D, -99., 'f4')
    for m in M.values():
        c = m['P'][m['F']].mean(1); s_ = m['F'][(c[:,1] > .88) & (c[:,2] > -.08)]; w = rng.dirichlet((1,1,1), (6, len(s_))).astype('f4'); P = np.einsum('kfi,fid->kfd', w, m['P'][s_]).reshape(-1,3); y = view(P); p = (pix(y)/2).astype(int); ok = ((p >= 0) & (p < D)).all(1); np.maximum.at(Z, p[ok,1]*D+p[ok,0], y[ok,2].astype('f4'))
    return cv2.erode(cv2.dilate(Z.reshape(D,D), np.ones((3,3))), np.ones((3,3)))
# --- texels of this atlas, with their place on the surface
m = M[n]; T = np.array(Image.open(f'gen/{n}_final.png')).astype('f4'); raw = np.array(Image.open(f'gen/{n}_color.png')); K = T.shape[0]; F, cls = m['F'], m['cls']; c = m['P'][F].mean(1); top = max(M[k]['P'][M[k]['F']].reshape(-1,3)[:,1].max() for k in M)
use = np.where(((cls == 2) | (c[:,1] < 1.10)) & (c[:,1] > .90))[0] if n == 'head' else np.where(c[:,1] > .90)[0]
cache = f'gen/texels_{n}.npz'
if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(f'gen/{n}_cut.npz'): q = np.load(cache); I, B, FI, Z = q['I'], q['B'], q['FI'], q['Z']
else:
    Z = depth(); uv = m['UV'][F[use]]*K; lo = np.floor(uv.min(1)-1.5).astype(int); ext = (np.ceil(uv.max(1)+1.5).astype(int)-lo).max(1); I, B, FI = [], [], []
    for e in np.unique(np.minimum(((ext+3)//4)*4, 64)):
        q = np.where(np.minimum(((ext+3)//4)*4, 64) == e)[0]; oy, ox = np.mgrid[:e,:e]; off = np.stack([ox.ravel(), oy.ravel()], 1)
        for s_ in range(0, len(q), max(1, 3_000_000//e**2)):
            g = q[s_:s_+max(1, 3_000_000//e**2)]; a, b, d = (uv[g,i] for i in range(3)); den = ((b-a)[:,0]*(d-a)[:,1]-(b-a)[:,1]*(d-a)[:,0]); g_ok = abs(den) > 1e-9; g, a, b, d, den = g[g_ok], a[g_ok], b[g_ok], d[g_ok], den[g_ok]
            t = lo[g][:,None]+off[None]; r = t+.5-a[:,None]; u_ = (r[...,0]*(d-a)[:,None,1]-r[...,1]*(d-a)[:,None,0])/den[:,None]; v_ = (r[...,1]*(b-a)[:,None,0]-r[...,0]*(b-a)[:,None,1])/den[:,None]
            tol = 1.3*np.sqrt(np.maximum(((b-a)**2).sum(1), ((d-a)**2).sum(1)))/abs(den); tol = np.minimum(tol, 1.5)[:,None]; hit = (u_ > -tol) & (v_ > -tol) & (u_+v_ < 1+tol) & (t >= 0).all(-1) & (t < K).all(-1)
            fi, ti = np.nonzero(hit); inside = np.minimum(np.minimum(u_, v_), 1-u_-v_)[fi,ti]; I.append(t[fi,ti,1]*K+t[fi,ti,0]); B.append(np.c_[u_[fi,ti], v_[fi,ti], inside]); FI.append(use[g[fi]])
    I, B, FI = np.concatenate(I), np.concatenate(B).astype('f4'), np.concatenate(FI); o = np.lexsort((-B[:,2], I)); I, B, FI = I[o], B[o], FI[o]; keep = np.r_[True, I[1:] != I[:-1]]; I, B, FI = I[keep], B[keep], FI[keep]
    np.savez(cache, I=I, B=B, FI=FI, Z=Z)
u_, v_ = np.clip(B[:,0], 0, 1), np.clip(B[:,1], 0, 1); w = np.c_[1-u_-v_, u_, v_]; tri = F[FI]; P = np.einsum('ni,nid->nd', w, m['P'][tri]); Nn = np.einsum('ni,nid->nd', w, m['N'][tri]); Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)+1e-9; log('texels', len(I))
Y = view(P); p = pix(Y); to = cam-P; to /= np.linalg.norm(to, axis=1, keepdims=True); nv = (Nn*to).sum(1); ij = np.clip((p/2).astype(int), 0, D-1); inside = ((p > 8) & (p < N-8)).all(1)
seen = ss(.035, .018, Z[ij[:,1], ij[:,0]]-Y[:,2])*inside*np.clip((N-12-p[:,1])/90, 0, 1); k = cls[FI].copy()
if n == 'body': k[((k == 3) | (k == 4)) & (P[:,1] > 1.075)] = 2
lb = label[np.clip(p[:,1].astype(int), 0, N-1), np.clip(p[:,0].astype(int), 0, N-1)]*((seen > .6) & (nv > .12))
A = np.load('align.npz'); chin = (A['s']*A['Hd'][152]@A['R'].T+A['t'])[1]; hsv = lambda c_: cv2.cvtColor(c_.reshape(-1,1,3), cv2.COLOR_RGB2HSV).reshape(-1,3).astype(int); own = hsv(raw.reshape(-1,3)[I]); turned = np.zeros(len(I), bool)
if n == 'head':
    pearl = (own[:,1] < 60) & (own[:,2] > 140) & (abs(P[:,0]) > .042) & (P[:,1] > chin+.01) & (P[:,1] < chin+.06); near = np.where((abs(P[:,0]) > .04) & (P[:,1] > chin) & (P[:,1] < chin+.07))[0]; d, _ = cKDTree(P[pearl][::5]).query(P[near], distance_upper_bound=.0022, workers=2); stud = np.zeros(len(I), bool); stud[near] = np.isfinite(d); log('earrings', stud.sum())
    above, sk = p[:,1] < brow_row, look(grow(skin, 5).astype('f4'), p)[:,0]; outside = look(face, p)[:,0] < .05
    turned = (k == 1) & ((outside & (lb == 2)) | (above & ((sk < .5) | ((nv < .30) & (own[:,2] < 205))))); k[turned] = 2; orange = (k == 2) & (p[:,1] > chin_row) & (own[:,0] < 19) & (own[:,1] > 105) & (own[:,2] > 85) & (abs(P[:,0]) < .06); k[orange] = 1; k[(k == 2) & (p[:,1] > chin_row) & (own[:,1] < 75) & (own[:,2] > 145) & (abs(P[:,0]) < .06)] = 1
# the light band of the t-shirt, decided on the generated colours and smoothed over neighbours
if n == 'body':
    uvc = np.clip((m['UV'][F].mean(1)*K).astype(int), 0, K-1); fc = hsv(raw[uvc[:,1], uvc[:,0]]); near = np.where((abs(c[:,0]) < .075) & (c[:,1] > .93) & (c[:,1] < 1.03) & (c[:,2] > -.02) & (cls == 3))[0]
    light = (fc[near,1] < 48) & (fc[near,2] > 165) & (fc[near,0] < 45); _, nb = cKDTree(c[near]).query(c[near], k=61, workers=2); band = np.zeros(len(F), bool); band[near] = light[nb].mean(1) > .5; bi = np.where(band)[0]; pr = cKDTree(c[bi]).query_pairs(.004, output_type='ndarray'); _, comp = connected_components(coo_matrix((np.ones(len(pr)), (pr[:,0], pr[:,1])), (len(bi),)*2), False); band[bi[comp != np.bincount(comp).argmax()]] = False; k[band[FI]] = 5; log('t-shirt band', band.sum())
    # the generated colours confuse shirt, skin and hair around the collar: the portrait decides, then neighbours vote
    z = (P[:,1] > .92) & (P[:,1] < 1.075) & (P[:,2] > -.06); was = k.copy(); k[z & (lb == 3) & np.isin(k, (1,2,5))] = 3; k[z & (lb == 2) & (k == 3)] = 2; k[z & (lb == 5) & (k == 2)] = 5; warm = (own[:,0] < 19) & (own[:,1] > 65) & (own[:,2] > 60); k[z & (lb == 5) & (k == 3) & (own[:,1] < 70) & (own[:,2] > 150)] = 5; k[z & (k == 3) & (lb == 1) & (abs(P[:,0]) < .041) & (P[:,1] > .977)] = 1; k[z & (lb == 1) & ((k == 2) | ((k == 3) & warm))] = 1
    k[z & (k == 1) & (lb != 1) & (abs(P[:,0]) > .046) & (P[:,1] < 1.0)] = 3; zi = np.where(z & (k != 4))[0]
    for few in (45000, 160000):                                              # first the larger stray pieces, then the outlines
        vs = rng.choice(zi, min(len(zi), few), replace=False); _, nb = cKDTree(P[vs]).query(P[zi], k=41, workers=3); votes = np.stack([(k[vs][nb] == v).mean(1) for v in (1,2,3,5)], 1); win = np.array([1,2,3,5])[votes.argmax(1)]; swap = (np.isin(k[zi], (3,5)) & np.isin(win, (3,5))) | (k[zi] == 2); k[zi] = np.where(votes.max(1) > np.where(swap, .66, .5), win, k[zi])
    turned = k != was; log('relabelled', int(turned.sum()))
old = T.reshape(-1,3)[I]; new, w = old.copy(), np.zeros(len(I), 'f4'); safe = 1-look(face, p)[:,0]*(seen > 0) if n == 'head' else np.ones(len(I)); below = ss(chin_row+.02*iod, chin_row+.10*iod, p[:,1])
def lay(sel, name, a, b, reach):
    q = np.where(sel)[0]; im, d = layers[name]; new[q] = look(im, p[q]); w[q] = seen[q]*ss(a, b, nv[q])*ss(reach, reach*.6, look(d, p[q])[:,0]); return q
q = lay(k == 2, 'hair', .16, .42, 60); w[q] *= np.maximum(ss(.35, .62, nv[q]), ss(top-.03, top-.06, P[q,1]))
grey_ = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY).astype('f4')+8; detail = np.clip(grey_/cv2.GaussianBlur(grey_, (0,0), 14), .55, 1.7).ravel()[I[q]]; far = ss(2, 14, look(layers['hair'][1], p[q])[:,0]); new[q] *= (1+(detail-1)*far)[:,None]      # beyond the outline: photo tone, generated strands
q = lay(k == 1, 'skin', .10, .30, 40); w[q] *= below[q] if n == 'head' else 1
if n == 'body': lay(k == 3, 'shirt', .08, .30, 34); lay(k == 5, 'tee', -.2, .05, 90)
if n == 'head': w[stud] = 0
w *= safe; out = old*(1-w[:,None])+new*w[:,None]; log('photo layers', int((w > .5).sum()))
# --- surfaces that changed class and are out of the camera's sight take the nearest colours of their new class
for cl in (2, 3):
    good, bad = np.where((k == cl) & (w > .8))[0], np.where(turned & (k == cl) & (w < .8))[0]
    if len(good) > 500 and len(bad): good = rng.choice(good, min(len(good), 150000), replace=False); _, i = cKDTree(P[good]).query(P[bad], k=3, workers=2); a = (1-w[bad])[:,None]*(safe[bad][:,None]); out[bad] = out[bad]*(1-a)+out[good][i].mean(1)*(.8 if cl == 2 else 1)*a
# --- neck: what the camera sees edge-on takes the tone of the skin next to it
for cl, r in (((1, .03),) if n == 'body' else ((1, .02),)):
    good = np.where((k == cl) & (w > .8) & (P[:,1] < 1.05))[0]; bad = np.where((k == cl) & (w < .8) & (P[:,1] < (1.06 if n == 'body' else 1.03)))[0]
    if len(good) > 500 and len(bad): good = rng.choice(good, min(len(good), 40000), replace=False); d, i = cKDTree(P[good]).query(P[bad], k=24, workers=2); tone = out[good][i].mean(1); a = ss(r*1.6, r, d[:,0])*(1-w[bad])*(safe[bad] if n == 'head' else 1)*(below[bad] if n == 'head' else 1); out[bad] = out[bad]*(1-a[:,None])+tone*a[:,None]
now = hsv(np.clip(out, 0, 255).astype('u1')); vivid = (now[:,0] < 19) & (now[:,1] > 152) & (now[:,2] > 105) & (abs(P[:,0]) < .07) & (P[:,1] > .95) & (P[:,1] < chin+.035) & (P[:,2] > -.07) & np.isin(k, (1,2)) & (w < .9) & (abs(P[:,0]) > .027) & (p[:,1] > chin_row+.03*iod) & (look(face, p)[:,0] < .02)
good, bad = np.where((k == 1) & (w > .8) & (P[:,1] < chin+.01))[0], np.where(vivid)[0]                      # generated orange along the sides of the neck
if len(good) > 500 and len(bad): good = rng.choice(good, min(len(good), 40000), replace=False); _, i = cKDTree(P[good]).query(P[bad], k=24, workers=2); out[bad] = out[good][i].mean(1)*.82; log('orange', len(bad))
if n == 'body':                                                                            # t-shirt band: one even cream tone where the photo does not reach
    q = np.where(k == 5)[0]; ref = np.median(clean[shrink(tee, 9)], 0); a = (1-w[q])[:,None]; out[q] = out[q]*(1-a)+(ref*np.clip(.86+.14*Nn[q,2], .7, 1)[:,None])*a
# --- crown: strands from the parting to the sides, then fanning out from the whorl
def noise(x, seed): g = np.random.default_rng(seed).random(4096); i = np.floor(x).astype(int); a = x-i; a = a*a*(3-2*a); return g[i % 4096]*(1-a)+g[(i+1) % 4096]*a
q = np.where((k == 2) & (P[:,1] > top-.13))[0]; X = P[q]; xp, zc, R0 = .010, -.055, .075; dx = X[:,0]-xp; side = np.sign(dx); ax = abs(dx); dz = X[:,2]-zc; front = dz >= 0; along = np.hypot(dx, np.minimum(dz, 0))
strand = np.where(front, side*(R0*np.pi/2+dz+.8*ax*np.clip(dz/.03, 0, 1)), R0*np.arctan2(dx, np.maximum(-dz, 1e-6)))
wob = (noise(along*38+side*9+40, 5)-.5)*.006+(noise(along*120+strand*60+80, 6)-.5)*.0016; s_ = strand+wob+4
val = sum(a*(noise(s_*fr+along*fr*.03+i*31, 11+i)-.5) for i, (fr, a) in enumerate(((90, .30), (380, .40), (1000, .75), (2300, .95), (4300, .7)))); val += .9*(noise(along*30+strand*45+50, 77)-.5)+.5*(noise(along*160+strand*900+90, 78)-.5); val = np.where(front, val, val*ss(.004, .03, along))
hp = (layers['hair'][1] < 1) & ~grow(skin, 25) & ~grow(hull > 0, 9); first = np.where(hp.any(1))[0][0]; ref_px = clean[hp & (rows < first+.75*iod)]; ref_px = ref_px[np.argsort(ref_px.sum(1))].astype('f4'); ref_px = cv2.blur(ref_px[:,None], (1, 2001))[:,0]; log('hair tones p5/50/95', *(ref_px[int(len(ref_px)*t)].round().tolist() for t in (.05,.5,.95)))
rank = np.empty(len(val)); rank[np.argsort(val)] = np.linspace(.14, .76, len(val)); col = ref_px[(rank*(len(ref_px)-1)).astype(int)]
zone = ss(top-.125, top-.075, X[:,1])*ss(-.060, -.005, X[:,2])*ss(-.55, -.05, Nn[q,2])*(1-w[q])*safe[q]; out[q] = out[q]*(1-zone[:,None])+col*zone[:,None]; log('crown', int((zone > .5).sum()))
if n == 'head':                                                                            # the face itself: exactly as it was
    inner = look(cv2.GaussianBlur(grow(hull, 5).astype('f4'), (0,0), 3), p)[:,0]*(P[:,2] > .02); hairy = (k == 2) & (cls[FI] == 2) & (look(grow(skin, 9).astype('f4'), p)[:,0] < .5) & (p[:,1] < brow_row); lock = np.where(hairy, 0, inner)[:,None]; out = out*(1-lock)+old*lock; same = np.abs(out-old).max(1)[lock[:,0] > .99]; log('face texels', len(same), 'changed', int((same > .5).sum()))
for arg in [x for x in sys.argv if x.startswith('probe=')]:                              # probe=x,y : which texels does the portrait see there
    g = np.array([float(v) for v in arg[6:].split(',')]); q = np.where((np.linalg.norm(p-g, axis=1) < 3) & (P[:,2] > -.08))[0]; q = q[np.argsort(-Y[q,2])][:400:25]; print(n, arg); [print('   z %.3f k%d was%d seen %.2f nv %.2f w %.2f safe %.2f' % (Y[i,2], k[i], cls[FI[i]], seen[i], nv[i], w[i], safe[i]), 'raw', raw.reshape(-1,3)[I[i]], 'old', old[i].astype(int), 'out', out[i].astype(int), 'y %.3f' % P[i,1]) for i in q]
if 'classes' in sys.argv: dbg = np.zeros_like(T); dbg.reshape(-1,3)[I] = np.array([[0,0,0],[255,170,120],[90,50,20],[220,30,60],[255,200,0],[240,240,240]], 'f4')[k]*(.35+.65*w[:,None]); Image.fromarray(dbg.astype('u1')).save(f'gen/{n}_classes.png', compress_level=1)
T.reshape(-1,3)[I] = out; Image.fromarray(np.clip(T, 0, 255).astype('u1')).save(f'gen/{n}_retouch.png', compress_level=1); log(n, 'saved')
