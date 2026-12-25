"""Merge head + body, correct the face to the photo landmarks, bake the photo into both atlases."""
import sys, numpy as np, cv2, time; from PIL import Image; from scipy.spatial import cKDTree; from scipy.interpolate import RBFInterpolator
Image.MAX_IMAGE_PIXELS = None; t0 = time.time(); log = lambda *a: print('%5.1fs' % (time.time()-t0), *a, flush=True)
A = np.load('align.npz'); s, R, t, cam, Q, N, Hd = A['s'], A['R'], A['t'], A['cam'], A['Q'], int(A['N']), A['Hd']; rot, _ = cv2.Rodrigues(cam[:3]); f = cam[6]*1000
photo = cv2.cvtColor(cv2.imread('views/head_full.png'), cv2.COLOR_BGR2RGB); skin = cv2.imread('gen/mask_skin.png', 0)
# the earrings exist in 3D: take them out of the photo so they are not painted a second time next to the real ones
ph_ = cv2.cvtColor(photo, cv2.COLOR_RGB2HSV).astype(int); iod = np.linalg.norm(Q[473]-Q[468]); ear = np.zeros(photo.shape[:2], 'u1')
for l_, sx in ((234, -1), (454, 1)): cv2.circle(ear, (int(Q[l_,0]), int(Q[152,1]-.92*iod)), int(.10*iod), 1, -1)
pearl = cv2.dilate(((ear > 0) & (ph_[...,1] < 60) & (ph_[...,2] > 105)).astype('u1'), np.ones((13,13))); photo = cv2.inpaint(photo, pearl, 7, cv2.INPAINT_TELEA); cv2.imwrite('gen/ears_vis.png', cv2.cvtColor(photo, cv2.COLOR_RGB2BGR))
bg = cv2.imread('gen/mask_bg.png', 0)
def view(X): return X@rot.T+np.array([cam[3], cam[4], -cam[5]])                  # head space -> camera space
def pix(Y): return np.c_[N/2+f*Y[:,0]/-Y[:,2], N/2-f*Y[:,1]/-Y[:,2]]
def look(im, p):                                                                  # bilinear sampling, edge clamped
    im = im.reshape(im.shape[0], im.shape[1], -1); H_, W_ = im.shape[:2]; x = np.clip(p[:,0], 0, W_-1.001).astype('f4'); y = np.clip(p[:,1], 0, H_-1.001).astype('f4')
    i, j = x.astype(int), y.astype(int); a, b_ = (x-i)[:,None], (y-j)[:,None]
    return (im[j,i]*(1-a)+im[j,i+1]*a)*(1-b_)+(im[j+1,i]*(1-a)+im[j+1,i+1]*a)*b_
to_head = lambda X: (X-t)@R/s
# --- head: move every vertex sideways so that the landmarks land exactly on the photo
h = dict(np.load('gen/head.npz')); Y = view(h['P']); L = view(Hd[:468]); d = Q[:468]-pix(L); good = np.linalg.norm(d, axis=1) < 25
c = Q[:468].mean(0); ring = np.array([c+800*np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2*np.pi, 24, endpoint=False)])
rbf = RBFInterpolator(np.r_[pix(L)[good], ring], np.r_[d[good], np.zeros((24,2))], smoothing=3.0, kernel='thin_plate_spline', neighbors=None)
g = np.stack(np.meshgrid(np.linspace(0,N,97), np.linspace(0,N,97)), -1); G = rbf(g.reshape(-1,2)).reshape(97,97,2).astype('f4')
def shift(p): return look(G, p/N*96)
def correct(Y): D = shift(pix(Y)); Y = Y.copy(); Y[:,0] += D[:,0]*-Y[:,2]/f; Y[:,1] -= D[:,1]*-Y[:,2]/f; return Y
e = np.linalg.norm(pix(correct(L))-Q[:468], axis=1); log('landmark error after correction: median %.2f px, p95 %.2f px' % (np.median(e), np.percentile(e,95)))
Yh = correct(Y); h['P'] = ((Yh-np.array([cam[3],cam[4],-cam[5]]))@rot*s@R.T+t).astype('f4'); h['N'] = (h['N']@R.T).astype('f4')
b = dict(np.load('gen/body.npz')); lm = (s*Hd@R.T+t); chin = lm[152,1]
tex = {n: np.array(Image.open(f'gen/{n}_color.png')) for n in ('head','body')}; log('loaded')
def fcol(m, T): u = m['UV'][m['F']].mean(1); k = T.shape[0]; return T[np.clip((u[:,1]*k).astype(int),0,k-1), np.clip((u[:,0]*k).astype(int),0,k-1)]
def hsv_of(c): return cv2.cvtColor(c.reshape(-1,1,3).astype('u1'), cv2.COLOR_RGB2HSV).reshape(-1,3).astype(int)
def is_skin(c): q = hsv_of(c); return (q[:,0] < 18) & (q[:,1] > 65) & (q[:,1] < 170) & (q[:,2] > 120)
def is_brown(c): q = hsv_of(c); return (q[:,0] > 3) & (q[:,0] < 27) & (q[:,1] < 190) & (q[:,1] > 25) & (q[:,2] < 175)
def vote(P, lab, k=31): _, i = cKDTree(P).query(P, k=k, workers=2); return lab[i].mean(1) > .5
only = sys.argv[1]; hc, bc = h['P'][h['F']].mean(1), b['P'][b['F']].mean(1); hcol, bcol = fcol(h, tex['head']), fcol(b, tex['body']); hs, bs = is_skin(hcol), is_skin(bcol)
# --- choose the pieces
neckbox = (abs(hc[:,0]) < .056) & (hc[:,2] > -.03) & (hc[:,1] > .958)
keep_h = (hc[:,2] > -.012) & ((hc[:,1] > chin-.012) | (neckbox & (hs | is_brown(hcol)))) & (abs(hc[:,0]) < .085)
ph = pix(view(to_head(hc))); shirt = look(((ph_[...,1] < 75) & (ph_[...,2] > 165)).astype('f4'), ph)[:,0] > .5; keep_h &= ~(shirt & (hc[:,1] < .985) & (abs(hc[:,0]) < .05))   # the t-shirt covers the neck here
q_ = hsv_of(hcol); stud = (q_[:,1] < 60) & (q_[:,2] > 140) & (abs(hc[:,0]) > .042) & (hc[:,1] > chin+.01) & (hc[:,1] < chin+.06)
tree = cKDTree(hc[keep_h & hs][::3]); up = bc[:,1] > .95; dist = np.full(len(bc), 9.); dist[up], _ = tree.query(bc[up], distance_upper_bound=.03, workers=2)
pb = pix(view(to_head(bc))); on_skin = np.zeros(len(bc), bool); on_skin[up] = look(cv2.erode(skin, np.ones((7,7))), pb[up])[:,0] > 127
drop = up & (((dist < .0065) & (bc[:,1] > chin-.006) & (bc[:,2] > -.01)) | (on_skin & (bc[:,2] > .012) & (bc[:,1] > chin-.012)) | (bs & (dist < .015) & (bc[:,1] > chin-.012)))
bskin = bs & (dist < .03) & (abs(bc[:,0]) < .075); neck = up & (bskin | (is_brown(bcol) & (dist < .008))) & ~drop & (bc[:,1] > .955)
vn = np.unique(b['F'][neck]); b['P'][vn] -= b['N'][vn]*.0035
zone = (bc[:,1] > .86) & ~neck & (dist > .004); bh = np.zeros(len(bc), bool); bh[zone] = vote(bc[zone], is_brown(bcol[zone])); arms = bs & (bc[:,1] < .82) & (abs(bc[:,0]) > .095)
log('faces kept: head %d, body %d (removed %d)' % (keep_h.sum(), (~drop).sum(), drop.sum())); h['F'], b['F'] = h['F'][keep_h], b['F'][~drop]; hs, stud = hs[keep_h], stud[keep_h]; bneck, bh, arms = neck[~drop], bh[~drop], arms[~drop]
def sample(m, fid, dens, seed):
    a, b_, c_ = (m['P'][m['F'][fid,i]] for i in range(3)); ar = np.linalg.norm(np.cross(b_-a, c_-a), axis=1)/2; k = np.ceil(ar*dens**2).astype(int)+1; q = np.repeat(np.arange(len(fid)), k)
    r = np.random.default_rng(seed).random((len(q),2)).astype('f4'); o = r.sum(1) > 1; r[o] = 1-r[o]; w = np.c_[1-r.sum(1), r]; F = m['F'][fid][q]; I = lambda V: np.einsum('ij,ijk->ik', w, V[F]); return fid[q], I(m['P']), I(m['N']), I(m['UV'])
cam_pos = (-np.array([cam[3],cam[4],-cam[5]])@rot)*s@R.T+t; D = N//4; Zb = np.full(D*D, -99., 'f4')
def facing(m): c = m['P'][m['F']].mean(1); return np.where(((m['N'][m['F']].mean(1)*(cam_pos-c)).sum(1) > 0) & (c[:,1] > .90) & (c[:,2] > -.05))[0]
def key_of(p): ij = np.clip((p/4).astype(int), 0, D-1); return ij[:,1]*D+ij[:,0]
for m in (h, b):
    _, P, _, _ = sample(m, facing(m), 1500, 2); Yc = view(to_head(P)); np.maximum.at(Zb, key_of(pix(Yc)), Yc[:,2].astype('f4'))
Zb = cv2.erode(cv2.dilate(Zb.reshape(D,D), np.ones((3,3))), np.ones((3,3))).ravel(); ss = lambda a, b_, x: (lambda k: k*k*(3-2*k))(np.clip((x-a)/(b_-a), 0, 1))
q = cv2.cvtColor(photo, cv2.COLOR_RGB2HSV).astype(int); H_, S_, V_ = q[...,0], q[...,1], q[...,2]; grey = (S_ < 45) & (V_ > 135); wide = lambda x, k: cv2.dilate(x.astype('u1'), np.ones((k,k))) > 0
gap = wide(cv2.morphologyEx(grey.astype('u1'), cv2.MORPH_OPEN, np.ones((3,3))), 9) & (np.arange(N)[:,None] < Q[152,1]+330)
red = wide((H_ > 168) & (S_ > 110) & (V_ > 90), 9); hairpix = (((H_ < 27) & (S_ < 165)) | (V_ < 62)) & ~gap & ~wide(bg > 0, 15) & ~wide(skin > 0, 5) & ~(red & (np.arange(N)[:,None] > Q[152,1]+150))
rows = np.arange(N)[:,None]; hairpix = np.where(rows < Q[9,1]+40, ~wide(bg > 0, 11) & ~wide(skin > 0, 5), hairpix)          # above the brows everything that is not skin or backdrop is hair
soft = lambda x, sg: cv2.GaussianBlur((x*255).astype('u1'), (0,0), sg).astype('f4')/255
hairm, bgok, skinm = soft(hairpix, 2.5), 1-soft(wide(bg > 0, 13), 3), soft(skin > 127, 2); browny = cv2.morphologyEx(((H_ > 5) & (H_ < 27) & (S_ < 165) & (V_ < 190)).astype('u1'), cv2.MORPH_OPEN, np.ones((13,13))) > 0
clothm = soft((~wide(bg > 0, 13)) & ~wide(skin > 0, 9) & ~browny, 3)
hair_or_cloth = np.maximum(hairm, clothm)*np.clip((rows-Q[152,1]-40)/40, 0, 1); hairm = np.maximum(hairm, hair_or_cloth); clothm = np.maximum(clothm, hair_or_cloth)   # below the chin trust the photo
n = only; m = h if n == 'head' else b; T = tex[n]; K = T.shape[0]; C = m['P'][m['F']].mean(1); fc = fcol(m, T)
cls = np.where(hs, 1, 2) if n == 'head' else np.where(bneck, 1, np.where(bh, 2, np.where(arms, 4, 3)))
q, P, Nn, U = sample(m, facing(m), 6962*1.15 if n == 'head' else 3184*1.5, 1); Yc = view(to_head(P)); p = pix(Yc); log('samples', len(q)); k = cls[q]
V = cam_pos-P; V /= np.linalg.norm(V, axis=1, keepdims=True); Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)+1e-9; nv = (Nn*V).sum(1); col = look(photo, p).astype('f4')
w = (Yc[:,2] > Zb[key_of(p)]-.05)*look(bgok, p)[:,0]*np.clip((N-20-p[:,1])/110, 0, 1)*(np.minimum(p[:,0], N-p[:,0]) > 12)
w *= np.select([k == 1, k == 2, k == 3], [ss(.10,.40,nv)*np.maximum(look(skinm, p)[:,0], n == 'head'), ss(.12,.5,nv)*(np.maximum(look(hairm, p)[:,0], look(skinm, p)[:,0]) if n == 'head' else look(hairm, p)[:,0]), ss(.15,.5,nv)*look(clothm, p)[:,0]], 0)
if n == 'head': w[stud[q]] = 0
ix = np.clip((U[:,1]*K).astype(int),0,K-1)*K+np.clip((U[:,0]*K).astype(int),0,K-1); old = T.reshape(-1,3)[ix].astype('f4')
# --- local tone match: colour ratio photo / generated, spread over the surface to the parts the photo does not see
gain = np.ones((len(C),3), 'f4'); rng = np.random.default_rng(3)
for cl in (1, 2):
    s_ = np.where((k == cl) & (w > .7))[0]
    if len(s_) < 2000: continue
    s_ = rng.choice(s_, min(len(s_), 60000), replace=False); base = np.clip(np.median(col[s_],0)/np.median(old[s_],0), .6, 1.8); tr = cKDTree(P[s_]); seeds = s_[:4000]; _, i = tr.query(P[seeds], k=60, workers=2)
    ratio = np.clip(col[s_][i].mean(1)/np.maximum(old[s_][i].mean(1), 8), .6, 1.8); 
    if cl == 2: ratio = ratio.mean(1, keepdims=True)*base/base.mean()                      # hair: follow brightness only, one hue
    g_ = np.where(cls == cl)[0]; dd, i = cKDTree(P[seeds]).query(C[g_], k=10, workers=2); wt = 1/(dd+.002); loc = (ratio[i]*wt[...,None]).sum(1)/wt.sum(1)[:,None]
    far = ss(.012, .05, dd[:,0])[:,None]*(1 if cl == 2 else .5); gain[g_] = loc*(1-far)+base*far; log('class', cl, 'gain', np.round(base,2))
if n == 'body': gain[cls == 4] = [1.12, 1.12, 1.12]
Gm = np.ones((K//4, K//4, 3), 'f4'); uv = np.round(m['UV'][m['F']]*K/4).astype(np.int32)
for f_ in np.where(np.abs(gain-1).max(1) > .01)[0]: cv2.fillConvexPoly(Gm, uv[f_], gain[f_].tolist())
Tf = T.astype('f4')*cv2.resize(cv2.blur(Gm, (3,3)), (K,K), interpolation=cv2.INTER_LINEAR); log('gain map')
ws = np.bincount(ix, w, K*K).astype('f4').reshape(K,K); cnt = np.bincount(ix, minlength=K*K).astype('f4').reshape(K,K); acc = np.stack([np.bincount(ix, w*col[:,i], K*K) for i in range(3)], 1).astype('f4').reshape(K,K,3)
for r in (3, 5, 9):
    b1, b2, b3 = (cv2.blur(x, (r,r)) for x in (ws, cnt, acc)); e_ = cnt < 1e-6; ws[e_], cnt[e_], acc[e_] = b1[e_], b2[e_], b3[e_]
al = np.where(cnt > 1e-6, ws/np.maximum(cnt,1e-6), 0)[...,None]; out = np.clip(Tf*(1-al)+acc/np.maximum(ws,1e-6)[...,None]*al, 0, 255).astype('u1')
Image.fromarray(out).save(f'gen/{n}_final.png', compress_level=1); np.savez(f'gen/{n}_cut.npz', P=m['P'], N=m['N'], UV=m['UV'], F=m['F'], cls=cls)
if n == 'head': np.savez('gen/photocam.npz', rot=rot, tr=np.array([cam[3],cam[4],-cam[5]]), f=f, N=N, s=s, R=R, t=t)
log(n, 'baked, texels from photo: %d' % (al > .5).sum())
