"""heal.py: clean up where the arms were welded on. Smooths the thigh under the fingers and repaints what was left with the wrong colour
(skin on the clothes, trousers on the palm). Reads gen/rig.npz, writes gen/rig_free.npz, gen/body_free.png, gen/body_normal_free.png, gen/caps_free.png."""
import numpy as np, time; from PIL import Image; from scipy.ndimage import gaussian_filter, gaussian_filter1d, binary_dilation; from scipy.ndimage import label; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; from scipy.spatial import cKDTree; Image.MAX_IMAGE_PIXELS = None
import armcut, rig; from rig import chord, phi, ss; t0 = time.time(); log = lambda *a: print('%5.1fs' % (time.time()-t0), *a, flush=True)
Z = dict(np.load('gen/rig.npz')); P0, F0 = armcut.body(); C = .088; YL = np.arange(.640, .85, .005); TH = np.radians(np.arange(-90, 121, 2.)); M = np.radians(11)
polar = lambda P, side: (np.arctan2(P[:,2], side*P[:,0]-C), np.hypot(P[:,2], side*P[:,0]-C))
def arc(y, side):                                                                        # the angles the hand covered; wider where the fingers were
    y = np.asarray(y); c = chord(y, side); a = np.arctan2(c[...,1], side*c[...,0]-C); k = 1-ss((y-.785)/.03); lo, hi = np.minimum(a[...,0], a[...,1])-M, np.maximum(a[...,0], a[...,1])+M; return lo*(1-k)+np.minimum(lo, -.18)*k, hi+.14*k
BOT, TOPZ = .672, .772
fit = {}
for side in (1, -1):                                                                     # the leg without fingers: a smooth outline fitted to what is free of them
    R = np.zeros((len(YL), len(TH)))
    for k, y in enumerate(YL):
        sg, _, _ = armcut.segments(P0, F0, y); q = np.stack([side*sg[...,0]-C, sg[...,1]], -1); d = np.stack([np.cos(TH), np.sin(TH)], 1); r = np.full(len(TH), np.nan)
        for i, u in enumerate(d):
            n = np.array([-u[1], u[0]]); s = q@n; h = s[:,0]*s[:,1] < 0; w = s[h,0]/(s[h,0]-s[h,1]); x = (q[h,0]*(1-w)[:,None]+q[h,1]*w[:,None])@u; x = x[x > .035]; r[i] = x.min() if len(x) else np.nan
        lo, hi = arc(y, side); free = np.isfinite(r) & ((TH < lo) | (TH > hi)) & (TH > lo-.75) & (TH < hi+.55); keep = free.copy()
        for _ in range(4): co = np.polyfit(TH[keep], r[keep], 4 if keep.sum() > 14 else 3); e = r-np.polyval(co, TH); keep = free & (np.abs(e) < max(2*np.std(e[keep]), .0012))
        R[k] = np.polyval(co, TH)
    fit[side] = gaussian_filter1d(R, 2, axis=0)
def smooth_r(side, y, th): fy = np.clip((y-YL[0])/.005, 0, len(YL)-1.001); ft = np.clip((th-TH[0])/np.radians(2), 0, len(TH)-1.001); i, j = fy.astype(int), ft.astype(int); a, b = fy-i, ft-j; g = fit[side]; return (g[i,j]*(1-b)+g[i,j+1]*b)*(1-a)+(g[i+1,j]*(1-b)+g[i+1,j+1]*b)*a
moved = {}
for n in ('body', 'caps'):
    P = Z[n+'_P']; N = Z[n+'_N']; part = Z[n+'_part']; m = np.zeros(len(P), bool)
    for side in (1, -1):
        q = np.where((part == 0) & (P[:,0]*side > .02) & (P[:,1] > .65) & (P[:,1] < .835))[0]; th, r = polar(P[q], side); lo, hi = arc(P[q,1], side); g = smooth_r(side, P[q,1], th)
        w = ss((P[q,1]-.650)/.02)*(1-ss((P[q,1]-.795)/.04)); w = w if n == 'caps' else w*ss((th-lo+.12)/.12)*ss((hi+.12-th)/.12); ok = (w > 0) & (np.abs(r-g) < .05); q, th, r, g, w = (v[ok] for v in (q, th, r, g, w)); nr = r+(g-r)*w
        P[q,0] = side*(C+nr*np.cos(th)); P[q,2] = nr*np.sin(th); out = np.stack([side*np.cos(th), 0*th, np.sin(th)], 1); N[q] = N[q]*(1-w)[:,None]+out*w[:,None]; N[q] /= np.linalg.norm(N[q], axis=1, keepdims=True); m[q[w > .5]] = True; print(n, side, 'vértices alisados', len(q), 'desvio máx. (mm)', round(float(np.abs((g-r)*w).max()*1000),1))
    moved[n] = m
q = (Z['caps_part'] == 0) & (Z['caps_P'][:,1] < .84); k = 1-ss((Z['caps_P'][q,1]-.80)/.04); sd = np.sign(Z['caps_P'][q,0]); v = np.stack([sd*(sd*Z['caps_P'][q,0]-C), 0*k, Z['caps_P'][q,2]], 1); v /= np.linalg.norm(v, axis=1, keepdims=True); Z['caps_N'][q] = Z['caps_N'][q]*(1-k)[:,None]+v*k[:,None]
# the skin of the thigh under the hand is replaced by a clean patch with the curve of the leg
P, F, part = Z['body_P'], Z['body_F'], Z['body_part']; gone = np.zeros(len(F), bool); fp = part[F[:,0]]; nr, nc = 48, 26; patch = {}
CF = Z['caps_F']; low = (Z['caps_part'][CF[:,0]] == 0) & (Z['caps_P'][CF,1].min(1) < TOPZ); CF = CF[~low]; CU = Z['caps_U']*[.8,1]
for si, side in enumerate((1, -1)):
    c = P[F].mean(1); q = np.where((fp == 0) & (c[:,0]*side > .05) & (c[:,1] > BOT) & (c[:,1] < TOPZ))[0]; th, rr = polar(c[q], side); lo, hi = arc(c[q,1], side); gone[q[(th > lo+.03) & (th < hi-.03)]] = True
    y = np.linspace(BOT-.024, .790, nr); lo, hi = arc(y, side); t = np.linspace(-.09, 1.09, nc); th = lo[:,None]+(hi-lo)[:,None]*t; yy = np.repeat(y[:,None], nc, 1); edge = np.minimum(ss(np.minimum(t, 1-t)/.08)[None], ss((y-BOT)/.010)[:,None]); rad = smooth_r(side, yy, th)-.0009*(1-edge)-.0035*ss((yy-.772)/.018)
    Q = np.stack([side*(C+rad*np.cos(th)), yy, rad*np.sin(th)], -1); n = np.stack([side*np.cos(th), 0*th, np.sin(th)], -1)
    b0 = len(Z['caps_P']); i, j = np.meshgrid(np.arange(nr-1), np.arange(nc-1), indexing='ij'); v = (b0+i*nc+j).ravel(); f = np.r_[np.stack([v, v+1, v+nc], 1), np.stack([v+1, v+nc+1, v+nc], 1)]; Q2 = Q.reshape(-1,3); Z['caps_P'] = np.vstack([Z['caps_P'], Q2])
    g = np.cross(Z['caps_P'][f[0,1]]-Z['caps_P'][f[0,0]], Z['caps_P'][f[0,2]]-Z['caps_P'][f[0,0]])@n.reshape(-1,3)[0]; f = f if g > 0 else f[:,::-1]; Z['caps_N'] = np.vstack([Z['caps_N'], n.reshape(-1,3)]); Z['caps_part'] = np.r_[Z['caps_part'], np.zeros(len(Q2), int)]; Z['caps_W'] = np.vstack([Z['caps_W'], rig.weights(Q2, np.zeros(len(Q2), int), np.zeros(len(Q2), bool))])
    CU = np.vstack([CU, np.stack([np.repeat((.803+.194*(np.arange(nc)/(nc-1)))[None], nr, 0), np.repeat((si*.5+.004+.492*np.arange(nr)/(nr-1))[:,None], nc, 1)], -1).reshape(-1,2)]); patch[side] = f; CF = np.vstack([CF, f])
# a narrow lip behind both edges of every closing strip, so that no light shows through the seam
gr, gc = 135, 15; base = 0
for side in (1, -1):
    y = np.linspace(0, 1023, gr).round()/1023*(.70-rig.TOP)+rig.TOP; ch = chord(y, side); d = ch[:,1]-ch[:,0]; d /= np.linalg.norm(d, axis=1, keepdims=True); nn = np.stack([d[:,1], -d[:,0]], 1); nn *= np.sign(nn[:,:1]*side)
    for into in (1, -1):                                                                 # arm, then torso
        for col, back in ((0, 1), (gc-1, -1)):
            e = base+np.arange(gr)*gc+col; Q = Z['caps_P'][e].copy(); Q[:,[0,2]] += nn*into*.006+d*back*.0025; b0 = len(Z['caps_P']); rows = np.arange(gr-1)
            used = np.isin(e[rows], CF.ravel()) & np.isin(e[rows+1], CF.ravel()); k = rows[used]; f = np.r_[np.stack([e[k], e[k+1], b0+k], 1), np.stack([e[k+1], b0+k+1, b0+k], 1)]; CF = np.vstack([CF, f]); CU = np.vstack([CU, CU[e]])
            for key, v in (('caps_P', Q), ('caps_N', Z['caps_N'][e]), ('caps_W', Z['caps_W'][e])): Z[key] = np.vstack([Z[key], v])
            Z['caps_part'] = np.r_[Z['caps_part'], Z['caps_part'][e]]
        base += gr*gc
Z['caps_F'], Z['caps_U'], Z['body_F'] = CF, CU, F[~gone]; log('remendo: retiradas', int(gone.sum()), 'faces da coxa')
# --- colours --------------------------------------------------------------------------------------------
body = np.asarray(Image.open('gen/body_hair.png').convert('RGB')).copy(); caps = np.zeros((1024,1280,3),'u1')+200; caps[:,:1024] = np.asarray(Image.open('gen/caps.png').convert('RGB')); nm = Image.open('gen/body_normal_hair.png').convert('RGB'); S = body.shape[0]
def texels(P, U, F, w, h, reach=.35):                                                               # every texel of these triangles with its place in space
    X, Y, Q = [], [], []
    for t in F:
        u = U[t]*[w, h]-.5; x0, y0 = np.floor(u.min(0)).astype(int); x1, y1 = np.ceil(u.max(0)).astype(int); gx, gy = np.meshgrid(np.arange(x0, x1+1), np.arange(y0, y1+1)); a, b, c = u; D = (b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(D) < 1e-9: continue
        l0 = ((b[1]-c[1])*(gx-c[0])+(c[0]-b[0])*(gy-c[1]))/D; l1 = ((c[1]-a[1])*(gx-c[0])+(a[0]-c[0])*(gy-c[1]))/D; l2 = 1-l0-l1; k = np.minimum(np.minimum(l0, l1), l2) > -reach
        X.append(gx[k]); Y.append(gy[k]); Q.append(np.stack([l0[k], l1[k], l2[k]], 1)@P[t])
    return np.concatenate(X).clip(0, w-1), np.concatenate(Y).clip(0, h-1), np.concatenate(Q)
def kinds(c): c = c.astype('f4')+1; r, g, b = c.T; skin = (r > 1.13*g) & (g > 1.10*b) & (g > .42*r) & (r > 30); white = (c.min(1) > 128) & (c.max(1) < 1.22*c.min(1)); return skin, white
paint = np.zeros((S, S), bool); jobs = []
# both sides of the cut are neighbours in the texture: draw their edges a few texels back, so that neither shows the colour of the other
UV, P_, F_, pt = Z['body_U'], Z['body_P'], Z['body_F'], Z['body_part']; edge = np.zeros(len(P_), bool)
for side in (1, -1): edge |= (np.abs(phi(P_, side)) < 2e-5) & (P_[:,0]*side > .05) & (P_[:,1] < rig.TOP-1e-6) & (P_[:,1] > rig.LOW+1e-6)
acc, cnt = np.zeros_like(UV), np.zeros(len(UV))
for i in range(3):
    for j in range(3): k = edge[F_[:,i]] & ~edge[F_[:,j]]; np.add.at(acc, F_[k,i], UV[F_[k,j]]); np.add.at(cnt, F_[k,i], 1)
q = np.where(edge & (cnt > 0))[0]; v = acc[q]/cnt[q][:,None]-UV[q]; l = np.linalg.norm(v, axis=1, keepdims=True); UV[q] += v/np.maximum(l, 1e-9)*np.minimum(4/S, l*.45); print('orla do corte recuada em', len(q), 'vértices')
P, U, F, part = Z['body_P'], Z['body_U']%1, Z['body_F'], Z['body_part']; cen = P[F].mean(1); fp = part[F[:,0]]
CP, CU, CF, cpart = Z['caps_P'], Z['caps_U'], Z['caps_F'], Z['caps_part']; ccen = CP[CF].mean(1); cfp = cpart[CF[:,0]]; own = np.zeros((S, S), 'u1')                                          # which side each texel belongs to
for who, k in ((1, fp == 0), (2, fp != 0)): t = texels(P, U, F[k & (np.abs(cen[:,0]) > .05) & (cen[:,1] < rig.TOP+.01) & (cen[:,1] > .65) & (np.minimum(np.abs(phi(cen, 1)), np.abs(phi(cen, -1))) < .03)], S, S, 0); own[t[1], t[0]] = who
for side in (1, -1):
    f = phi(cen, side); y = cen[:,1]; sidex = cen[:,0]*side > .05; cy = ccen[:,1]; cs = ccen[:,0]*side > 0
    # the arm below the cuff is skin: what is white or plaid there came from the clothes
    a = texels(P, U, F[(fp == side) & (y < .95) & (y > .69)], S, S); b = texels(CP, CU, CF[(cfp == side) & cs & (cy < .965)], 1280, 1024); ca, cb = body[a[1],a[0]], caps[b[1],b[0]]; sa, sb = kinds(ca)[0], kinds(cb)[0]
    light = lambda c: c.astype(int).sum(1) > 235; good = sa & light(ca) & ((ca.max(1) > 1.75*ca.min(1).astype('f4')) & (ca.astype(int).sum(1) > 300)) & (phi(a[2], side) > .007); grey = (lambda v: v.max(1) < 1.7*v.min(1))(ca.astype('f4')+1); bad = (own[a[1],a[0]] != 1) & ((~sa | ~light(ca)) & (phi(a[2], side) < .016)) | (grey & (a[2][:,1] < .84) & (phi(a[2], side) < .040)); badb = np.ones(len(sb), bool); jobs.append(('braço', a, ca, good, bad, b, badb))
    # below the hem everything the hand touched becomes trousers; above it, skin and the shadow of the arm become shirt
    a = texels(P, U, F[(fp == 0) & sidex & (f > -.075) & (y < 1.0) & (y > .655)], S, S); b = texels(CP, CU, CF[(cfp == 0) & cs & (cy < 1.0)], 1280, 1024); ca, cb = body[a[1],a[0]], caps[b[1],b[0]]; th, _ = polar(a[2], side); lo, hi = arc(a[2][:,1], side); ya, yb = a[2][:,1], b[2][:,1]
    cloth = lambda c: (lambda v: (v.min(1) > 176) & (v.max(1) < 1.13*v.min(1)))(c.astype('f4')); pale = lambda c: (lambda v: (v.min(1) > 95) & (v.max(1) < 1.6*v.min(1)))(c.astype('f4')); brown = lambda c: (lambda r, g, b: (r > 1.18*g) & (b < 1.12*g) & (r < 130))(*c.astype('f4').T+1)
    inside = (th > lo-.10) & (th < hi+.10) & (ya < TOPZ+.004); ska, skb = kinds(ca)[0], kinds(cb)[0]; near = np.abs(phi(a[2], side)) < .022; clean = ~ska & ~brown(ca) & (ca.max(1) > 26); soft = pale(ca) & ~cloth(ca); isp = (b[0] > 1022)
    bright = ca.min(1) > np.quantile(ca[cloth(ca) & (ya < .75) & ~inside].min(1), .35); jobs.append(('calças', a, ca, cloth(ca) & bright & (ya < .76) & ~inside, inside & (ya < TOPZ+.004) & (own[a[1],a[0]] != 2), b, isp)); rosy = lambda c: pale(c) & ~cloth(c) & (c[:,0] > 1.04*c[:,2].astype('f4'))
    jobs.append(('camisa', a, ca, clean & ~(rosy(ca) & (ya < .84)) & (ya > .775) & (np.abs(phi(a[2], side)) > .004), ~inside & (own[a[1],a[0]] != 2) & (ska | (near & ~clean) | (near & rosy(ca) & (ya < .84))), b, ~isp & (skb | (rosy(cb) & (yb < .835)) | brown(cb) | (cb.max(1) <= 26))))
for name, a, ca, good, bad, b, badb in jobs:
    g = np.where(good)[0]; rng = np.random.default_rng(1); g = rng.choice(g, min(9000 if name != 'camisa' else 60000, len(g)), replace=False); tree = cKDTree(a[2][g]*[1,1.6,1]); col = ca[g].astype('f4')
    for q, img, sel in ((a, body, bad), (b, caps, badb)):
        pts = q[2][sel]*[1,1.6,1]; d, i = tree.query(pts, k=96 if name != 'camisa' else 24, workers=2); w = 1/(d+(.012 if name != 'camisa' else .0025))**2; img[q[1][sel], q[0][sel]] = ((col[i]*w[...,None]).sum(1)/w.sum(1)[:,None]).clip(0,255)
        if img is body: paint[q[1][sel], q[0][sel]] = True
    log(name, 'texels repintados', int(bad.sum()), 'no corpo,', int(badb.sum()), 'nas faces novas')
z = np.zeros((S, S), bool); X = texels(P, U, F[moved['body'][F].any(1)], S, S); z[X[1], X[0]] = True; z |= paint; k = np.asarray(Image.fromarray((z*255).astype('u1')).resize(nm.size, Image.BILINEAR)).astype('f4')[...,None]/255; nn = np.asarray(nm).astype('f4'); nn = nn*(1-k)+np.array([128,128,255.])*k
# --- around the neck -------------------------------------------------------------------------------------
# loose shreds of the portrait mesh that lie over the neckline and the collar go
P, F = Z['head_P'], Z['head_F']; w = np.unique(np.round(P/2e-5).astype('i8'), axis=0, return_inverse=True)[1].ravel()[F]; E = np.concatenate([w[:,[0,1]], w[:,[1,2]], w[:,[2,0]]]); lab = connected_components(coo_matrix((np.ones(len(E)), (E[:,0], E[:,1])), (w.max()+1,)*2), directed=False)[1][w[:,0]]
area = np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]], P[F[:,2]]-P[F[:,0]]), axis=1)/2; loose = (lab != np.bincount(lab, area).argmax()) & (P[F][:,:,1].min(1) < 1.42); Z['head_F'] = F[~loose]; log('fragmentos retirados', int(loose.sum()), 'faces, %.1f cm2' % (area[loose].sum()*1e4))
# slits in the neckline: seen from the front and a little above, places where nothing lies near the surface around them
SL = .35; gx, gy = np.arange(-.034, .0341, .001), np.arange(1.300, 1.345, .0005); front = np.full((len(gx), len(gy)), -1.)
for n in ('head', 'body'):
    T = Z[n+'_P'][Z[n+'_F']]; T = T[(T[:,:,1].max(1) > 1.29) & (T[:,:,1].min(1) < 1.37) & (np.abs(T[:,:,0]).min(1) < .04) & (T[:,:,2].max(1) > -.15)].copy(); T[:,:,1] -= SL*T[:,:,2]
    for a, b, c in T:
        i0, i1 = np.searchsorted(gx, [min(a[0],b[0],c[0]), max(a[0],b[0],c[0])]); j0, j1 = np.searchsorted(gy, [min(a[1],b[1],c[1]), max(a[1],b[1],c[1])]); D = (b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if i0 == i1 or j0 == j1 or abs(D) < 1e-12: continue
        X, Y = np.meshgrid(gx[i0:i1], gy[j0:j1], indexing='ij'); l0 = ((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/D; l1 = ((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/D; k = np.minimum(np.minimum(l0, l1), 1-l0-l1) >= -1e-6; z = l0*a[2]+l1*b[2]+(1-l0-l1)*c[2]; front[i0:i1,j0:j1] = np.where(k, np.maximum(front[i0:i1,j0:j1], z), front[i0:i1,j0:j1])
hole = front < .012; lab, k = label(hole); edge_ = np.unique(np.r_[lab[0], lab[-1], lab[:,0], lab[:,-1]]); hole = hole & ~np.isin(lab, edge_) & np.isin(lab, [i for i in range(1, k+1) if (lab == i).sum() > 3]); log('buracos', [(int((lab == i).sum()), *np.argwhere(lab == i).mean(0).round(1)) for i in range(1, k+1)][:12]); big = binary_dilation(hole, iterations=2); ok = (front > .012); d, i = cKDTree(np.argwhere(ok)*[1,.5]).query(np.argwhere(hole | True)*[1,.5], k=10); fill = np.percentile(front[ok][i], 10, axis=1).reshape(front.shape); fill = np.where(big, np.minimum(fill, np.where(ok, front, 9)), fill); q = np.argwhere(big[:-1,:-1] | big[1:,:-1] | big[:-1,1:] | big[1:,1:])
if len(q):
    bp = Z['body_P']; bc = body[(Z['body_U'][:,1]%1*S).astype(int).clip(0, S-1), (Z['body_U'][:,0]%1*S).astype(int).clip(0, S-1)].astype(int); c = np.where((np.abs(bp[:,0]) < .03) & (np.abs(bp[:,1]-1.326) < .008) & (bp[:,2] > .03) & (bc.min(1) > 185))[0]; c = c[np.argsort(bc[c].sum(1))[len(c)//2]]; nx, ny = front.shape; ids = (q[:,:1]*ny+q[:,1:])+np.array([[0, ny, ny+1, 1]]); u, inv = np.unique(ids, return_inverse=True); inv = inv.reshape(ids.shape); b0 = len(bp); zf = fill.ravel()[u]-.0012; V = np.stack([gx[u//ny], gy[u % ny]+SL*zf, zf], 1)
    f = b0+np.r_[inv[:,[0,1,2]], inv[:,[0,2,3]]]; Z['body_P'] = np.vstack([bp, V.astype(bp.dtype)]); Z['body_N'] = np.vstack([Z['body_N'], np.repeat(Z['body_N'][c][None], len(V), 0)]); Z['body_U'] = np.vstack([Z['body_U'], np.repeat(Z['body_U'][c][None], len(V), 0)]); Z['body_W'] = np.vstack([Z['body_W'], np.repeat(Z['body_W'][c][None], len(V), 0)]); Z['body_part'] = np.r_[Z['body_part'], np.repeat(Z['body_part'][c], len(V))]; Z['body_F'] = np.vstack([Z['body_F'], f.astype(Z['body_F'].dtype)]); log('decote: fendas', int(hole.sum()), 'pontos, x', gx[np.argwhere(hole)[:,0]].min().round(3), gx[np.argwhere(hole)[:,0]].max().round(3), 'cor', bc[c])
Image.fromarray(nn.astype('u1')).save('gen/body_normal_free.png', compress_level=1); Image.fromarray(body).save('gen/body_free.png', compress_level=1); Image.fromarray(caps).save('gen/caps_free.png'); np.savez('gen/rig_free.npz', **Z); log('pronto')
