"""rig.py: free the arms of the scan (cut, close and texture both sides) and bind everything to a skeleton. Writes gen/rig.npz and gen/caps.png."""
import numpy as np, time; from PIL import Image; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; from scipy.ndimage import gaussian_filter; Image.MAX_IMAGE_PIXELS = None
import armcut; from armcut import K, TOP; t0 = time.time(); log = lambda *a: print('%5.1fs' % (time.time()-t0), *a, flush=True)
A = np.load('gen/armcut.npz'); Y0, CH = A['y'], {-1: A['right'], 1: A['left']}; LOW = .697
def chord(y, side): y = np.clip(y, Y0[0], Y0[-1]); return np.stack([np.stack([np.interp(y, Y0, CH[side][:,e,c]) for c in (0,1)], -1) for e in (0,1)], -2)   # …×(back, front)×(x, z)
def phi(P, side):                                                                       # distance outwards from the cut; positive = arm
    c = chord(P[:,1], side); d = c[:,1]-c[:,0]; d /= np.linalg.norm(d, axis=1, keepdims=True); n = np.stack([d[:,1], -d[:,0]], 1); n *= np.sign(n[:,:1]*side); return ((P[:,[0,2]]-c[:,0])*n).sum(1)
ss = lambda x: (lambda t: t*t*(3-2*t))(np.clip(x, 0, 1))

# --- skeleton (metres, at rest) ---------------------------------------------------------------------
BONES = [('hips',-1,(0,.90,-.02)),('spine',0,(0,1.01,-.025)),('chest',1,(0,1.14,-.03)),('head',2,(0,1.40,-.015))]
for s, side in (('L',1),('R',-1)): BONES += [('arm'+s,2,(side*.166,1.285,-.030)),('fore'+s,len(BONES),(side*.188,1.03,-.008)),('hand'+s,len(BONES)+1,(side*.190,.835,.044)),('thigh'+s,0,(side*.086,.855,-.005)),('shin'+s,len(BONES)+3,(side*.090,.465,-.022)),('foot'+s,len(BONES)+4,(side*.088,.085,-.030))]
NAME = [b[0] for b in BONES]; J = np.array([b[2] for b in BONES], 'f8'); ix = NAME.index

def weights(P, part, hair):                                                             # part: 0 torso and legs, ±1 a free arm
    W = np.zeros((len(P), len(BONES))); y = P[:,1]; arm = np.zeros(len(P))
    for side, s in ((1,'L'),(-1,'R')):
        f = phi(P, side); b = np.interp(y, [TOP, 1.31], [.012, .045]); up = ss((f+b)/(2*b)); down = ss((TOP-y)/.045); mine = part == side
        w = np.where(y >= TOP, up, np.where(mine, up+(1-up)*down, up*(1-down))); w = np.where((P[:,0]*side > .06) & (y > LOW-.05), w, 0); w[mine & (y < TOP-.05)] = 1; w[(part != side) & (y < TOP-.05)] = 0; w[hair] = 0
        e, h = ss((y-1.03+.05)/.10), ss((y-.835+.022)/.044); W[:,ix('arm'+s)] = w*e; W[:,ix('fore'+s)] = w*(1-e)*h; W[:,ix('hand'+s)] = w*(1-e)*(1-h); arm += w
    rest = 1-np.clip(arm, 0, 1); leg = 1-ss((y-.775)/.115); right = 1-ss((P[:,0]+.014)/.028); right = np.where(y < .64, P[:,0] < 0, right)
    for s, w in (('R', right), ('L', 1-right)):
        k, a = ss((y-.465+.06)/.12), ss((y-.085+.02)/.05); W[:,ix('thigh'+s)] = rest*leg*w*k; W[:,ix('shin'+s)] = rest*leg*w*(1-k)*a; W[:,ix('foot'+s)] = rest*leg*w*(1-k)*(1-a)
    up = rest*(1-leg); a, b, c = ss((y-.95)/.12), ss((y-1.08)/.12), ss((y-1.345)/.09); W[:,ix('hips')] = up*(1-a); W[:,ix('spine')] = up*a*(1-b); W[:,ix('chest')] = up*a*b*(1-c); W[:,ix('head')] = up*a*b*c
    return W/W.sum(1, keepdims=True)

if __name__ == '__main__':
    out = {}; P = np.fromfile('gen/body_pos.bin','f4').reshape(-1,3).astype('f8')*K; N = np.fromfile('gen/body_nrm.bin','f4').reshape(-1,3).astype('f8'); U = np.fromfile('gen/body_uv.bin','f4').reshape(-1,2).astype('f8'); F = np.fromfile('gen/body_low_idx.bin','u4').reshape(-1,3).astype(int)
    m = np.load('gen/body_cut.npz'); u = np.unique(m['F']); hv = np.zeros(len(m['P']), bool); hv[m['F'][m['cls'] == 2].ravel()] = True; hv[m['F'][m['cls'] == 3].ravel()] = False; hair = hv[u]; assert np.allclose(m['P'][u]*K, P, atol=1e-5)
    V = np.c_[P, N, U, hair]                                                              # everything that must be interpolated when a triangle is cut
    def clip(V, F, f, dup):                                                             # cut triangles where f = 0; with dup each side gets its own vertices
        f = np.where(np.abs(f) < 1e-7, 1e-7, f); s = f[F] > 0; mixed = s.any(1) & ~s.all(1); keep = F[~mixed]; new, edge, extra = [], {}, []
        def cut(a, b, sd):
            k = (min(a,b), max(a,b), sd if dup else 0)
            if k not in edge: t = f[a]/(f[a]-f[b]); edge[k] = len(V)+len(extra); extra.append(V[a]*(1-t)+V[b]*t)
            return edge[k]
        sides = [f[keep[:,0]] > 0]
        for t, q in zip(F[mixed], s[mixed]):
            i = int(np.argmax(q == (q.sum() == 1))); a, b, c = t[i], t[(i+1)%3], t[(i+2)%3]; sa = bool(q[i]); new += [(a, cut(a,b,sa), cut(a,c,sa)), (cut(a,b,not sa), b, c), (cut(a,b,not sa), c, cut(a,c,not sa))]; sides.append([sa, not sa, not sa])
        return (np.vstack([V, extra]) if extra else V), (np.vstack([keep, new]) if new else keep), np.concatenate(sides).astype(bool)
    part = np.zeros(len(F), int)
    for side in (1, -1):
        for level in (TOP, LOW): V, F, _ = clip(V, F, V[:,1]-level, False)
        c = V[F].mean(1); zone = (c[:,1] < TOP) & (c[:,1] > LOW) & (c[:,0]*side > .05); G, rest = F[zone], F[~zone]; f = phi(V[:,:3], side); V, G, arm = clip(V, G, f, True)
        # vertices exactly on both sides must not be shared: give the arm its own copy
        own = np.unique(G[arm]); shared = np.intersect1d(own, np.unique(np.r_[G[~arm].ravel(), rest.ravel()])); shared = shared[(V[shared,1] < TOP-1e-6) & (V[shared,1] > LOW+1e-6)]; remap = np.arange(len(V)+len(shared)); remap[shared] = len(V)+np.arange(len(shared)); V = np.vstack([V, V[shared]]); G[arm] = remap[G[arm]]
        # islands on the wrong side of the line go back to where they belong
        def islands(T): v, inv = np.unique(np.round(V[T.ravel(),:3], 6), axis=0, return_inverse=True); t = inv.reshape(-1,3); g = coo_matrix((np.ones(len(t)*2), (np.r_[t[:,0],t[:,1]], np.r_[t[:,1],t[:,2]])), shape=(len(v),)*2); return connected_components(g, directed=False)[1][t[:,0]]
        l = islands(G[arm]); big = np.bincount(l).argmax(); idx = np.where(arm)[0]; arm[idx[l != big]] = False; lost = (l != big).sum()
        both = np.vstack([rest, G[~arm]]); l = islands(both); main = np.bincount(l).argmax(); small = l[len(rest):] != main; idx = np.where(~arm)[0]; size = np.bincount(l); lone = small & (size[l[len(rest):]] < 3000); near = V[G[idx],:3].mean(1); lone &= near[:,1] < .80; arm[idx[lone]] = True
        log('braço', 'esq' if side > 0 else 'dir', arm.sum(), 'faces; devolvidas ao tronco', int(lost), 'dedos juntos ao braço', int(lone.sum()))
        F = np.vstack([rest, G]); part = np.r_[np.zeros(len(rest), int), arm*side]
        if side == 1: first = V[np.unique(G[arm])][:, :3].copy()
    # which part each face belongs to (faces of the left arm were re-ordered by the second pass)
    from scipy.spatial import cKDTree
    c = V[F,:3].mean(1); fl = phi(c, 1); left = (part == 0) & (c[:,0] > .05) & (c[:,1] < TOP) & (c[:,1] > LOW); d, _ = cKDTree(first).query(V[F[left]].reshape(-1,V.shape[1])[:,:3]); on = (d.reshape(-1,3) < 1e-9).all(1) & (fl[left] > -1e-6) | ((d.reshape(-1,3) < 1e-9).all(1) & (c[left,1] < .80)); part[np.where(left)[0][on]] = 1
    # a vertex belongs to one part only
    vp = np.zeros(len(V), int); 
    for sd in (1,-1): vp[np.unique(F[part == sd])] = sd
    clash = np.unique(F[part == 0]); clash = clash[(vp[clash] != 0)]; low = clash[V[clash,1] < TOP-1e-6]; remap = np.arange(len(V)+len(low)); remap[low] = len(V)+np.arange(len(low)); V = np.vstack([V, V[low]]); vp = np.r_[vp, np.zeros(len(low), int)]; q = part == 0; F[q] = remap[F[q]]; log('vértices partilhados separados', len(low), 'faces', len(F), {sd: int((part == sd).sum()) for sd in (-1,0,1)})
    used, inv = np.unique(F, return_inverse=True); F = inv.reshape(-1,3); V = V[used]; vp = vp[used]; hr = V[:,8] > .5; n = V[:,3:6]/np.linalg.norm(V[:,3:6], axis=1, keepdims=True)
    out.update(body_P=V[:,:3], body_N=n, body_U=V[:,6:8], body_F=F, body_W=weights(V[:,:3], vp, hr), body_part=vp)

    # --- the two hidden sides of each cut -------------------------------------------------------------
    tex = np.asarray(Image.open('gen/body_retouch.png').convert('RGB')).astype('f4'); S = tex.shape[0]; PF, P32 = np.fromfile('gen/body_low_idx.bin','u4').reshape(-1,3), P
    def colour(uv): x, y = (uv[:,0]%1)*S-.5, (uv[:,1]%1)*S-.5; x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int); a, b = (x-x0)[:,None], (y-y0)[:,None]; g = lambda i, j: tex[j.clip(0,S-1), i.clip(0,S-1)]; return (g(x0,y0)*(1-a)+g(x0+1,y0)*a)*(1-b)+(g(x0,y0+1)*(1-a)+g(x0+1,y0+1)*a)*b
    ROWS, COLS = 1024, 256; atlas = np.zeros((ROWS, COLS*4, 3), 'f4'); good = np.zeros((ROWS, 4), bool); caps = []; ys = np.linspace(TOP, .70, ROWS); weld = {}
    for si, side in enumerate((1, -1)):
        near = PF[(P[PF,0]*side > .03).any(1) & (P[PF,1].min(1) < TOP+.01) & (P[PF,1].max(1) > .69)]; solid = np.zeros(ROWS, bool); span = P[near,1]; lo, hi = span.min(1), span.max(1)
        for r, y in enumerate(ys):
            pick = near[(lo < y) & (hi > y)]; sg, tri, bc = armcut.segments(P, pick, y); ch = chord(np.array([y]), side)[0]; mid = ch.mean(0)
            a, b = sg[:,0], sg[:,1]; h = (a[:,1] <= mid[1]) != (b[:,1] <= mid[1]); x = a[h,0]+(mid[1]-a[h,1])/(b[h,1]-a[h,1])*(b[h,0]-a[h,0]); solid[r] = (np.sum(x*side > mid[0]*side) % 2) == 1
            if not solid[r]: continue
            # walk along the outline from each groove, one way over the arm, the other way over the torso
            key = np.round(sg*1e6).astype(np.int64).reshape(-1,2); _, node = np.unique(key, axis=0, return_inverse=True); node = node.reshape(-1,2); link = {}
            for s_, (p, q) in enumerate(node): link.setdefault(p, []).append((s_,0)); link.setdefault(q, []).append((s_,1))
            uvs = (U[pick[tri]][:,None]*bc[...,None]).sum(2); d = ch[1]-ch[0]; ln = np.linalg.norm(d); d = d/ln; nn = np.array([d[1],-d[0]]); nn *= np.sign(nn[0]*side); e = np.linspace(0, ln, COLS); strips = {}
            for g, grv in enumerate(ch):
                mids = sg.mean(1); s0 = np.linalg.norm(mids-grv, axis=1).argmin()
                for end in (0,1):
                    path, arc, uvp, s_, en, seen = [mids[s0]], [0], [uvs[s0].mean(0)], s0, end, {s0}
                    while arc[-1] < ln+.01:
                        pt = sg[s_,en]; arc.append(arc[-1]+np.linalg.norm(pt-path[-1])); path.append(pt); uvp.append(uvs[s_,en]); nxt = [q for q in link[node[s_,en]] if q[0] not in seen]
                        if not nxt: break
                        s_, k = nxt[0]; seen.add(s_); en = 1-k; path.append(sg[s_,k]); arc.append(arc[-1]); uvp.append(uvs[s_,k])
                    path, arc, uvp = np.array(path), np.array(arc), np.array(uvp)
                    if arc[-1] < .004: continue
                    side_of = ((path[(arc > .003) & (arc < .03)]-grv)@nn).mean() if ((arc > .003) & (arc < .03)).any() else ((path[-1]-grv)@nn)
                    j = np.clip(np.searchsorted(arc, np.minimum(e, arc[-1]-1e-6), side='right')-1, 0, len(arc)-2); w = ((np.minimum(e, arc[-1])-arc[j])/np.maximum(arc[j+1]-arc[j], 1e-9))[:,None]; col = colour(uvp[j]*(1-w)+uvp[j+1]*w); strips[(g, side_of > 0)] = col
            mix = ss((np.linspace(0,1,COLS)-.36)/.28)[:,None]
            for k, armside in enumerate((True, False)):
                bk, fr = strips.get((0, armside)), strips.get((1, armside)); bk = fr if bk is None else bk; fr = bk if fr is None else fr
                if bk is None: continue
                atlas[r, (si*2+k)*COLS:(si*2+k+1)*COLS] = bk*(1-mix)+fr[::-1]*mix; good[r, si*2+k] = True
        weld[side] = solid; log('textura do lado', side, 'linhas soldadas', int(solid.sum()), 'com cor', good[:,si*2:si*2+2].sum(0))
    for c in range(4):                                                                     # rows without a colour copy the nearest one
        g = np.where(good[:,c])[0]; near_ = g[np.abs(np.arange(ROWS)[:,None]-g[None]).argmin(1)]; atlas[:,c*COLS:(c+1)*COLS] = atlas[near_, c*COLS:(c+1)*COLS]
    Image.fromarray(atlas.clip(0,255).astype('u1')).save('gen/caps.png')
    CP, CU, CF, CPt = [], [], [], []; nr, nc = 135, 15
    for si, side in enumerate((1, -1)):
        rows = np.linspace(0, ROWS-1, nr).round().astype(int); y = ys[rows]; ch = chord(y, side); d = ch[:,1]-ch[:,0]; ln = np.linalg.norm(d, axis=1); d /= ln[:,None]; nn = np.stack([d[:,1],-d[:,0]], 1); nn *= np.sign(nn[:,:1]*side); t = np.linspace(0,1,nc); dome = np.sqrt(np.clip(1-(2*t-1)**2, 0, 1)); open_ = ss((TOP-y)/.06)
        for k, (pt, amount) in enumerate(((side, -.32), (0, .10))):
            b = sum(map(len, CP)); q = ch[:,0][:,None]+(ch[:,1]-ch[:,0])[:,None]*t[None,:,None]+nn[:,None]*(amount*ln*open_)[:,None,None]*dome[None,:,None]; CP.append(np.stack([q[...,0], np.repeat(y[:,None], nc, 1), q[...,1]], -1).reshape(-1,3)); CU.append(np.stack([np.repeat((((si*2+k)+.01+.98*t)/4)[None], nr, 0), np.repeat(((rows+.5)/ROWS)[:,None], nc, 1)], -1).reshape(-1,2)); CPt += [pt]*(nr*nc)
            for i in range(nr-1):
                if not (weld[side][rows[i]] and weld[side][rows[i+1]]): continue
                for j in range(nc-1): a, b_, c_, d_ = b+i*nc+j, b+i*nc+j+1, b+(i+1)*nc+j, b+(i+1)*nc+j+1; CF += [(a,b_,c_),(b_,d_,c_)] if (side > 0) == (k == 0) else [(a,c_,b_),(b_,c_,d_)]
    CP, CU, CF, CPt = np.vstack(CP), np.vstack(CU), np.array(CF), np.array(CPt); fn = np.cross(CP[CF[:,1]]-CP[CF[:,0]], CP[CF[:,2]]-CP[CF[:,0]]); CN = np.zeros_like(CP); [np.add.at(CN, CF[:,i], fn) for i in range(3)]; CN /= np.linalg.norm(CN, axis=1, keepdims=True)+1e-12
    out.update(caps_P=CP, caps_N=CN, caps_U=CU, caps_F=CF, caps_W=weights(CP, CPt, np.zeros(len(CP), bool)), caps_part=CPt)
    P, N, U = (np.fromfile(f'gen/head_{k}.bin','f4').reshape(-1,d) for k, d in (('pos',3),('nrm',3),('uv',2))); F = np.fromfile('gen/head_low_idx.bin','u4'); u, inv = np.unique(F, return_inverse=True); P = P[u].astype('f8')*K
    out.update(head_P=P, head_N=N[u], head_U=U[u], head_F=inv.reshape(-1,3), head_W=weights(P, np.zeros(len(P), int), np.ones(len(P), bool)), head_part=np.zeros(len(P), int)); np.savez('gen/rig.npz', names=NAME, parents=[b[1] for b in BONES], joints=J, **out); log('caps', len(CF), 'pronto')
