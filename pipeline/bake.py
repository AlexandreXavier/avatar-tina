"""bake.py: what the cloth touches. `parts`: one small distance grid per bone, for while the body moves. `<pose>`: one exact grid of the skinned model in that pose."""
import numpy as np, json, sys; from scipy import ndimage as nd; from scipy.spatial import cKDTree; from scipy.spatial.transform import Rotation as Rot; import splat, rig
OUT = '../public/models'; CELL = .011; data = json.load(open(f'{OUT}/poses.json')); NAME = [b['name'] for b in data['bones']]
def store(name, sd, o): q = np.clip(np.round(sd/.001), -127, 127).astype('i1'); q.transpose(2,1,0).tofile(f'{OUT}/{name}.bin'); json.dump({'origin':[round(float(v),5) for v in o],'cell':CELL,'size':list(q.shape),'step':.001}, open(f'{OUT}/{name}.json','w')); print(name, q.shape, '%.0f KB' % (q.size/1024), 'dentro %.1f litros' % ((sd < 0).sum()*CELL**3*1000), flush=True)
def field(p):                                                                            # signed distance from a dense cloud of points on a closed surface
    o = p.min(0)-.06; o[1] = p[:,1].min()-2*CELL; size = np.ceil((p.max(0)+.06-o)/CELL).astype(int)+1; g = np.stack(np.meshgrid(*[o[i]+np.arange(size[i])*CELL for i in range(3)], indexing='ij'), -1); dist, _ = cKDTree(p).query(g.reshape(-1,3), distance_upper_bound=.13, workers=2)
    dist = np.minimum(dist, .125).reshape(size); free = dist > CELL*.95; free[:,0,:] = dist[:,0,:] > CELL*2; lab, _ = nd.label(free); outside = lab == lab[0,-1,0]; core = ~outside; sd = np.where(outside, dist, -nd.distance_transform_edt(core)*CELL+CELL*.95); return np.where(dist < CELL*.95, np.minimum(sd, dist), sd), o, g
if sys.argv[1] == 'parts':
    m = json.load(open(f'{OUT}/collider.json')); nx, ny, nz = m['size']; A = np.fromfile(f'{OUT}/collider.bin','i1').reshape(nz,ny,nx).transpose(2,1,0)*m['step']; o = np.array(m['origin']); P = np.stack(np.meshgrid(*[o[i]+np.arange(A.shape[i])*CELL for i in range(3)], indexing='ij'), -1).reshape(-1,3); inside = A.ravel() < 0
    part = np.zeros(len(P), int)
    for side in (1,-1): z = (P[:,0]*side > .05) & (P[:,1] < rig.TOP) & (P[:,1] > .69); part[z & (rig.phi(P, side) > -.006)] = side
    W = rig.weights(P, part, np.zeros(len(P), bool)); blob = b''; meta = []
    for i, n in enumerate(NAME):
        M = (inside & (W[:,i] >= .2)).reshape(A.shape); k = np.argwhere(M); a = np.maximum(k.min(0)-7, 0); b = np.minimum(k.max(0)+8, A.shape); s = tuple(slice(x, y) for x, y in zip(a, b)); M, B = np.pad(M[s], 0), A[s]
        e = np.where(M, -(nd.distance_transform_edt(M)-.5)*CELL, (nd.distance_transform_edt(~M)-.5)*CELL); d = np.where(np.abs(e-B) < 1.3*CELL, B, e); d = nd.gaussian_filter(d, .6); q = np.clip(np.round(d/.001), -127, 127).astype('i1'); meta.append({'bone':i,'origin':(o+a*CELL).round(5).tolist(),'size':list(q.shape),'at':len(blob)}); blob += q.transpose(2,1,0).tobytes()
    open(f'{OUT}/parts.bin','wb').write(blob); json.dump({'cell':CELL,'step':.001,'parts':meta}, open(f'{OUT}/parts.json','w'), separators=(',',':')); print('parts', len(meta), '%.0f KB' % (len(blob)/1024))
else:
    Z = np.load('gen/rig_free.npz'); J = Z['joints']; par = Z['parents']
    for pose in sys.argv[1:]:
        p = data['poses'][pose]; G, T = [], []
        for i, n in enumerate(NAME): q = Rot.from_quat(p['q'][n]); pr = par[i]; G.append(q if pr < 0 else G[pr]*q); T.append(J[i]+p['root'] if pr < 0 else T[pr]+G[pr].apply(J[i]-J[pr]))
        pts = []
        for m in ('head','body','caps'):
            P, W = Z[m+'_P'], Z[m+'_W']; Q = sum(W[:,i][:,None]*(G[i].apply(P-J[i])+T[i]) for i in range(len(NAME))); pts.append(splat.samples({'P':Q,'F':Z[m+'_F'],'N':Z[m+'_N'],'UV':Z[m+'_U']}, None, per=.0045, clay=True)[0])
        p3 = np.vstack(pts)
        if 'stool' in p: s = p['stool']; box = [[s['x']+a*(s['r']+.0), y, s['z']+b*(s['r']+.0)] for a in (-1,1) for b in (-1,1) for y in (0,s['h'])]; lo, hi = np.minimum(p3.min(0), np.min(box, 0)), np.maximum(p3.max(0), np.max(box, 0)); far = np.array([lo, hi])
        sd, o, g = field(p3)
        if 'stool' in p:
            rr = np.hypot(g[...,0]-s['x'], g[...,2]-s['z'])-s['r']; yy = g[...,1]-s['h']; c = np.minimum(np.maximum(rr, yy), 0)+np.hypot(np.maximum(rr,0), np.maximum(yy,0)); sd = np.minimum(sd, c)
        store('pose-'+pose, nd.gaussian_filter(sd, .8), o)
