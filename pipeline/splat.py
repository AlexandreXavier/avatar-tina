"""Light orthographic point-splat preview of an extracted mesh. splat.py name out.png y0 y1 ang[,ang..] [clay]"""
import sys, numpy as np
from PIL import Image
def render(P, C, y0, y1, ang, H=900, W=600, cx=0, cz=0):
    t = np.radians(ang); x = (P[:,0]-cx)*np.cos(t)-(P[:,2]-cz)*np.sin(t); z = (P[:,0]-cx)*np.sin(t)+(P[:,2]-cz)*np.cos(t)
    s = H/(y1-y0); u = np.round(x*s+W/2).astype(int); v = np.round((y1-P[:,1])*s).astype(int)
    k = (u>=0)&(u<W)&(v>=0)&(v<H); u,v,z,C = u[k],v[k],z[k],C[k]
    o = np.argsort(z, kind='stable'); im = np.full((H,W,3), 200, np.uint8); im[v[o],u[o]] = C[o]; return im
def samples(m, tex, per=6e-4, clay=False, seed=0):
    a,b,c = (m['P'][m['F'][:,i]] for i in range(3)); n = np.cross(b-a,c-a); ar = np.linalg.norm(n,axis=1)/2
    k = np.maximum(1, np.ceil(ar/per**2)).astype(int); f = np.repeat(np.arange(len(k)), k); r = np.random.default_rng(seed).random((len(f),2)).astype('f4')
    fl = r.sum(1)>1; r[fl] = 1-r[fl]; w = np.c_[1-r.sum(1), r]; F = m['F'][f]
    P = np.einsum('ij,ijk->ik', w, m['P'][F]); uv = np.einsum('ij,ijk->ik', w, m['UV'][F])
    if clay:
        nn = np.einsum('ij,ijk->ik', w, m['N'][F]); nn /= np.linalg.norm(nn,axis=1,keepdims=True)+1e-9; L = np.array([-.45,.55,.7]); L /= np.linalg.norm(L)
        C = np.clip((.25+.75*np.clip(nn@L,0,1))[:,None]*np.array([235,225,215]),0,255).astype('u1')
    else:
        h,wd = tex.shape[:2]; C = tex[np.clip((uv[:,1]*h).astype(int),0,h-1), np.clip((uv[:,0]*wd).astype(int),0,wd-1)]
    return P.astype('f4'), C
if __name__ == '__main__':
    n, out, y0, y1, angs = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), [float(a) for a in sys.argv[5].split(',')]
    m = dict(np.load(f'gen/{n}.npz')); tex = np.array(Image.open(f'gen/{n}_color.png')) if 'clay' not in sys.argv else None
    keep = (m['P'][m['F']][:,:,1].max(1)>=y0)&(m['P'][m['F']][:,:,1].min(1)<=y1); m['F'] = m['F'][keep]
    P, C = samples(m, tex, per=(y1-y0)/900*.6, clay=tex is None); W = min(600, 1800//len(angs))
    Image.fromarray(np.hstack([render(P,C,y0,y1,a,W=W) for a in angs])).save(out)
