"""Fit photo camera to the detailed head; fit head -> body similarity. Everything from 468 facial landmarks."""
import sys, time, json, numpy as np, cv2; sys.path.insert(0, '.')
from PIL import Image; import splat; from scipy.optimize import least_squares; import mediapipe as mp
t0 = time.time(); FM = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True, max_num_faces=1, min_detection_confidence=.3)
def lm(im):
    r = FM.process(im); assert r.multi_face_landmarks, 'no face'; H, W = im.shape[:2]
    return np.array([[l.x*W, l.y*H] for l in r.multi_face_landmarks[0].landmark])
def front(name, y0, y1, H=1000, W=800):
    m = dict(np.load(f'gen/{name}.npz')); tex = np.array(Image.open(f'gen/{name}_color.png').resize((2048, 2048)))
    T = m['P'][m['F']]; k = (T[:,:,1].max(1)>=y0)&(T[:,:,1].min(1)<=y1)&(T[:,:,2].max(1)>0); m['F'] = m['F'][k]
    P, C = splat.samples(m, tex, per=(y1-y0)/H*.5); s = H/(y1-y0)
    u = np.round(P[:,0]*s+W/2).astype(int); v = np.round((y1-P[:,1])*s).astype(int); g = (u>=0)&(u<W)&(v>=0)&(v<H); u,v,P,C = u[g],v[g],P[g],C[g]
    o = np.argsort(P[:,2]); Z = np.full((H,W), -9, 'f4'); im = np.full((H,W,3), 200, 'u1'); Z[v[o],u[o]] = P[o,2]; im[v[o],u[o]] = C[o]
    Z = cv2.dilate(cv2.medianBlur(Z, 5), np.ones((3,3))); im = cv2.medianBlur(im, 5); p = lm(im); cv2.imwrite(f'gen/{name}_front.png', im[:,:,::-1])
    zz = np.array([Z[int(np.clip(b,0,H-1)), int(np.clip(a,0,W-1))] for a, b in p]); return np.c_[(p[:,0]-W/2)/s, y1-p[:,1]/s, zz]
B = front('body', .94, 1.19); Hd = front('head', .08, .80); print('landmarks %.1fs' % (time.time()-t0))
core = np.array([i for i in range(468) if B[i,2]>-1 and Hd[i,2]>-1])
def umeyama(a, b, it=6):
    w = np.ones(len(a))
    for _ in range(it):
        W = w/w.sum(); ma, mb = W@a, W@b; A, Bb = a-ma, b-mb; U, D, Vt = np.linalg.svd((Bb*W[:,None]).T@A); Sg = np.diag([1,1,np.sign(np.linalg.det(U@Vt))]); R = U@Sg@Vt
        s = np.trace(np.diag(D)@Sg)/(W@(A**2).sum(1)); t = mb-s*R@ma; r = np.linalg.norm(s*a@R.T+t-b, axis=1); w = 1/(1+(r/np.median(r))**2)
    return s, R, t, r
s, R, t, r = umeyama(Hd[core], B[core]); print('head->body scale %.4f rot %.2f deg, residual median %.4f (face width %.3f)' % (s, np.degrees(np.arccos((np.trace(R)-1)/2)), np.median(r), np.linalg.norm(B[454]-B[234])))
img = np.array(Image.open('views/head_full.png')); Q = lm(img); N = img.shape[0]
def proj(x, X):
    rot, _ = cv2.Rodrigues(x[:3]); Y = X@rot.T+np.array([x[3], x[4], -x[5]]); return np.c_[N/2+x[6]*1000*Y[:,0]/-Y[:,2], N/2-x[6]*1000*Y[:,1]/-Y[:,2]]
best = None
for d in (2., 4.):
    f = least_squares(lambda x: (proj(x, Hd[core])-Q[core]).ravel(), [0,0,0,0,-.45,d, 1.9*d], loss='soft_l1', f_scale=6)
    if best is None or f.cost < best.cost: best = f
e = np.linalg.norm(proj(best.x, Hd[core])-Q[core], axis=1); iod = np.linalg.norm(Q[473]-Q[468])
print('camera', np.round(best.x, 3), 'reprojection px median %.1f p95 %.1f max %.1f; iris distance %.0f px' % (np.median(e), np.percentile(e,95), e.max(), iod))
np.savez('align.npz', s=s, R=R, t=t, cam=best.x, core=core, Hd=Hd, B=B, Q=Q, N=N); print('%.1fs' % (time.time()-t0))
