"""Pose of the camera that took the original photograph, from the rigid facial landmarks (the smile is ignored)."""
import json, numpy as np, cv2; from scipy.optimize import least_squares
A = np.load('align.npz'); K = 1.65/1.1804391; X = (A['s']*A['Hd'][:468]@A['R'].T+A['t'])*K; q = np.array(json.load(open('landmarks.json'))['foto'])[:468,:2]; W, H = 1152, 1342
rigid = [33,133,159,145,362,263,386,374,70,63,105,66,107,336,296,334,293,300,168,6,197,195,5,4,1,9,8,151,10,109,338,67,297,127,356,234,454,93,323]; c0 = X[rigid].mean(0)
def proj(x, X): R, _ = cv2.Rodrigues(x[:3]); Y = (X-c0)@R.T+[x[3], x[4], -x[5]]; return np.c_[W/2+x[6]*1000*Y[:,0]/-Y[:,2], H/2-x[6]*1000*Y[:,1]/-Y[:,2]]
fit = min((least_squares(lambda x: np.r_[(proj(x,X[rigid])-q[rigid]).ravel(), (x[5]-d)*3], [0,0,-.24,0,0,d,2.6*d], loss='soft_l1', f_scale=5) for d in (.8,1.2)), key=lambda f: f.cost); x = fit.x
e = np.linalg.norm(proj(x,X[rigid])-q[rigid],axis=1); print('photo camera', np.round(x,3), 'rigid residual px median %.1f max %.1f (iris distance 166 px)' % (np.median(e), e.max()))
R, _ = cv2.Rodrigues(x[:3]); pos = c0+(-np.array([x[3],x[4],-x[5]]))@R
json.dump({'position':pos.tolist(),'right':R[0].tolist(),'up':R[1].tolist(),'back':R[2].tolist(),'fov':float(np.degrees(2*np.arctan(H/2/(x[6]*1000)))),'aspect':W/H}, open('gen/photo2cam.json','w'))
