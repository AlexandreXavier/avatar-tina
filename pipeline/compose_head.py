import json, numpy as np, cv2
L = {k: np.array(v)[:, :2].astype(np.float32) for k, v in json.load(open('landmarks.json')).items()}
close, head = cv2.imread('views/close.png').astype(np.float32), cv2.imread('views/headfront.png').astype(np.float32)
N = 1536; IOD = 290.0; C = np.array([N/2, 640.0])          # canvas, iris distance, iris midpoint
mid = (L['close'][468]+L['close'][473])/2; s = IOD/np.linalg.norm(L['close'][473]-L['close'][468])
Mc = np.array([[s, 0, C[0]-s*mid[0]], [0, s, C[1]-s*mid[1]]], np.float32)
tgt = L['close']@Mc[:, :2].T+Mc[:, 2]
Mh, _ = cv2.estimateAffinePartial2D(L['head'], tgt, method=cv2.LMEDS)
res = np.linalg.norm(L['head']@Mh[:, :2].T+Mh[:, 2]-tgt, axis=1)
print('alignment residual, fraction of iris distance: mean %.3f max %.3f' % (res.mean()/IOD, res.max()/IOD))
c = cv2.warpAffine(close, Mc, (N, N), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
h = cv2.warpAffine(head, Mh, (N, N), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
m = np.zeros(close.shape[:2], np.float32); m[:, 6:-6] = 1
m = cv2.warpAffine(m, Mc, (N, N))
hull = np.zeros((N, N), np.uint8); cv2.fillConvexPoly(hull, cv2.convexHull(tgt.astype(np.int32)), 1); f = hull > 0
h = (h-h[f].mean(0))*(c[f].std(0)/h[f].std(0))*0.5+(h-h[f].mean(0))*0.5+c[f].mean(0)   # match skin tone gently
k = 45; d = cv2.distanceTransform((m > .5).astype(np.uint8), cv2.DIST_L2, 5); a = np.clip(d/k, 0, 1); a = (a*a*(3-2*a))[..., None]
out = np.clip(c*a+h*(1-a), 0, 255).astype(np.uint8); cv2.imwrite('views/head_full.png', out)
np.savez('head_align.npz', Mc=Mc, Mh=Mh, tgt=tgt)
