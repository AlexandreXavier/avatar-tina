"""Skin / hair / background masks of the composed portrait (GrabCut seeded by landmarks)."""
import numpy as np, cv2
im = cv2.imread('views/head_full.png'); Q = np.load('align.npz')['Q']; k = 2; sm = cv2.resize(im, None, fx=1/k, fy=1/k, interpolation=cv2.INTER_AREA); H, W = sm.shape[:2]
hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV).astype(int); h, s, v = hsv[...,0], hsv[...,1], hsv[...,2]; q = Q/k
bg = (s < 26) & (v > 185); bg = cv2.morphologyEx(bg.astype('u1'), cv2.MORPH_OPEN, np.ones((5,5))); n, lab = cv2.connectedComponents(bg); ids = set(np.unique(np.r_[lab[0], lab[:H//2,0], lab[:H//2,-1]]))-{0}; bg = np.isin(lab, list(ids))
oval = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
poly = np.zeros((H,W),'u1'); cv2.fillPoly(poly, [q[oval].astype(np.int32)], 1); core = cv2.erode(poly, np.ones((25,25)))
skinish = ((h < 17) | (h > 174)) & (s > 60) & (s < 175) & (v > 105); dark = v < 85
m = np.full((H,W), cv2.GC_PR_BGD, 'u1'); near = cv2.dilate(poly, np.ones((111,111))); chin = q[152,1]
m[(near > 0) & skinish] = cv2.GC_PR_FGD; neck = np.zeros((H,W), bool); x0, x1 = q[172,0], q[397,0]; neck[int(chin):int(chin)+200, int(x0):int(x1)] = 1; m[neck & skinish] = cv2.GC_PR_FGD
m[(core > 0) & ~dark] = cv2.GC_FGD; m[bg] = cv2.GC_BGD; m[(near == 0) & ~neck] = cv2.GC_BGD; m[dark & (core == 0) & (np.arange(H)[:,None] < chin)] = cv2.GC_BGD
a, b = np.zeros((1,65)), np.zeros((1,65)); cv2.setRNGSeed(1); cv2.grabCut(sm, m, None, a, b, 4, cv2.GC_INIT_WITH_MASK)
skin = ((m == 1) | (m == 3)).astype('u1'); skin[core > 0] = 1; skin = cv2.morphologyEx(cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5,5))), cv2.MORPH_CLOSE, np.ones((9,9)))
n, lab, st, _ = cv2.connectedComponentsWithStats(skin); skin = np.isin(lab, [i for i in range(1,n) if st[i,4] > 250])
up = lambda x: cv2.resize(x.astype('u1')*255, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR); cv2.imwrite('gen/mask_skin.png', up(skin)); cv2.imwrite('gen/mask_bg.png', up(bg))
vis = sm.copy(); vis[skin] = vis[skin]*.5+np.array([0,200,0])*.5; vis[bg] = vis[bg]*.4+np.array([200,0,0])*.6; cv2.imwrite('gen/seg_vis.png', vis)
