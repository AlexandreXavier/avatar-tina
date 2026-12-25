"""armcut.py: the arms of the scan are welded to the torso. Find, slice by slice, the line that separates them."""
import numpy as np, sys; from PIL import Image, ImageDraw; from scipy.ndimage import gaussian_filter1d
K = 1.65/1.1804391; TOP = 1.235; YS = np.arange(.665, TOP+1e-6, .005)
def body(): P = np.fromfile('gen/body_pos.bin','f4').reshape(-1,3).astype('f8')*K; F = np.fromfile('gen/body_low_idx.bin','u4').reshape(-1,3); return P, F
def segments(P, F, y):
    T = P[F]; a = T[:,:,1]-y; a[a == 0] = 1e-9; m = np.where((a.min(1) < 0) & (a.max(1) > 0))[0]; A, B, W = [], [], []
    for (i,j) in ((0,1),(1,2),(2,0)): pass
    T, a = T[m], a[m]; pts = np.zeros((len(m),2,2)); src = np.zeros((len(m),2,3)); c = np.zeros(len(m), int)
    for i, j in ((0,1),(1,2),(2,0)):
        h = np.where(a[:,i]*a[:,j] < 0)[0]; r = a[h,i]/(a[h,i]-a[h,j]); q = T[h,i]*(1-r)[:,None]+T[h,j]*r[:,None]; pts[h,c[h]] = q[:,[0,2]]; src[h,c[h],i] = 1-r; src[h,c[h],j] = r; c[h] += 1
    ok = c == 2; return pts[ok], m[ok], src[ok]
# grooves read from the slices: y, back (x, z), front (x, z)
RIGHT = [(1.23,-.159,-.084,-.158,.030),(1.18,-.1536,-.069,-.1555,.030),(1.12,-.148,-.062,-.1536,.025),(1.06,-.141,-.044,-.1555,.019),(1.0,-.151,-.040,-.160,.033),(.95,-.167,-.017,-.162,.039),(.90,-.179,-.002,-.167,.048),(.86,-.186,.0105,-.171,.060),(.82,-.179,.016,-.1545,.078),(.79,-.177,.025,-.140,.078),(.76,-.1545,.065,-.138,.080),(.74,-.152,.0695,-.138,.080),(.72,-.1726,.019,-.146,.0695),(.70,-.163,.038,-.158,.062),(.69,-.167,.036,-.160,.064)]
LEFT = [(1.23,.163,-.086,.167,.030),(1.18,.1545,-.076,.165,.029),(1.12,.149,-.065,.162,.025),(1.06,.1355,-.036,.165,.028),(1.0,.145,-.044,.167,.035),(.95,.164,-.030,.170,.039),(.90,.1735,-.012,.1726,.041),(.86,.179,.003,.178,.048),(.82,.1726,.017,.167,.0686),(.79,.170,.0295,.1555,.076),(.76,.157,.059,.152,.076),(.74,.156,.062,.146,.073),(.72,.1726,.013,.161,.064),(.70,.169,.026,.146,.064),(.69,.172,.026,.156,.066)]
if __name__ == '__main__':
    P, F = body(); segs = [segments(P, F, y)[0] for y in YS]; out = {}
    for side, table in ((-1, RIGHT), (1, LEFT)):
        t = np.array(table)[::-1]; guess = np.stack([np.interp(YS, t[:,0], t[:,c]) for c in range(1,5)], 1).reshape(-1,2,2); found = guess.copy()
        for k, y in enumerate(YS):
            if y < .7: continue
            q = segs[k].reshape(-1,2); near = [q[np.linalg.norm(q-guess[k,e], axis=1) < .011] for e in (0,1)]
            if min(map(len, near)) == 0: continue
            D = np.linalg.norm(near[0][:,None]-near[1][None], axis=2)+.35*np.linalg.norm(near[0]-guess[k,0], axis=1)[:,None]+.35*np.linalg.norm(near[1]-guess[k,1], axis=1)[None]; a, b = np.unravel_index(D.argmin(), D.shape); found[k] = near[0][a], near[1][b]
        found = gaussian_filter1d(found, 1.2, axis=0); out[side] = found; print('dir' if side < 0 else 'esq', 'afastamento da marca (mm)', (np.linalg.norm(found-guess, axis=2).max(0)*1000).round(1))
    np.savez('gen/armcut.npz', y=YS, right=out[-1], left=out[1])
    s = 1500; W, H = 460, 400; pick = [1.23,1.20,1.15,1.09,1.03,.975,.925,.88,.84,.805,.775,.75,.73,.715,.705,.69]; im = Image.new('RGB', (W*4*2, H*4), 'white'); d = ImageDraw.Draw(im)
    for q, y in enumerate(pick):
        k = int(round((y-YS[0])/.005))
        for h, side in enumerate((-1, 1)):
            bx, by = (q%4)*2*W+h*W, q//4*H; f = lambda p: (bx+W/2+(p[0]-side*.165)*s, by+H/2+p[1]*s)
            for a, b in segs[k]:
                if abs(a[0]-side*.165) < .15: A, B = f(a), f(b); (bx < min(A[0],B[0]) and max(A[0],B[0]) < bx+W and by < min(A[1],B[1]) and max(A[1],B[1]) < by+H) and d.line([A, B], fill='#c22', width=2)
            a, b = out[side][k]; u = (b-a)/np.linalg.norm(b-a)*.02; d.line([f(a-u), f(b+u)], fill='#22c', width=2); d.text((bx+6, by+6), 'y=%.3f %s' % (y, 'dir' if side < 0 else 'esq'), fill='black')
    im.resize((im.width//2, im.height//2)).save(sys.argv[1]); print('ok')
