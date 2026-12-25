import sys, numpy as np, time; sys.path.insert(0,'.'); import glbio
n = sys.argv[1]; t = time.time(); m = glbio.load(f'gen/{n}.glb')
np.savez(f'gen/{n}.npz', **{k: m[k] for k in ('P','N','UV','F')})
for k, im in m['tex'].items(): print(k, im.size); im.save(f'gen/{n}_{k}.png', compress_level=1)
print(m['P'].min(0), m['P'].max(0), '%.1fs' % (time.time()-t))
