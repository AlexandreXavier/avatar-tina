"""pack.py prep | write | sdf : simplify input, write the web GLB in metres, bake the collision field."""
import sys, json, struct, io, subprocess, numpy as np; from PIL import Image; Image.MAX_IMAGE_PIXELS = None
HEIGHT = 1.65; K = HEIGHT/1.1804391; step = sys.argv[1]; OUT = '../public/models'
if step == 'prep':
    n = sys.argv[2]; m = np.load(f'gen/{n}_cut.npz'); u, inv = np.unique(m['F'], return_inverse=True); F = inv.reshape(-1,3).astype('u4'); P, N, U = m['P'][u].astype('f4'), m['N'][u].astype('f4'), m['UV'][u].astype('f4')
    N /= np.linalg.norm(N, axis=1, keepdims=True)+1e-9
    # protect the facial features: their triangles are never simplified
    lock = np.zeros(len(P), 'u1')
    if n == 'head':
        C = np.load('gen/photocam.npz'); Y = ((P-C['t'])@C['R']/C['s'])@C['rot'].T+C['tr']; p = np.c_[C['N']/2+C['f']*Y[:,0]/-Y[:,2], C['N']/2-C['f']*Y[:,1]/-Y[:,2]]; Q = np.load('align.npz')['Q']
        for grp, r in (([33,133,159,145,362,263,386,374], 34), ([1,4,98,327,2], 26), ([61,291,0,17,13], 22)):
            for i in grp: lock |= ((np.linalg.norm(p-Q[i], axis=1) < r) & (P[:,2] > .03)).astype('u1')
        lock &= (np.random.default_rng(0).random(len(P)) < .35).astype('u1')
    for k, a in (('pos',P),('nrm',N),('uv',U),('idx',F),('lock',lock)): a.tofile(f'gen/{n}_{k}.bin')
    print(n, len(P), 'verts', len(F), 'tris', int(lock.sum()), 'locked')
elif step == 'write':
    bufs, views, acc, prims, mats, imgs = [], [], [], [], [], []; off = 0
    def add(b, target=None):
        global off; b += b'\0'*(-len(b) % 4); views.append({'buffer':0,'byteOffset':off,'byteLength':len(b), **({'target':target} if target else {})}); bufs.append(b); off += len(b); return len(views)-1
    def image(im, q): f = io.BytesIO(); im.save(f, 'WEBP', quality=q, method=4); imgs.append({'bufferView':add(f.getvalue()),'mimeType':'image/webp'}); return len(imgs)-1
    total = 0
    Z = np.load('gen/rig_free.npz')                                                          # geometry freed and bound by rig.py
    for n, size, ns in (('head', 3072, 2048), ('body', 3072, 2048), ('caps', 1024, 0)):
        P, N, U, F, W = (Z[f'{n}_{k}'] for k in 'PNUFW'); total += len(F); top = np.argsort(-W, axis=1)[:,:4]; w = np.take_along_axis(W, top, 1); w = np.round(w/w.sum(1, keepdims=True)*65535).astype(int); w[:,0] += 65535-w.sum(1); top[w == 0] = 0
        acc += [{'bufferView':add(P.astype('f4').tobytes(),34962),'componentType':5126,'count':len(P),'type':'VEC3','min':P.astype('f4').min(0).tolist(),'max':P.astype('f4').max(0).tolist()},
                {'bufferView':add(N.astype('f4').tobytes(),34962),'componentType':5126,'count':len(P),'type':'VEC3'}, {'bufferView':add(U.astype('f4').tobytes(),34962),'componentType':5126,'count':len(P),'type':'VEC2'},
                {'bufferView':add(top.astype('u1').tobytes(),34962),'componentType':5121,'count':len(P),'type':'VEC4'}, {'bufferView':add(w.astype('u2').tobytes(),34962),'componentType':5123,'normalized':True,'count':len(P),'type':'VEC4'},
                {'bufferView':add(F.astype('u4').tobytes(),34963),'componentType':5125,'count':F.size,'type':'SCALAR'}]; a = len(acc)-6
        c = image(Image.open({'caps':'gen/caps_free.png','body':'gen/body_free.png','head':'gen/head_hair.png'}.get(n, f'gen/{n}_retouch.png')).resize((1280 if n == 'caps' else size,size), Image.LANCZOS), 92); mat = {'name':n,'doubleSided':True,'pbrMetallicRoughness':{'baseColorTexture':{'index':c},'metallicFactor':0,'roughnessFactor':.8}}
        if ns: mat['normalTexture'] = {'index':image(Image.open(('gen/body_normal_free.png' if n == 'body' else 'gen/head_normal_hair.png')).resize((ns,ns), Image.LANCZOS), 88)}
        mats.append(mat); prims.append({'attributes':{'POSITION':a,'NORMAL':a+1,'TEXCOORD_0':a+2,'JOINTS_0':a+3,'WEIGHTS_0':a+4},'indices':a+5,'material':len(mats)-1})
    names, par, J = [str(x) for x in Z['names']], Z['parents'], Z['joints']; ibm = np.tile(np.eye(4), (len(J),1,1)); ibm[:,:3,3] = -J; acc.append({'bufferView':add(ibm.transpose(0,2,1).astype('f4').tobytes()),'componentType':5126,'count':len(J),'type':'MAT4'})
    bones = [{'name':n,'translation':(J[i]-(J[par[i]] if par[i] >= 0 else 0)).tolist(), **({'children':[4+c for c in range(len(J)) if par[c] == i]} if (par == i).any() else {})} for i, n in enumerate(names)]
    j = {'asset':{'version':'2.0','generator':'tina-avatar'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'name':'avatar','children':[1,2,3,4]},*({'name':n+'-mesh','mesh':i,'skin':0} for i, n in enumerate(('head','body','caps'))),*bones],'skins':[{'joints':[4+i for i in range(len(J))],'inverseBindMatrices':len(acc)-1,'skeleton':4}],'meshes':[{'primitives':[p]} for p in prims],'materials':mats,
         'textures':[{'extensions':{'EXT_texture_webp':{'source':i}},'sampler':0} for i in range(len(imgs))],'samplers':[{'magFilter':9729,'minFilter':9987,'wrapS':10497,'wrapT':10497}],'images':imgs,'accessors':acc,'bufferViews':views,'buffers':[{'byteLength':off}],'extensionsUsed':['EXT_texture_webp'],'extensionsRequired':['EXT_texture_webp']}
    js = json.dumps(j, separators=(',',':')).encode(); js += b' '*(-len(js) % 4); b = b''.join(bufs); d = struct.pack('<III', 0x46546C67, 2, 28+len(js)+len(b))+struct.pack('<II', len(js), 0x4E4F534A)+js+struct.pack('<II', len(b), 0x004E4942)+b
    open(f'{OUT}/avatar.glb','wb').write(d); print('avatar.glb %.1f MB, %d triangles' % (len(d)/1e6, total))
    # the camera that took the portrait, in model metres (for the comparison view)
    C = np.load('gen/photocam.npz'); M = C['rot']@C['R'].T/C['s']; pos = (-C['tr']@C['rot'])*C['s']@C['R'].T+C['t']; Rw = C['rot']@C['R'].T
    json.dump({'portrait':{'position':(pos*K).tolist(),'right':Rw[0].tolist(),'up':Rw[1].tolist(),'back':Rw[2].tolist(),'fov':float(np.degrees(2*np.arctan(C['N']/2/C['f']))),'aspect':1}, 'photo': json.load(open('gen/photo2cam.json'))}, open(f'{OUT}/cameras.json','w'), indent=1)
elif step == 'sdf':
    from scipy import ndimage as nd; from scipy.spatial import cKDTree; sys.path.insert(0,'.'); import splat
    cell = .011; pts = []
    for n in ('head','body'): m = dict(np.load(f'gen/{n}_cut.npz')); pts.append(splat.samples({**m,'P':m['P']*K}, None, per=.0045, clay=True)[0])
    p = np.vstack(pts); o = p.min(0)-.06; o[1] = p[:,1].min()-2*cell; size = np.ceil((p.max(0)+.06-o)/cell).astype(int)+1; g = np.stack(np.meshgrid(*[o[i]+np.arange(size[i])*cell for i in range(3)], indexing='ij'), -1); dist, _ = cKDTree(p).query(g.reshape(-1,3), distance_upper_bound=.13, workers=2)
    dist = np.minimum(dist, .125).reshape(size); free = dist > cell*.95; free[:,0,:] = dist[:,0,:] > cell*2; lab, _ = nd.label(free); outside = lab == lab[0,-1,0]; core = ~outside; sd = np.where(outside, dist, -nd.distance_transform_edt(core)*cell+cell*.95)
    sd = np.where(dist < cell*.95, dist*0+np.minimum(sd, dist), sd); sd = nd.gaussian_filter(sd, .8); q = np.clip(np.round(sd/.001), -127, 127).astype('i1')
    q.transpose(2,1,0).tofile(f'{OUT}/collider.bin'); json.dump({'origin':o.tolist(),'cell':cell,'size':size.tolist(),'step':.001}, open(f'{OUT}/collider.json','w')); print('collider', size, '%.0f KB' % (q.size/1024), 'inside %.1f litres' % ((sd<0).sum()*cell**3*1000))
