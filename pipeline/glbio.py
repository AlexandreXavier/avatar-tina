"""Minimal GLB reader/writer (positions, normals, uvs, indices, images)."""
import json, struct, io, numpy as np
from PIL import Image
T = {5120:'i1',5121:'u1',5122:'i2',5123:'u2',5125:'u4',5126:'f4'}; N = {'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
def load(path):
    d = open(path,'rb').read(); n = struct.unpack('<I', d[12:16])[0]; j = json.loads(d[20:20+n]); b = d[28+n:]
    def acc(i):
        a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; k = N[a['type']]
        o = v.get('byteOffset',0)+a.get('byteOffset',0)
        return np.frombuffer(b, T[a['componentType']], a['count']*k, o).reshape(-1, k) if k > 1 else np.frombuffer(b, T[a['componentType']], a['count'], o)
    p = j['meshes'][0]['primitives'][0]; A = p['attributes']
    q = j['nodes'][0].get('rotation', [0,0,0,1]); x,y,z,w = q
    R = np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    def img(t):
        v = j['bufferViews'][j['images'][j['textures'][t]['source']]['bufferView']]; o = v.get('byteOffset',0)
        return Image.open(io.BytesIO(b[o:o+v['byteLength']])).convert('RGB')
    m = j['materials'][0]; pb = m['pbrMetallicRoughness']
    tex = {k: img(t['index']) for k, t in (('color', pb.get('baseColorTexture')), ('mr', pb.get('metallicRoughnessTexture')), ('normal', m.get('normalTexture'))) if t}
    return dict(P=(acc(A['POSITION'])@R.T).astype('f4'), N=(acc(A['NORMAL'])@R.T).astype('f4'), UV=acc(A['TEXCOORD_0']).copy(), F=acc(p['indices']).reshape(-1,3).astype('u4'), tex=tex)
