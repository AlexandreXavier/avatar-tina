"""poses.py: everyday poses for the avatar. Arms by inverse kinematics (where the wrist goes), the rest by angles. Writes public/models/poses.json."""
import numpy as np, json; from scipy.spatial.transform import Rotation as Rot
Z = np.load('gen/rig_free.npz'); NAME = list(Z['names']); PAR = Z['parents']; J = Z['joints']; ix = NAME.index; unit = lambda v: np.asarray(v,float)/np.linalg.norm(v); E = lambda **a: Rot.from_euler('YXZ', [a.get('y',0), a.get('x',0), a.get('z',0)], degrees=True)
def frame(d, n): d = unit(d); n = unit(n-d*(n@d)); return np.stack([d, n, np.cross(d, n)], 1)
REST = {}                                                                                # where fingers and palm point at rest
for s, side in (('L',1),('R',-1)):
    H = Z['body_P'][(Z['body_part'] == side) & (Z['body_P'][:,1] < .80)]; tip = H[H[:,1] < .735].mean(0); c = H-H.mean(0); ax = np.linalg.svd(c, full_matrices=False)[2][2]; ax *= -np.sign(ax[0]*side); REST[s] = (unit(tip-J[ix('hand'+s)]), ax); print('mão', s, REST[s][0].round(2), REST[s][1].round(2))
def build(p):
    """p: root (metres), rot {bone: Rotation about the body axes, relative to its parent}, arms {side: (wrist target relative to the chest at rest, elbow direction, hand Rotation relative to the forearm)}"""
    G = {}; pos = {}
    def world(b):
        if b in G: return
        i = ix(b); q = PAR[i]
        if q < 0: G[b] = p.get('rot',{}).get(b, Rot.identity()); pos[b] = J[i]+np.array(p.get('root',(0,0,0))); return
        a = NAME[q]; world(a); pos[b] = pos[a]+G[a].apply(J[i]-J[q]); G[b] = G[a]*p.get('rot',{}).get(b, Rot.identity())
    for b in NAME: world(b)
    for s, side in (('L',1),('R',-1)):
        if s not in p.get('arms',{}): continue
        T, pole, hand = p['arms'][s]; a, f, h = 'arm'+s, 'fore'+s, 'hand'+s; S0, E0, W0 = J[ix(a)], J[ix(f)], J[ix(h)]; l1, l2 = np.linalg.norm(E0-S0), np.linalg.norm(W0-E0)
        c = G['chest']; T = pos['chest']+c.apply(np.array(T)-J[ix('chest')]) if len(T) == 3 else np.array(T[:3]); S = pos[a]; d = T-S; L = min(np.linalg.norm(d), (l1+l2)*.997); d = unit(d); pole = c.apply(unit(pole)); k = (l1*l1+L*L-l2*l2)/(2*L); e = S+d*k+unit(pole-d*(pole@d))*np.sqrt(max(l1*l1-k*k, 0)); w = S+d*L
        n0 = np.cross(E0-S0, W0-E0); n1 = np.cross(e-S, w-e); G[a] = Rot.from_matrix(frame(e-S, n1)@frame(E0-S0, n0).T); G[f] = Rot.from_matrix(frame(w-e, n1)@frame(W0-E0, n0).T); 
        if isinstance(hand, tuple):                                                        # (fingers, palm) in the frame of the chest; the forearm takes half of the twist
            H = c*Rot.from_matrix(frame(hand[0], hand[1])@frame(*REST[s]).T); q = (G[f].inv()*H).as_rotvec(); ax = unit(W0-E0); full = (G[f].inv()*H).as_quat(); tw = 2*np.arctan2(full[:3]@ax, full[3]); tw = (tw+np.pi)%(2*np.pi)-np.pi; print('   punho', s, 'torção', round(np.degrees(tw)), 'dobra', round(np.degrees(np.linalg.norm((Rot.from_rotvec(-ax*tw)*Rot.from_quat(full)).as_rotvec())))); G[f] = G[f]*Rot.from_rotvec(ax*tw*.55); G[h] = H
        else: G[h] = G[f]*hand
        pos[f], pos[h] = e, w
    return G, pos
def skin(part, G, pos):
    P, W = Z[part+'_P'], Z[part+'_W']; out = np.zeros_like(P)
    for i, b in enumerate(NAME): m = W[:,i] > 0; out[m] += W[m,i][:,None]*(G[b].apply(P[m]-J[i])+pos[b])
    return out
down = lambda s, x=.225, y=.845, z=.06: ((s*x, y, z), (s*.35, 0, -1), Rot.identity())
hip = lambda s: ((s*.208, .985, -.005), (s, -.15, -.75), ((-s*.42, -.42, .80), (-s*.88, .1, -.42)))
lap = lambda s: ((s*.150, .985, .235), (s, -.35, -.6), ((-s*.16, -.16, 1), (-s*.12, -1, -.1)))
POSES = {
 'pe':      ('De pé', {}),
 'descontraida': ('Descontraída', {'root':(-.018,0,0), 'rot':{'hips':E(z=2.5,y=4),'spine':E(z=-2.5,y=-2),'chest':E(z=-2,y=-2),'thighL':E(x=-13,z=3.5,y=10),'shinL':E(x=17),'footL':E(x=-4,z=-4),'thighR':E(z=-3),'footR':E(z=1)}, 'arms':{'R':hip(-1),'L':down(1,.232,.85,.075)}}),
 'cintura': ('Mãos na cintura', {'rot':{'thighL':E(z=3.5),'thighR':E(z=-3.5),'footL':E(z=-3.5),'footR':E(z=3.5)}, 'arms':{'R':hip(-1),'L':hip(1)}}),
 'abertos': ('Braços abertos', {'arms':{'R':((-.535,1.075,.07),(-.2,-.3,-1),((-.95,-.3,.12),(.2,-.75,.6))),'L':((.535,1.075,.07),(.2,-.3,-1),((.95,-.3,.12),(-.2,-.75,.6)))}}),
 'andar':   ('A andar', {'rot':{'hips':E(y=5),'spine':E(y=-4,x=1),'chest':E(y=-5,x=1),'thighL':E(x=-21),'shinL':E(x=7),'footL':E(x=4),'thighR':E(x=15),'shinR':E(x=16),'footR':E(x=6)}, 'arms':{'L':((.235,.87,-.10),(.4,0,-1),E()),'R':((-.225,.90,.20),(-.5,0,-1),E())}}),
 'acenar':  ('Acenar', {'rot':{'chest':E(z=1.5)}, 'arms':{'R':((-.40,1.435,.115),(-.75,-1,-.15),((-.12,1,.05),(.1,0,1))),'L':down(1)}}),
 'sentada': ('Sentada', {'root':(0,-.372,-.02), 'rot':{'thighL':E(x=-84,y=7),'shinL':E(x=82,z=-1),'footL':E(x=2),'thighR':E(x=-84,y=-7),'shinR':E(x=82,z=1),'footR':E(x=2),'spine':E(x=2),'chest':E(x=2)}, 'arms':{'R':lap(-1),'L':lap(1)}}),
}
if __name__ == '__main__':
    import sys; out = {}; STOOL = {}
    for k, (label, p) in POSES.items():
        G, pos = build(p); V = np.vstack([skin(q, G, pos) for q in ('body','caps')]); low = V[:,1].min(); root = np.array(p.get('root',(0,0,0)), float); root[1] -= low; V[:,1] -= low
        out[k] = {'name':label, 'root':root.round(4).tolist(), 'q':{b:((G[NAME[PAR[i]]].inv()*G[b]) if PAR[i] >= 0 else G[b]).as_quat().round(6).tolist() for i, b in enumerate(NAME)}}
        if k == 'sentada': seat = V[(V[:,1] > .25) & (np.hypot(V[:,0], V[:,2]-.035) < .15)]; cols = {}; [cols.__setitem__(c, min(cols.get(c, 9), y)) for c, y in zip(map(tuple, (seat[:,[0,2]]/.02).astype(int)), seat[:,1])]; h = float(np.quantile(list(cols.values()), .30)); out[k]['stool'] = {'x':0, 'z':.035, 'r':.165, 'h':round(h,3)}; print('banco', out[k]['stool'], 'mínimo do corpo', round(seat[:,1].min(),3))
    json.dump({'bones':[{'name':n,'parent':int(PAR[i]),'at':J[i].round(4).tolist()} for i, n in enumerate(NAME)], 'poses':out}, open('../public/models/poses.json','w'), ensure_ascii=False, separators=(',',':'))
