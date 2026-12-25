import sys, json, numpy as np, cv2, mediapipe as mp
fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True, max_num_faces=1, min_detection_confidence=0.3)
out = {}
for name, path in [a.split('=') for a in sys.argv[1:]]:
    im = cv2.imread(path); h, w = im.shape[:2]
    pad = int(0.35*max(h, w)); big = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    H, W = big.shape[:2]
    r = fm.process(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
    if not r.multi_face_landmarks: print(name, 'no face'); continue
    p = np.array([[l.x*W-pad, l.y*H-pad, l.z*W] for l in r.multi_face_landmarks[0].landmark])
    out[name] = p.tolist()
    e = p[263,:2]-p[33,:2]; iod = np.linalg.norm(p[473,:2]-p[468,:2])
    print(name, w, h, 'iris dist %.1f' % iod, 'roll %.1f' % np.degrees(np.arctan2(e[1], e[0])),
          'face w/iod %.3f' % (np.linalg.norm(p[454,:2]-p[234,:2])/iod), 'nose-chin/iod %.3f' % (np.linalg.norm(p[152,:2]-p[1,:2])/iod),
          'mouth w/iod %.3f' % (np.linalg.norm(p[291,:2]-p[61,:2])/iod), 'brow-chin/iod %.3f' % (np.linalg.norm(p[152,:2]-p[9,:2])/iod))
json.dump(out, open('landmarks.json', 'w'))
