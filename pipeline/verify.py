"""Independent check: find the landmarks again in what the app renders and compare them with the portrait."""
import sys, numpy as np, cv2, mediapipe as mp
FM = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True, max_num_faces=1, min_detection_confidence=.3)
def lm(im): r = FM.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).multi_face_landmarks[0].landmark; return np.array([[l.x*im.shape[1], l.y*im.shape[0]] for l in r])
shot = cv2.imread(sys.argv[1]); W, H = shot.shape[1]-332, shot.shape[0]; s = min(W, H); x, y = (W-s)//2, (H-s)//2; a = lm(cv2.resize(shot[y:y+s, x:x+s], (1536,1536), interpolation=cv2.INTER_CUBIC)); ph = cv2.imread('views/head_full.png'); b = lm(ph)
iod = np.linalg.norm(b[473]-b[468]); e = np.linalg.norm(a-b, axis=1)/iod*100; mm = 63/100
P = {'olhos':[33,133,159,145,362,263,386,374,468,473],'sobrancelhas':[70,63,105,66,107,336,296,334,293,300],'nariz':[1,4,98,327,2,168,6,195],'boca':[61,291,0,17,13,14,37,267],'contorno':[152,148,377,176,400,172,397,58,288,234,454,10]}
print('desvio médio %.2f%% da distância entre pupilas (~%.1f mm); 95%% dos pontos abaixo de %.2f%%' % (e.mean(), e.mean()*mm, np.percentile(e,95)))
for k, i in P.items(): print('  %-13s %.2f%%  (~%.1f mm)' % (k, e[i].mean(), e[i].mean()*mm))
