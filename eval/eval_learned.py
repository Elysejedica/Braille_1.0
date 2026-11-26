"""python -m eval.eval_learned /chemin/braille_segment_character_natural"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import cv2, numpy as np
from src.learned import LearnedReader
from eval.metrics import levenshtein

root = sys.argv[1]
ORACLE = len(sys.argv) > 2 and sys.argv[2] == 'oracle'
rd = LearnedReader(thr=float(os.environ.get("THR", 0.95)), min_dist=int(os.environ.get("MD", 29)))
ACC = {'123456','12356','2346','23456','12346','16','126','146','1456','156','1246','12456','1256','246','34','346'}
acc_ok = acc_n = 0
tp = fp = fn = dot_ok = 0
exact = n_img = 0
ed = nref = 0
bad = []
for jf in sorted(glob.glob(f"{root}/character_label/org/test/*.json")):
    d = json.load(open(jf)); img = cv2.imread(jf[:-5] + ".jpg")
    if img is None: continue
    hs = [abs(sh['points'][1][1] - sh['points'][0][1]) for sh in d['shapes']]
    ts0 = 46.0 / float(np.median(hs)) if ORACLE else None
    cells, cx, _, s = rd.read_line(img, ts0)
    gt = sorted(((p[0][0] + p[1][0]) / 2 * s, sh["label"]) for sh in d["shapes"] for p in [sh["points"]])
    used = set(); ok_line = True
    for x, l in gt:
        j = [i for i in range(len(cx)) if i not in used and abs(cx[i] - x) < 16]
        if not j:
            fn += 1; ok_line = False; continue
        i = min(j, key=lambda i: abs(cx[i] - x)); used.add(i); tp += 1
        if l in ACC:
            acc_n += 1; acc_ok += cells[i] == l
        if cells[i] == l: dot_ok += 1
        else: ok_line = False
    fp += len(cx) - len(used)
    if len(cx) != len(gt): ok_line = False
    exact += ok_line; n_img += 1
    ref = [l for _, l in gt]
    ed += levenshtein(ref, cells); nref += len(ref)
    if not ok_line: bad.append((os.path.basename(jf)[:-5], ref, cells))
P, R = tp / max(1, tp + fp), tp / max(1, tp + fn)
print(f"images {n_img} | cellules réelles {tp+fn}")
print(f"cellules d'accents (é à è ù ç â ê î ô û ë ï ü œ í ó) : {acc_ok}/{acc_n} = {acc_ok/max(1,acc_n):.3f}")
print(f"détection : précision {P:.3f}  rappel {R:.3f}")
print(f"points lus justes (sur cellules détectées) : {dot_ok/max(1,tp):.3f}")
print(f"cellules lues exactement (sur toutes) : {dot_ok/(tp+fn):.3f}")
print(f"lignes entièrement justes : {exact}/{n_img} = {exact/n_img:.3f}")
print(f"CER niveau cellule (distance d'édition) : {ed/nref:.3f}")
for b in bad[:6]: print(b)
