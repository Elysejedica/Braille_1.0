"""Évalue un lecteur sur le jeu de test d'origine (mêmes métriques que eval_learned).
python -m eval.eval_yolo <braille_segment_character_natural> [models/braille_yolo.pt]"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from eval.metrics import levenshtein


def evaluate(read_line, root, verbose=True):
    """read_line(img_bgr) -> (cells, centres_x) pour UNE ligne, dans les coordonnées de l'image."""
    tp = fp = fn = ok_cells = exact = n_img = ed = nref = 0
    for jf in sorted(glob.glob(f"{root}/character_label/org/test/*.json")):
        d = json.load(open(jf)); img = cv2.imread(jf[:-5] + ".jpg")
        if img is None:
            continue
        cells, cx = read_line(img)
        gt = sorted(((p[0][0] + p[1][0]) / 2, sh["label"]) for sh in d["shapes"] for p in [sh["points"]])
        used, line_ok = set(), True
        tol = 0.5 * np.median([abs(p[1][0] - p[0][0]) for sh in d["shapes"] for p in [sh["points"]]])
        for x, l in gt:
            j = [i for i in range(len(cx)) if i not in used and abs(cx[i] - x) < tol]
            if not j:
                fn += 1; line_ok = False; continue
            i = min(j, key=lambda i: abs(cx[i] - x)); used.add(i); tp += 1
            if cells[i] == l: ok_cells += 1
            else: line_ok = False
        fp += len(cx) - len(used)
        line_ok &= len(cx) == len(gt)
        exact += line_ok; n_img += 1
        ref = [l for _, l in gt]
        ed += levenshtein(ref, cells); nref += len(ref)
    P, R = tp / max(1, tp + fp), tp / max(1, tp + fn)
    res = dict(precision=P, rappel=R, cellules_justes=ok_cells / max(1, tp + fn),
               lignes_justes=exact / max(1, n_img), cer_cellules=ed / max(1, nref), images=n_img)
    if verbose:
        print(f"images {n_img} | détection : précision {P:.3f} rappel {R:.3f}")
        print(f"cellules lues exactement : {res['cellules_justes']:.3f} | lignes justes : {res['lignes_justes']:.3f} "
              f"| CER cellules : {res['cer_cellules']:.3f}")
    return res


if __name__ == "__main__":
    from src.detect_yolo import YoloReader
    rd = YoloReader(sys.argv[2] if len(sys.argv) > 2 else None)

    def read_line(img):
        lines, pos, _ = rd.read(img)
        cells = [c for ln in lines for c in ln if c != ""]       # sans les espaces
        cx = [p[0] for ps in pos for p in ps]
        return cells, cx
    evaluate(read_line, sys.argv[1])
