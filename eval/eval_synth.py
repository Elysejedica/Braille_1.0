"""Évalue la lecture (cellules + espaces) sur le jeu synthétique de validation, PAR STYLE.
python -m eval.eval_synth <dossier synth> [poids.pt]        # sans poids : test "oracle" du regroupement lignes/espaces"""
import sys, os, json, glob, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from eval.metrics import levenshtein
from src.detect_yolo import boxes_to_lines


def flat(lines):
    return [c for ln in lines for c in ln + ["\n"]]


def evaluate_synth(read_lines, root, split="val", verbose=True):
    by = collections.defaultdict(lambda: [0, 0, 0, 0])      # lignes ok, lignes, erreurs d'édition, cellules
    for gj in sorted(glob.glob(f"{root}/gt/{split}/*.json")):
        gt = json.load(open(gj, encoding="utf-8"))
        name = os.path.basename(gj)[:-5]
        pred = read_lines(f"{root}/images/{split}/{name}.jpg", gt)
        st = by[gt["style"]]
        st[1] += len(gt["lines"]); st[3] += sum(len(l) for l in gt["lines"])
        st[0] += sum(a == b for a, b in zip(pred, gt["lines"])) if len(pred) == len(gt["lines"]) else 0
        st[2] += levenshtein(flat(gt["lines"]), flat(pred))
    if verbose:
        print(f"{'style':18s} lignes exactes   erreur cellules (CER)")
        for k, v in sorted(by.items()):
            print(f"{k:18s} {v[0]:4d}/{v[1]:<4d} {v[0]/max(1,v[1]):5.0%}     {v[2]/max(1,v[3]):.3f}")
    return {k: (v[0] / max(1, v[1]), v[2] / max(1, v[3])) for k, v in by.items()}


if __name__ == "__main__":
    root = sys.argv[1]
    if len(sys.argv) > 2:
        from src.detect_yolo import YoloReader
        rd = YoloReader(sys.argv[2])
        read = lambda path, gt: rd.read(cv2.imread(path))[0]
    else:                                                    # oracle : vraies boîtes -> regroupement
        def read(path, gt):
            dets = [(x0, y0, x1, y1, int(c), 1.0) for x0, y0, x1, y1, c in gt["boxes"]]
            return boxes_to_lines(dets)[0]
    evaluate_synth(read, root)
