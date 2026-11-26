"""Entraîne le détecteur de cellules sur Natural Braille (character_label/org).
python -m train.train_sk /chemin/braille_segment_character_natural"""
import sys, os, json, glob, time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import cv2, numpy as np, joblib
from sklearn.neural_network import MLPClassifier
from src.learned import to_gray, canon, fit_height, pad_x, window_feat, H, CANON_BOX_H

rng = np.random.default_rng(0)


def load_split(root, split):
    """Images en échelle canonique (hauteur de boîte = 46 px) + centres x des cellules."""
    out = []
    for jf in sorted(glob.glob(f"{root}/character_label/org/{split}/*.json")):
        d = json.load(open(jf))
        g = cv2.imread(jf[:-5] + ".jpg")
        hs = [abs(sh["points"][1][1] - sh["points"][0][1]) for sh in d["shapes"]]
        if g is None or not hs:
            continue
        s = CANON_BOX_H / float(np.median(hs))
        gray = canon(to_gray(g), s)
        boxes = []
        for sh in d["shapes"]:
            (a, b), (c, e) = sh["points"]
            boxes.append(((a + c) / 2 * s, sh["label"]))
        out.append((gray, sorted(boxes)))
    return out


def augment(g, boxes):
    f = rng.uniform(0.88, 1.12)                       # jitter d'échelle (erreur du choix d'échelle)
    fx = f * rng.uniform(0.92, 1.08)
    g2 = cv2.resize(g, (max(16, int(g.shape[1] * fx)), max(8, int(H * f))), interpolation=cv2.INTER_LINEAR)
    g2 = fit_height(g2)
    M = np.float32([[1, 0, 0], [0, 1, rng.uniform(-3, 3)]])
    g2 = cv2.warpAffine(g2, M, (g2.shape[1], H), borderMode=cv2.BORDER_REPLICATE)
    g2 = g2.astype(np.float32) * rng.uniform(0.6, 1.4) + rng.uniform(-30, 30)
    if rng.random() < 0.5:
        g2 = cv2.GaussianBlur(g2, (0, 0), rng.uniform(0.3, 1.3))
    g2 += rng.normal(0, rng.uniform(0, 6), g2.shape)
    if rng.random() < 0.2:
        g2 = 255 - g2
    return np.clip(g2, 0, 255).astype(np.uint8), [(x * fx, l) for x, l in boxes]


def build_det(data, n_aug, neg_per_img=14):
    X, Y = [], []
    for g0, b0 in data:
        for k in range(n_aug + 1):
            g, boxes = (g0, b0) if k == 0 else augment(g0, b0)
            gp, m = pad_x(g)
            cs = np.array([x for x, _ in boxes])
            for x, _ in boxes:
                for dx in (-2, 0, 2):
                    X.append(window_feat(gp, m, x + dx)); Y.append(1)
            for _ in range(neg_per_img):
                x = rng.uniform(0, g.shape[1])
                if np.min(np.abs(cs - x)) >= 14:
                    X.append(window_feat(gp, m, x)); Y.append(0)
    return np.array(X, np.float32), np.array(Y)


if __name__ == "__main__":
    root = sys.argv[1]
    t0 = time.time()
    train = load_split(root, "train")
    print("images:", len(train), flush=True)
    if os.path.exists("/tmp/det_feats.npz"):
        z = np.load("/tmp/det_feats.npz"); Xo, Yo = z["X"], z["Y"]
    else:
        Xo, Yo = build_det(train, n_aug=3)
        np.savez("/tmp/det_feats.npz", X=Xo, Y=Yo)
    print("détecteur:", Xo.shape, "part positifs", Yo.mean().round(2), f"{time.time()-t0:.0f}s", flush=True)
    det = MLPClassifier((128,), alpha=1e-3, max_iter=int(os.environ.get('ITERS', 25)), early_stopping=True, random_state=0).fit(Xo, Yo)
    print(f"détecteur entraîné {time.time()-t0:.0f}s, val-interne {det.best_validation_score_:.3f}", flush=True)
    os.makedirs("models", exist_ok=True)
    joblib.dump({"det": det}, "models/braille_sk.joblib", compress=3)
    print("sauvé", flush=True)
