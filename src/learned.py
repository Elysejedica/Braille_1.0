"""Lecteur appris (scikit-learn) pour lignes de braille en photo.

1) normalisation : image -> gris, hauteur 60 px
2) détecteur de cellules : fenêtre glissante 48x64, HOG -> proba "une cellule est centrée ici"
3) classifieur des 6 points : HOG de la fenêtre centrée -> 6 sorties (point i allumé ?)
HOG (gradients non signés) = peu sensible à la polarité (points clairs/sombres).
"""
import os
import cv2
import numpy as np

H = 60
WIN_W, WIN_H = 48, 64
from skimage.feature import hog as _hog


CANON_BOX_H = 46.0                       # hauteur de boîte de cellule canonique (px)
SCALES = [0.85, 0.92, 1.0, 1.08, 1.17, 1.27]   # échelles testées à la lecture (90 % des images : 0.85-1.2)


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def fit_height(r):
    """Recadre/complète verticalement (centre) pour obtenir exactement H lignes."""
    nh = r.shape[0]
    if nh > H:
        top = (nh - H) // 2
        return r[top:top + H]
    if nh < H:
        pt = (H - nh) // 2
        return cv2.copyMakeBorder(r, pt, H - nh - pt, 0, 0, cv2.BORDER_REPLICATE)
    return r


def canon(g, total_scale):
    """Gris -> image canonique (échelle `total_scale`, hauteur 60)."""
    nh, nw = max(8, int(round(g.shape[0] * total_scale))), max(8, int(round(g.shape[1] * total_scale)))
    r = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA if total_scale < 1 else cv2.INTER_LINEAR)
    return fit_height(r)


def norm_gray(img):
    """BGR/gris -> gris uint8 de hauteur 60. Retourne (gris, échelle)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = H / g.shape[0]
    g = cv2.resize(g, (max(8, int(round(g.shape[1] * s))), H),
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return g, s


def pad_x(g, m=WIN_W // 2 + 2):
    return cv2.copyMakeBorder(g, 2, 2, m, m, cv2.BORDER_REPLICATE), m


def window_feat(gp, m, xc):
    x0 = int(np.clip(int(round(xc)) + m - WIN_W // 2, 0, gp.shape[1] - WIN_W))
    w = gp[:, x0:x0 + WIN_W]
    return _hog(w, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def scan(g, step=2):
    """Features de toutes les fenêtres le long de la ligne."""
    gp, m = pad_x(g)
    xs = np.arange(0, g.shape[1], step)
    return xs, np.stack([window_feat(gp, m, x) for x in xs])


def nms_1d(xs, p, thr, min_dist):
    order = np.argsort(-p)
    keep = []
    for i in order:
        if p[i] < thr:
            break
        if all(abs(xs[i] - xs[j]) >= min_dist for j in keep):
            keep.append(i)
    return sorted(keep, key=lambda i: xs[i])


# --- lecture des 6 emplacements de points (géométrie mesurée sur les cellules "123456") ---
SLOTS = [(-8, -17), (-8, 0), (-8, 16), (8, -17), (8, 0), (8, 16)]   # (dx, dy) / centre de cellule
YC0 = 31          # ordonnée supposée du centre de cellule (hauteur 60)
PS = 28           # taille du patch
PAD = 24


def pad_xy(g):
    return cv2.copyMakeBorder(g, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)


def slot_feat(gp, x, y):
    """Features d'un patch PSxPS centré (x, y) (coordonnées de g, gp = pad_xy(g))."""
    x0 = int(round(x)) + PAD - PS // 2
    y0 = int(round(y)) + PAD - PS // 2
    x0 = int(np.clip(x0, 0, gp.shape[1] - PS)); y0 = int(np.clip(y0, 0, gp.shape[0] - PS))
    p = gp[y0:y0 + PS, x0:x0 + PS]
    h = _hog(p, orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2),
             block_norm="L2-Hys", feature_vector=True)
    q = p.astype(np.float32)
    q = (q - q.mean()) / (q.std() + 8.0)
    r = cv2.resize(q, (12, 12), interpolation=cv2.INTER_AREA).ravel()
    return np.concatenate([h, r]).astype(np.float32)


def cell_slot_feats(gp, xc, yc=YC0):
    return np.stack([slot_feat(gp, xc + dx, yc + dy) for dx, dy in SLOTS])


class LearnedReader:
    def __init__(self, path=None, thr=0.95, min_dist=29):
        import joblib
        path = path or os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                    "models", "braille_sk.joblib")
        m = joblib.load(path)
        self.det, self.dots = m["det"], m.get("dots")
        self.slots = m.get("slots")
        self.thr, self.min_dist = thr, min_dist

    OFFS = [(dx, dy) for dx in (-3, 0, 3) for dy in (-6, -3, 0, 3, 6)]

    def _read_cell(self, gq, xc):
        """Lit les 6 points en testant de petits décalages (x, y) ; garde l'alignement
        pour lequel le classifieur est le plus sûr de lui."""
        F = np.concatenate([cell_slot_feats(gq, xc + dx, YC0 + dy) for dx, dy in self.OFFS])
        P = self.slots.predict_proba(F)[:, 1].reshape(len(self.OFFS), 6)
        conf = np.log(np.maximum(P, 1 - P) + 1e-6).sum(axis=1)
        p = P[int(np.argmax(conf))]
        return "".join(str(k + 1) for k in range(6) if p[k] > 0.5)

    def read_line(self, img, ts=None):
        """Retourne (cells, centres_x, confiances, échelle). Teste plusieurs échelles et garde
        celle où le détecteur est le plus net (somme des probabilités des pics)."""
        g0 = to_gray(img)
        best = None
        for sg in ([] if ts is not None else SCALES):
            t_ = sg * H / g0.shape[0]
            g_ = canon(g0, t_)
            xs_, F_ = scan(g_, step=4)
            p_ = self.det.predict_proba(F_)[:, 1]
            kp = nms_1d(xs_, p_, self.thr, self.min_dist)
            score = 0.0
            if kp and self.slots is not None:
                gq_ = pad_xy(g_)
                Fq = np.concatenate([cell_slot_feats(gq_, xs_[i]) for i in kp])
                P = self.slots.predict_proba(Fq)[:, 1].reshape(-1, 6)
                c = np.exp(np.log(np.maximum(P, 1 - P) + 1e-6).mean(axis=1))
                score = float((p_[kp] * c).sum())
            if best is None or score > best[0]:
                best = (score, t_, g_)
        if ts is not None:
            g = canon(g0, ts)
        else:
            score, ts, g = best
        xs, F = scan(g, step=2)
        p = self.det.predict_proba(F)[:, 1]
        keep = nms_1d(xs, p, self.thr, self.min_dist)
        if not keep:
            return [], [], [], ts
        if self.slots is not None:
            gq = pad_xy(g)
            cells = [self._read_cell(gq, xs[i]) for i in keep]
        else:
            gp, m = pad_x(g)
            feats = np.stack([window_feat(gp, m, xs[i]) for i in keep])
            d = self.dots.predict(feats)
            cells = ["".join(str(k + 1) for k in range(6) if row[k]) for row in d]
        return cells, [float(xs[i]) for i in keep], [float(p[i]) for i in keep], ts


def _dummy():
    pass


def insert_spaces(cells, cx):
    """Grand écart entre deux cellules = cellule(s) vide(s) = espace(s)."""
    if len(cx) < 2:
        return cells
    diffs = np.diff(cx)
    pitch = np.median(diffs[diffs <= 1.3 * diffs.min()])
    out = [cells[0]]
    for i in range(1, len(cells)):
        from .detect_yolo import n_spaces
        out += [""] * (1 if n_spaces(diffs[i - 1], pitch) else 0)
        out.append(cells[i])
    return out
