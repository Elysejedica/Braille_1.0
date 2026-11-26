"""Baseline classique (OpenCV) : points -> grille -> cellules 2x3.

Hypothèses (à documenter comme limites dans le mémoire) :
 - page à peu près horizontale (pas de redressement de perspective ici)
 - une même taille de cellule sur la page
 - chaque ligne de texte contient au moins une cellule avec point en haut
"""
from dataclasses import dataclass, field
import cv2
import numpy as np


@dataclass
class Cell:
    line: int
    index: int
    dots: str                 # ex. "125"


@dataclass
class ClassicResult:
    dots_xy: np.ndarray
    spacing: float
    lines: list = field(default_factory=list)   # liste de listes de Cell (vides inclus)


def find_dots(gray, min_area=6):
    """Détecte les points via l'écart local au fond (clair OU sombre : highlight + ombre)."""
    h, w = gray.shape
    k = (int(max(h, w) / 15) // 2) * 2 + 1
    g = gray.astype(np.float32)
    dev = np.abs(g - cv2.GaussianBlur(g, (k, k), 0))
    dev = cv2.GaussianBlur(dev, (0, 0), 1.5)
    dev8 = cv2.normalize(dev, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, bw = cv2.threshold(dev8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, _, stats, cent = cv2.connectedComponentsWithStats(bw)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if len(areas) == 0:
        return np.zeros((0, 2))
    keep = areas >= min_area
    if keep.sum() == 0:
        return np.zeros((0, 2))
    med = np.median(areas[keep])
    keep &= (areas > 0.3 * med) & (areas < 3.5 * med)
    return cent[1:][keep]


def estimate_spacing(pts):
    """Espacement intra-cellule d = médiane de la distance au plus proche voisin."""
    n = len(pts)
    if n < 2:
        return 0.0
    nn = []
    for i in range(0, n, 1000):
        blk = pts[i:i + 1000]
        D = np.linalg.norm(blk[:, None, :] - pts[None, :, :], axis=2)
        D[D == 0] = np.inf
        nn.append(D.min(axis=1))
    return float(np.median(np.concatenate(nn)))


def _group_lines(pts, d):
    order = np.argsort(pts[:, 1])
    lines, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if pts[b, 1] - pts[a, 1] > 1.8 * d:
            lines.append(cur); cur = []
        cur.append(b)
    lines.append(cur)
    return [pts[l] for l in lines]


def _cluster_cols(pts, d):
    xs = pts[np.argsort(pts[:, 0])]
    cols, cur = [], [xs[0]]
    for p in xs[1:]:
        if p[0] - np.mean([q[0] for q in cur]) > 0.4 * d:
            cols.append(np.array(cur)); cur = []
        cur.append(p)
    cols.append(np.array(cur))
    return cols


def _decode_line(pts, d, p, x0):
    """Assigne chaque point à (cellule k, point 1..6). Retourne ({k: set}, échantillons de p).
    x0 = x de la colonne gauche de la 1re cellule (marge gauche globale de la page)."""
    ytop = pts[:, 1].min()
    cols = _cluster_cols(pts, d)
    cells, samples = {}, []
    L, k = x0, 0
    for col in cols:
        cx = col[:, 0].mean()
        if True:
            off = cx - L
            if abs(off) < 0.4 * d:
                side = 0
            elif abs(off - d) < 0.4 * d:
                side = 1
            else:
                n = max(1, int(round(off / p)))
                r = off - n * p
                if abs(r) <= 0.5 * d:
                    side = 0; k += n; L = cx
                    if n == 1:
                        samples.append(off)
                else:
                    side = 1; k += n; L = cx - d
        for x, y in col:
            row = int(np.clip(round((y - ytop) / d), 0, 2))
            cells.setdefault(k, set()).add(row + 1 + 3 * side)
    return cells, samples


def detect_classic(gray, p_ratio=2.4):
    pts = find_dots(gray)
    if len(pts) < 2:
        return ClassicResult(pts, 0.0, [])
    d = estimate_spacing(pts)
    lines_pts = _group_lines(pts, d)
    p = p_ratio * d
    x0 = min(_cluster_cols(lp, d)[0][:, 0].mean() for lp in lines_pts)
    samples = []
    for lp in lines_pts:
        samples += _decode_line(lp, d, p, x0)[1]
    if len(samples) >= 5:
        p = float(np.median(samples))
    lines = []
    for li, lp in enumerate(lines_pts):
        cells, _ = _decode_line(lp, d, p, x0)
        kmax = max(cells)
        lines.append([Cell(li, k, "".join(map(str, sorted(cells.get(k, [])))))
                      for k in range(kmax + 1)])
    return ClassicResult(pts, d, lines)
