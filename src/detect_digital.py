"""Lecture du braille "numérique" (image de cellules dessinées : points pleins = 1,
cercles vides = 0), comme dans les tableaux de référence.

Principe : on cherche TOUS les cercles (pleins ET vides), on les regroupe en
cellules 2x3 (6 cercles voisins), puis on lit pour chacun des 6 emplacements
s'il est rempli. Numérotation : colonne gauche 1-2-3, colonne droite 4-5-6.
"""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class DCell:
    dots: str            # ex. "125"
    center: tuple        # (x, y)
    d: float             # espacement des points


def _circles(gray):
    ink = (gray < 215).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(ink, connectivity=8)
    c = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if w < 5 or h < 5 or not (0.75 < w / h < 1.33):
            continue
        if not (0.12 < a / (w * h) < 0.97):
            continue
        c.append((cen[i][0], cen[i][1], (w + h) / 2.0))
    if not c:
        return np.zeros((0, 3))
    c = np.array(c)
    # taille la plus fréquente = taille des points
    vals, cnt = np.unique(np.round(c[:, 2] / 2) * 2, return_counts=True)
    mode = vals[np.argmax(cnt)]
    return c[(c[:, 2] > 0.75 * mode) & (c[:, 2] < 1.3 * mode)]


def _nn_spacing(xy):
    D = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    D[D == 0] = np.inf
    return float(np.median(D.min(axis=1)))


def _components(xy, thr):
    n = len(xy)
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    D = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    for i in range(n):
        for j in range(i + 1, n):
            if D[i, j] <= thr:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def detect_digital(img_bgr):
    """Retourne (cells, diag). cells = liste de DCell (ordre non trié)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    circ = _circles(gray)
    if len(circ) < 6:
        return [], {"circles": len(circ), "groups": 0}
    xy = circ[:, :2]
    d = _nn_spacing(xy)
    groups = [g for g in _components(xy, 1.2 * d) if len(g) == 6]
    if not groups:
        return [], {"circles": len(circ), "groups": 0}

    # remplissage : intérieur sombre (plein) ou clair (vide)
    inner = []
    for g in groups:
        for i in g:
            x, y, s = circ[i]
            r = max(1, int(0.3 * s))
            patch = gray[int(y) - r:int(y) + r + 1, int(x) - r:int(x) + r + 1]
            inner.append(float(patch.mean()))
    inner = np.array(inner)
    if np.ptp(inner) > 60:
        t, _ = cv2.threshold(inner.astype(np.uint8).reshape(-1, 1), 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # milieu entre le groupe "plein" (sombre) et le groupe "vide" (clair)
        thr = (inner[inner <= t].mean() + inner[inner > t].mean()) / 2
    else:
        thr = 190
    k = 0
    cells = []
    for g in groups:
        pts = []
        for i in g:
            pts.append((circ[i][0], circ[i][1], inner[k] < thr)); k += 1
        xs = np.array([p[0] for p in pts]); ymed = None
        mid = (xs.min() + xs.max()) / 2
        dots = []
        for side, cond in ((0, xs <= mid), (1, xs > mid)):
            col = sorted([p for p, c in zip(pts, cond) if c], key=lambda p: p[1])
            if len(col) != 3:
                dots = None; break
            for row, p in enumerate(col):
                if p[2]:
                    dots.append(row + 1 + 3 * side)
        if dots is None:
            continue
        cx = float(np.mean([p[0] for p in pts])); cy = float(np.mean([p[1] for p in pts]))
        cells.append(DCell("".join(map(str, sorted(dots))), (cx, cy), d))
    return cells, {"circles": len(circ), "groups": len(groups), "d": d}


def cells_to_lines(cells):
    """Range les cellules en lignes triées par x. Un grand écart horizontal
    (multiple du pas de cellule) = une ou plusieurs cellules vides (espaces)."""
    if not cells:
        return []
    d = cells[0].d
    cells = sorted(cells, key=lambda c: c.center[1])
    lines, cur = [], [cells[0]]
    for c in cells[1:]:
        if c.center[1] - np.mean([q.center[1] for q in cur]) > 2.0 * d:
            lines.append(cur); cur = []
        cur.append(c)
    lines.append(cur)
    out = []
    for ln in lines:
        ln = sorted(ln, key=lambda c: c.center[0])
        xs = [c.center[0] for c in ln]
        diffs = np.diff(xs)
        # pas de cellule = écarts les plus petits de la ligne (~2.4 d)
        pitch = np.median(diffs[diffs <= 1.3 * diffs.min()]) if len(diffs) else 0
        row = [ln[0].dots]
        for a, b in zip(ln[:-1], ln[1:]):
            n_missing = int(round((b.center[0] - a.center[0]) / pitch)) - 1 if pitch else 0
            row += [""] * max(0, n_missing)
            row.append(b.dots)
        out.append(row)
    return out
