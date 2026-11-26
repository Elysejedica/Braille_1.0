"""Décodage d'une ligne de points en cellules par AJUSTEMENT DE GRILLE (sans hypothèse sur la 1re colonne
ni sur le rapport pas de cellule / espacement des points).

Entrée : centres (x, y) des points d'UNE ligne. Sortie : liste de cellules ("125", "", ...) avec espaces.
1. colonnes = groupes de x ; dx = écart typique entre les 2 colonnes d'une cellule
2. pas de cellule p = dx + écart typique « entre cellules »
3. phase : on teste chaque colonne comme colonne gauche et on garde la grille qui explique le plus de colonnes
4. lignes de points (3 rangées) par la médiane des écarts verticaux
"""
import numpy as np


def _clusters(v, tol):
    v = np.sort(np.asarray(v, float))
    out = [[v[0]]]
    for a in v[1:]:
        if a - np.mean(out[-1]) > tol:
            out.append([a])
        else:
            out[-1].append(a)
    return np.array([np.mean(c) for c in out])


def decode_line(pts, d=None):
    """pts : (N,2) tableau. d : espacement des points (sinon estimé). -> (cells, info)"""
    pts = np.asarray(pts, float)
    ys = _clusters(pts[:, 1], 0.35 * (d or 8))
    # d = écart vertical médian entre rangées voisines (sinon donné)
    dy = float(np.median(np.diff(ys))) if len(ys) > 1 else (d or 8.0)
    d = d or dy
    xs = _clusters(pts[:, 0], 0.4 * d)
    gaps = np.diff(xs)
    intra = gaps[(gaps > 0.6 * d) & (gaps < 1.4 * d)]
    dx = float(np.median(intra)) if len(intra) else d
    inter = gaps[(gaps > 1.3 * dx) & (gaps < 2.3 * dx)]
    p = dx + (float(np.median(inter)) if len(inter) else 1.4 * dx)
    tol = 0.3 * dx

    def fit(phi):
        r = np.mod(xs - phi, p)
        r = np.minimum(r, p - r)
        r2 = np.abs(np.mod(xs - phi - dx, p))
        r2 = np.minimum(r2, p - r2)
        return int(np.sum((r < tol) | (r2 < tol)))

    cands = np.concatenate([xs, xs - dx])
    best = max(cands, key=lambda c: (fit(c), -abs(c - xs[0])))
    phi = best
    # recale phi sur la première colonne gauche réellement observée
    k_all = np.round((xs - phi) / p).astype(int)
    kmin = k_all.min()
    ytop = ys[0]
    cells = {}
    for x, y in pts:
        off = x - phi
        k = int(np.floor(off / p + (dx * 0.5) / p + 0.5 - 0.5 + 1e-9)) if False else int(round(off / p))
        rem = off - k * p
        side = 0 if abs(rem) <= abs(rem - dx) else 1
        if side == 1:
            k = int(round((off - dx) / p))
        row = int(np.clip(round((y - ytop) / dy), 0, 2))
        cells.setdefault(k, set()).add(row + 1 + 3 * side)
    k0, k1 = min(cells), max(cells)
    out = ["".join(map(str, sorted(cells.get(k, [])))) for k in range(k0, k1 + 1)]
    return out, {"d": d, "dx": dx, "p": p, "phi": float(phi), "fit": f"{fit(phi)}/{len(xs)}"}


# ---------------------------------------------------------------------------
# Décodage séquentiel : tolère des espaces qui NE sont PAS un multiple du pas de cellule
# (texte rendu avec des espaces plus étroits qu'une cellule).
# Chaque colonne est interprétée comme : colonne droite de la même cellule, colonne gauche/droite d'une des
# cellules suivantes, avec éventuellement une ou deux largeurs d'espace `s` en plus.
# ---------------------------------------------------------------------------
def _parse(xs, p, dx, s, init_side, lam=0.6, mu=1.5):
    """-> (liste de (side, n_cellules_ajoutées, m_espaces), erreur totale)."""
    out, err = [(init_side, 0, 0)], 0.0
    side_p = init_side
    for g in np.diff(xs):
        best = None
        for n in range(0, 4):
            for side_new in (0, 1):
                if n == 0 and not (side_p == 0 and side_new == 1):
                    continue
                for m in ((0,) if n == 0 else (0, 1, 2)):
                    exp = (dx if n == 0 else n * p + side_new * dx - side_p * dx) + m * s
                    cost = abs(g - exp) + lam * m + mu * max(0, n - 1) * (1 if m == 0 else 0)
                    if best is None or cost < best[0]:
                        best = (cost, side_new, n, m, abs(g - exp))
        out.append((best[1], best[2], best[3])); err += best[4] + (best[0] - best[4])
        side_p = best[1]
    return out, err


def decode_line_seq(pts):
    """pts : centres des points d'UNE ligne -> (cells, info). Les espaces apparaissent comme ''."""
    pts = np.asarray(pts, float)
    ys = _clusters(pts[:, 1], 3.0)
    dy = float(np.median(np.diff(ys))) if len(ys) > 1 else 8.0
    xs = _clusters(pts[:, 0], 0.4 * dy)
    gaps = np.diff(xs)
    intra = gaps[(gaps > 0.7 * dy) & (gaps < 1.3 * dy)]
    dx = float(np.median(intra)) if len(intra) else dy
    inter = gaps[(gaps > 1.4 * dx) & (gaps < 2.0 * dx)]
    p = dx + (float(np.median(inter)) if len(inter) else 1.5 * dx)
    best = None
    for s in np.arange(0.0, p, 0.25):                     # largeur d'un espace (inconnue) : on la cherche
        for init in (0, 1):
            seq, err = _parse(xs, p, dx, s, init)
            if best is None or err < best[0]:
                best = (err, s, init, seq)
    err, s, init, seq = best
    ytop = ys[0]
    col_cells = {}
    k, cells_idx, spaces_before = 0, [], []
    for i, (side, n, m) in enumerate(seq):
        if i > 0:
            k += n
        spaces_before.append(m if i > 0 else 0)
        cells_idx.append((k, side))
    cells, order = {}, []
    for (k, side), x, m in zip(cells_idx, xs, spaces_before):
        for X, Y in pts[np.abs(pts[:, 0] - x) < 0.4 * dy]:
            row = int(np.clip(round((Y - ytop) / dy), 0, 2))
            cells.setdefault(k, set()).add(row + 1 + 3 * side)
        if m and (not order or order[-1] != ("sp", k)):
            order.append(("sp", k))
    out, kprev = [], None
    spaces_at = {k for kind, k in order}
    for k in range(min(cells), max(cells) + 1):
        if k in spaces_at:
            out.append("")
        if k in cells:
            out.append("".join(map(str, sorted(cells[k]))))
    return out, {"dx": dx, "dy": dy, "p": p, "s": float(s), "err": round(float(err), 1), "init_side": init}
