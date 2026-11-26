"""Générateur de braille SYNTHÉTIQUE multi-styles, au format YOLO (63 classes = motifs de points).

But : apprendre au détecteur à lire du braille quel que soit le rendu, et corriger le déséquilibre du dataset
réel (cellules accentuées rares) en tirant les 63 motifs de façon équilibrée.

Styles : white_on_dark (points blancs sur fond sombre, cadre, comme une capture d'écran), dark_on_light,
outline_table (points pleins + cercles vides, comme les tableaux), embossed (relief, ombre portée selon l'angle
de lumière), dark_dots_color (points sombres sur fond coloré, comme certaines photos du dataset).
Géométrie variable : espacement, points plus ou moins gros, colonnes étirées, espaces PLUS ÉTROITS qu'une cellule
(ou cellule vide entière), 1 ligne recadrée ou page de plusieurs lignes. Puis éclairage, flou, bruit, JPEG.

python train/synth_dataset.py --out /content/synth --n_train 3000 --n_val 400
"""
import os, sys, json, argparse
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.alphabets import encode
from src.translate import dots_to_label, label_to_dots
from tests.test_langid import S

ALL_CELLS = [label_to_dots(i) for i in range(1, 64)]
STYLES = ["white_on_dark", "dark_on_light", "outline_table", "embossed", "dark_dots_color"]


# ---------------------------------------------------------------- contenu
def make_line_cells(rng, max_cells):
    r = rng.random()
    if r < 0.40:                                           # vraies phrases (19 langues, accents compris)
        lang = list(S)[rng.integers(len(S))]
        sent = S[lang][rng.integers(len(S[lang]))].split()
        a = int(rng.integers(0, max(1, len(sent))))
        cells = encode(" ".join(sent[a:a + int(rng.integers(1, 6))]), lang)
    elif r < 0.50:                                         # nombres
        cells = encode(str(int(rng.integers(0, 10 ** int(rng.integers(1, 6))))), "fr")
    else:                                                  # mots aléatoires, 63 motifs ÉQUILIBRÉS
        cells = []
        for i in range(int(rng.integers(1, 6))):
            if i:
                cells.append("")
            cells += [ALL_CELLS[int(rng.integers(63))] for _ in range(int(rng.integers(1, 9)))]
    cells = cells[:max_cells]
    while cells and cells[-1] == "":
        cells.pop()
    return cells or ["1"]


# ---------------------------------------------------------------- géométrie
def sample_geometry(rng):
    d = float(rng.uniform(8.5, 24))                        # espacement vertical des points
    dx = d * float(rng.uniform(0.85, 1.3))                 # colonnes plus ou moins étirées
    p = dx + d * float(rng.uniform(1.2, 2.0))              # pas de cellule
    r = d * float(rng.uniform(0.2, 0.4))                   # rayon des points
    sp = p if rng.random() < 0.4 else p * float(rng.uniform(0.4, 1.0))   # espace : cellule entière ou plus étroit
    return dict(d=d, dx=dx, p=p, r=r, sp=sp, m=0.05 * d)


def layout(lines, g, margin_x, top):
    """-> (slots, boxes, ligne_h) ; slots = (x, y, rempli)."""
    slots, boxes = [], []
    y = top
    for cells in lines:
        x = margin_x
        for c in cells:
            if c == "":
                x += g["sp"]
                continue
            for n in range(6):
                col, row = n // 3, n % 3
                slots.append((x + col * g["dx"], y + row * g["d"], str(n + 1) in c))
            boxes.append((x - g["r"] - g["m"], y - g["r"] - g["m"], x + g["dx"] + g["r"] + g["m"],
                          y + 2 * g["d"] + g["r"] + g["m"], dots_to_label(c) - 1))
            x += g["p"]
        y += 2 * g["d"] + g["d"] * 2.2
    return slots, boxes


# ---------------------------------------------------------------- rendu
def _rgb(rng, lo, hi):
    return tuple(int(v) for v in rng.integers(lo, hi, 3))


def render(style, W, H, slots, g, rng):
    r = max(1.5, g["r"])
    if style == "white_on_dark":
        bg = _rgb(rng, 10, 90)
        img = np.full((H, W, 3), bg, np.uint8)
        col = tuple(int(v) for v in rng.integers(215, 256, 3))
        for x, y, f in slots:
            if f:
                cv2.circle(img, (int(round(x)), int(round(y))), int(round(r)), col, -1, cv2.LINE_AA)
        if rng.random() < 0.5:                             # cadre blanc arrondi
            cv2.rectangle(img, (3, 3), (W - 4, H - 4), col, 2, cv2.LINE_AA)
    elif style in ("dark_on_light", "outline_table"):
        bg = _rgb(rng, 225, 256)
        img = np.full((H, W, 3), bg, np.uint8)
        col = _rgb(rng, 0, 90) if style == "dark_on_light" else (168, 95, 42)
        for x, y, f in slots:
            if f:
                cv2.circle(img, (int(round(x)), int(round(y))), int(round(r)), col, -1, cv2.LINE_AA)
            elif style == "outline_table":
                cv2.circle(img, (int(round(x)), int(round(y))), int(round(r)), col, 1, cv2.LINE_AA)
    elif style == "dark_dots_color":
        bg = tuple(int(v) for v in rng.integers(60, 230, 3))
        img = np.full((H, W, 3), bg, np.uint8)
        for x, y, f in slots:
            if f:
                c = (int(round(x)), int(round(y)))
                cv2.circle(img, c, int(round(r)), _rgb(rng, 0, 45), -1, cv2.LINE_AA)
                cv2.circle(img, (c[0] - int(r * .3), c[1] - int(r * .3)), max(1, int(r * .35)),
                           _rgb(rng, 120, 200), -1, cv2.LINE_AA)
    else:                                                  # embossed : carte de hauteur + lumière directionnelle
        base = float(rng.integers(150, 235))
        tint = rng.uniform(0.9, 1.05, 3)
        hmap = np.zeros((H, W), np.float32)
        for x, y, f in slots:
            if f:
                cv2.circle(hmap, (int(round(x)), int(round(y))), int(round(r)), 1.0, -1, cv2.LINE_AA)
        hmap = cv2.GaussianBlur(hmap, (0, 0), max(0.8, r * 0.55))
        ang = rng.uniform(0, 2 * np.pi)
        gx, gy = cv2.Sobel(hmap, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(hmap, cv2.CV_32F, 0, 1, ksize=3)
        shade = -(gx * np.cos(ang) + gy * np.sin(ang))
        shade /= (np.abs(shade).max() + 1e-6)              # normalisé : le contraste ne dépend pas de la taille
        amp = rng.uniform(0.12, 0.40)
        tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 6) * 5
        img = np.stack([np.clip((base + tex) * (1 + amp * shade + 0.04 * hmap) * t, 0, 255) for t in tint], -1).astype(np.uint8)
    return img


def post(img, g, rng):
    f = img.astype(np.float32)
    H, W = f.shape[:2]
    if rng.random() < 0.7:                                 # dégradé d'éclairage
        a = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        t = (np.cos(a) * (xx / W - .5) + np.sin(a) * (yy / H - .5))
        f *= (1 + rng.uniform(0, 0.6) * t)[..., None]
    f = f * rng.uniform(0.55, 1.3) + rng.uniform(-25, 25)
    s = rng.uniform(0, 1.3) * (g["d"] / 16)
    if s > 0.25:
        f = cv2.GaussianBlur(f, (0, 0), s)
    f += rng.normal(0, rng.uniform(0, 7), f.shape)
    f = np.clip(f, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 96))])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def make_image(rng, style=None):
    style = style or STYLES[int(rng.integers(len(STYLES)))]
    g = sample_geometry(rng)
    page = rng.random() < 0.35
    mx = float(rng.uniform(8, 40))
    max_cells = max(3, int((880 - 2 * mx) / g["p"]))
    n_lines = int(rng.integers(2, 5)) if page else 1
    lines = [make_line_cells(rng, max_cells) for _ in range(n_lines)]
    ink_h = 2 * g["d"] + 2 * g["r"]
    top = (float(rng.uniform(0.15, 0.9)) * g["d"] + g["r"] + 2) if not page else float(rng.uniform(10, 40))
    # largeur du contenu
    def width(cells): return sum(g["sp"] if c == "" else g["p"] for c in cells)
    W = int(2 * mx + max(width(l) for l in lines) + g["dx"] + 2 * g["r"])
    H = int(top + (n_lines - 1) * (2 * g["d"] + 2.2 * g["d"]) + ink_h + (top if not page else 20))
    slots, boxes = layout(lines, g, mx + g["r"], top)
    img = post(render(style, W, H, slots, g, rng), g, rng)
    lab = []
    for x0, y0, x1, y1, c in boxes:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        lab.append((c, (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H))
    return img, lab, boxes, lines, style


def generate(out, n_train, n_val, seed=0):
    rng = np.random.default_rng(seed)
    for sp, n in (("train", n_train), ("val", n_val)):
        for sub in ("images", "labels", "gt"):
            os.makedirs(f"{out}/{sub}/{sp}", exist_ok=True)
        for i in range(n):
            style = STYLES[i % len(STYLES)]                # styles à parts égales
            img, lab, boxes, lines, style = make_image(rng, style)
            name = f"synth_{style}_{i:05d}"
            cv2.imwrite(f"{out}/images/{sp}/{name}.jpg", img)
            open(f"{out}/labels/{sp}/{name}.txt", "w").write(
                "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in lab))
            json.dump({"style": style, "lines": lines, "boxes": [list(map(float, b)) for b in boxes]},
                      open(f"{out}/gt/{sp}/{name}.json", "w"), ensure_ascii=False)
    names = "".join(f"  {i}: '{label_to_dots(i + 1)}'\n" for i in range(63))
    open(f"{out}/data.yaml", "w", encoding="utf-8").write(
        f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/val\nnc: 63\nnames:\n{names}")
    print(f"synthétique : {n_train} train + {n_val} val dans {out}")


def gallery(out, path, n=10, split="val"):
    import glob
    fs = sorted(glob.glob(f"{out}/images/{split}/*.jpg"))[:n]
    tiles = []
    for f in fs:
        im = cv2.imread(f); h, w = im.shape[:2]
        for ln in open(f.replace("images", "labels")[:-4] + ".txt"):
            c, cx, cy, bw, bh = ln.split(); cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            cv2.rectangle(im, (int(cx - bw / 2), int(cy - bh / 2)), (int(cx + bw / 2), int(cy + bh / 2)), (0, 200, 0), 1)
        s = 600 / w; im = cv2.resize(im, (600, max(20, int(h * s))))
        tiles.append(np.pad(im, ((0, 6), (0, 0), (0, 0)), constant_values=255))
    cv2.imwrite(path, np.vstack(tiles))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--n_val", type=int, default=400); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gallery", default=None)
    a = ap.parse_args()
    generate(a.out, a.n_train, a.n_val, a.seed)
    if a.gallery:
        gallery(a.out, a.gallery)
