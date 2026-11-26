"""Natural Braille (character_label/org) -> dataset YOLO (63 classes = 63 motifs de points).
python train/convert_to_yolo.py <braille_segment_character_natural> <sortie>

Classe = (somme 2^(point-1)) - 1  (cf. encodage 1..63 : a=1, b=3, c=9, ..., 123456=63).
Le découpage train/val se fait PAR PAGE (préfixe du nom avant '_') pour éviter qu'une même page
se retrouve des deux côtés. Le dossier test d'origine est conservé tel quel."""
import sys, os, glob, json, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from src.translate import dots_to_label, label_to_dots

NAMES = [label_to_dots(i) for i in range(1, 64)]


def page_id(path):
    return os.path.basename(path).split("_")[0].split(".")[0]


def convert(root, out, val_mod=8):
    n = {"train": 0, "val": 0, "test": 0}
    boxes = {"train": 0, "val": 0, "test": 0}
    for sp in ("train", "val", "test"):
        os.makedirs(f"{out}/images/{sp}", exist_ok=True)
        os.makedirs(f"{out}/labels/{sp}", exist_ok=True)
    for src_split in ("train", "test"):
        for jf in sorted(glob.glob(f"{root}/character_label/org/{src_split}/*.json")):
            img_path = jf[:-5] + ".jpg"
            im = cv2.imread(img_path)
            if im is None:
                continue
            h, w = im.shape[:2]
            if src_split == "test":
                sp = "test"
            else:
                try:
                    sp = "val" if int(page_id(jf)) % val_mod == 0 else "train"
                except ValueError:
                    sp = "train"
            lines = []
            for sh in json.load(open(jf))["shapes"]:
                (a, b), (c, e) = sh["points"]
                x0, x1, y0, y1 = max(0, min(a, c)), min(w, max(a, c)), max(0, min(b, e)), min(h, max(b, e))
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                cls = dots_to_label(sh["label"]) - 1
                lines.append(f"{cls} {(x0+x1)/2/w:.6f} {(y0+y1)/2/h:.6f} {(x1-x0)/w:.6f} {(y1-y0)/h:.6f}")
            name = os.path.basename(img_path)[:-4]
            shutil.copy(img_path, f"{out}/images/{sp}/{name}.jpg")
            open(f"{out}/labels/{sp}/{name}.txt", "w").write("\n".join(lines) + "\n")
            n[sp] += 1; boxes[sp] += len(lines)
    with open(f"{out}/data.yaml", "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/val\ntest: images/test\n")
        f.write(f"nc: 63\nnames:\n" + "".join(f"  {i}: '{nm}'\n" for i, nm in enumerate(NAMES)))
    print("images :", n, "| cellules :", boxes)


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
