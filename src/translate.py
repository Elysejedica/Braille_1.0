"""Traduction braille <-> texte, d'après les tableaux de référence fournis
(braille français : lettres, accents, ponctuation, chiffres).

Une cellule = chaîne des numéros de points allumés, triés. Ex: "125" = h, "" = espace.
Numérotation : colonne gauche 1-2-3 (haut->bas), colonne droite 4-5-6.

Encodage numérique (pour YOLO / classification) : label = somme de 2^(point-1),
donc 1 = "1" (a), 3 = "12" (b), 9 = "14" (c), 63 = "123456". Classes 1..63.
"""

LETTERS = {
    "1": "a", "12": "b", "14": "c", "145": "d", "15": "e", "124": "f",
    "1245": "g", "125": "h", "24": "i", "245": "j", "13": "k", "123": "l",
    "134": "m", "1345": "n", "135": "o", "1234": "p", "12345": "q",
    "1235": "r", "234": "s", "2345": "t", "136": "u", "1236": "v",
    "1346": "x", "13456": "y", "1356": "z", "2456": "w",
}
ACCENTS = {
    "12346": "ç", "123456": "é", "12356": "à", "2346": "è", "23456": "ù",
    "16": "â", "126": "ê", "146": "î", "1456": "ô", "156": "û",
    "1246": "ë", "12456": "ï", "1256": "ü", "246": "œ",
}
PUNCT = {
    "3": "'", "36": "-", "34": "/", "345": "@",
    "2": ",", "23": ";", "25": ":", "256": ".", "26": "?", "235": "!",
    "2356": "«»",      # guillemets (même signe ouvrant et fermant)
    "236": "(", "356": ")",
}
CAPITAL = "46"       # signe des majuscules
ITALIC = "456"       # signe pour l'italique (ignoré dans le texte)
NUMBER = "6"         # signe mathématique / numérique : les cellules suivantes sont des chiffres
DIGITS = {"16": "1", "126": "2", "146": "3", "1456": "4", "156": "5",
          "1246": "6", "12456": "7", "1256": "8", "246": "9", "3456": "0"}
STAR = ("5", "35")   # astérisque = deux cellules

BASE = {**LETTERS, **ACCENTS, **PUNCT}
UNKNOWN = "\ufffd"


# Braille anglais (grade 1) : majuscule = 6, signe numérique = 3456 puis lettres a-j = 1..0
PUNCT_EN = {"3": "'", "36": "-", "2": ",", "23": ";", "25": ":", "256": ".", "235": "!", "236": "?"}
DIGITS_EN = {"1": "1", "12": "2", "14": "3", "145": "4", "15": "5",
             "124": "6", "1245": "7", "125": "8", "24": "9", "245": "0"}
_CFG = {
    "fr": dict(base=BASE, caps=CAPITAL, num=NUMBER, digits=DIGITS),
    "en": dict(base={**LETTERS, **PUNCT_EN}, caps="6", num="3456", digits=DIGITS_EN),
}


def decode_cells(cells, lang="fr"):
    """Liste de cellules (str) -> texte. '' = espace. lang = "fr" ou "en"."""
    cfg = _CFG[lang]
    out, caps, num = [], False, False
    i = 0
    while i < len(cells):
        c = cells[i]
        if c == "":
            out.append(" "); caps = num = False
        elif lang == "fr" and tuple(cells[i:i + 2]) == STAR:
            out.append("*"); i += 1
        elif c == cfg["caps"]:
            caps = True
        elif lang == "fr" and c == ITALIC:
            pass
        elif c == cfg["num"]:
            num = True
        elif num and c in cfg["digits"]:
            out.append(cfg["digits"][c])
        else:
            num = False
            ch = cfg["base"].get(c, UNKNOWN)
            if caps and ch != UNKNOWN:
                ch = ch.upper(); caps = False
            out.append(ch)
        i += 1
    return "".join(out)


_REV = {v: k for k, v in BASE.items()}
_REV['"'] = "2356"
_REV_DIGITS = {v: k for k, v in DIGITS.items()}


def encode_text(text):
    """Texte -> liste de cellules FR (pour générer des images de test)."""
    cells, in_num = [], False
    for ch in text:
        if ch == " ":
            cells.append(""); in_num = False
        elif ch.isdigit():
            if not in_num:
                cells.append(NUMBER); in_num = True
            cells.append(_REV_DIGITS[ch])
        elif ch == "*":
            cells += list(STAR); in_num = False
        else:
            in_num = False
            if ch.isupper():
                cells.append(CAPITAL); ch = ch.lower()
            if ch in _REV:
                cells.append(_REV[ch])
    return cells


# --- encodage numérique 1..63 (image « encoding ») ---
def dots_to_label(dots):
    return sum(2 ** (int(d) - 1) for d in dots)


def label_to_dots(label):
    return "".join(str(i + 1) for i in range(6) if label >> i & 1)
