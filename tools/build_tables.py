"""Génère src/braille_tables.json à partir des tables liblouis (référence open source).
Nécessite : apt install liblouis-data python3-louis
Pour chaque langue : on rétro-traduit chacune des 63 cellules, et on repère le signe majuscule
et le signe numérique par test (signe + 'a' -> 'A' ; signe + 'a' -> '1')."""
import json, sys
import louis

# langue -> (nom, table liblouis non abrégée / grade 1)
TABLES = {
    "es": ("Español", "es-g1.ctb"), "pt": ("Português", "pt-pt-g1.utb"),
    "de": ("Deutsch", "de-g0.utb"), "it": ("Italiano", "it-it-comp6.utb"),
    "nl": ("Nederlands", "nl-NL-g0.utb"), "sv": ("Svenska", "sv-g0.utb"),
    "no": ("Norsk", "no-no-g0.utb"), "da": ("Dansk", "da-dk-g08.ctb"),
    "pl": ("Polski", "Pl-Pl-g1.utb"), "cs": ("Čeština", "cs-g1.ctb"),
    "ro": ("Română", "ro-g0.utb"), "hu": ("Magyar", "hu-hu-g1.ctb"),
    "tr": ("Türkçe", "tr-g1.ctb"), "ca": ("Català", "ca-g1.ctb"),
    "hr": ("Hrvatski", "hr-g1.ctb"), "sk": ("Slovenčina", "sk-g1.ctb"),
    "sl": ("Slovenščina", "sl-si-g1.utb"), "lv": ("Latviešu", "Lv-Lv-g1.utb"),
    "et": ("Eesti", "et-g0.utb"),
    "ar": ("العربية", "ar-ar-g1.utb"), "sw": ("Kiswahili", "sw-ke-g1.utb"),
    "vi": ("Tiếng Việt", "vi-vn-g1.ctb"), "hi": ("हिन्दी", "hi-in-g1.utb"),
}


def cell_char(dots):                      # "125" -> "⠓"
    return chr(0x2800 + sum(1 << (int(d) - 1) for d in dots))


ALL = ["".join(str(i + 1) for i in range(6) if n >> i & 1) for n in range(1, 64)]
A = cell_char("1")


def bt(table, s):
    try:
        return louis.backTranslateString([table], s)
    except Exception:
        return ""


# Tables dont le sens braille->texte n'est pas exploitable : on lit texte->points (0x8000 + masque)
FORWARD = {
    "pt": ("Português", "pt-pt-g1.utb", "abcdefghijklmnopqrstuvwxyzáàâãçéêíóôõúü"),
    "it": ("Italiano", "it-it-comp6.utb", "abcdefghijklmnopqrstuvwxyzàèéìòù"),
    "pl": ("Polski", "Pl-Pl-g1.utb", "abcdefghijklmnopqrstuvwxyząćęłńóśźż"),
    "lv": ("Latviešu", "Lv-Lv-g1.utb", "abcdefghijklmnopqrstuvwxyzāčēģīķļņšūž"),
    "et": ("Eesti", "et-g0.utb", "abcdefghijklmnopqrstuvwxyzäöõüšž"),
    "ru": ("Русский", "ru-litbrl.ctb", "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"),
    "uk": ("Українська", "uk.utb", "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"),
    "bg": ("Български", "bg.ctb", "абвгдежзийклмнопрстуфхцчшщъьюя"),
    "el": ("Ελληνικά", "el.ctb", "αβγδεζηθικλμνξοπρστυφχψωάέήίόύώϊϋΐΰ"),
    "he": ("עברית", "he-IL.utb", "אבגדהוזחטיכלמנסעפצקרשת"),
    "fa": ("فارسی", "fa-ir-g1.utb", "ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی"),
}
PUNCT_CAND = ".,;:!?'-()\"/*@¿¡«»"


def _dots(table, text):
    out = louis.translateString([table], text)
    return [ord(c) - 0x8000 for c in louis.charToDots([table], out)]


def mask_to_dots(m):
    return "".join(str(i + 1) for i in range(6) if m >> i & 1)


def build_forward(table, alphabet):
    cells = {}
    for ch in alphabet + PUNCT_CAND:
        m = _dots(table, ch)
        if len(m) == 1 and 0 < m[0] < 64:
            cells.setdefault(mask_to_dots(m[0]), ch)
    cap = num = None
    m = _dots(table, "A") if "a" in alphabet else _dots(table, alphabet[0].upper())
    if len(m) == 2: cap = mask_to_dots(m[0])
    m = _dots(table, "1")
    digits = {}
    if len(m) == 2:
        num = mask_to_dots(m[0])
        for k, dd in enumerate("1234567890"):
            mm = _dots(table, dd)
            if len(mm) == 2 and mm[0] == m[0]:
                digits[mask_to_dots(mm[1])] = dd
    return {"cells": cells, "capital": cap, "number": num, "digits": digits}


def build(table):
    cells = {}
    for d in ALL:
        t = bt(table, cell_char(d))
        if len(t) == 1 and t.strip():
            cells[d] = t
    # on ne garde que les correspondances confirmées dans l'autre sens (texte -> même cellule)
    def mask(d): return sum(1 << (int(x) - 1) for x in d)
    def fwd(t):
        try: return _dots(table, t)
        except Exception: return None
    cells = {d: t for d, t in cells.items() if fwd(t) == [mask(d)]}
    for ch in PUNCT_CAND:
        m = fwd(ch)
        if m and len(m) == 1 and 0 < m[0] < 64:
            if ch == ".":
                cells[mask_to_dots(m[0])] = "."      # le point l'emporte sur l'apostrophe (ex. espagnol : points 3)
            else:
                cells.setdefault(mask_to_dots(m[0]), ch)
    cap = num = None
    for d in ALL:
        t = bt(table, cell_char(d) + A)
        if t == "A" and cap is None: cap = d
        if t == "1" and num is None: num = d
    digits = {}
    if num:
        for k, d in enumerate(["1", "12", "14", "145", "15", "124", "1245", "125", "24", "245"]):
            t = bt(table, cell_char(num) + cell_char(d))
            if t in list("1234567890"): digits[d] = t
    return {"cells": cells, "capital": cap, "number": num, "digits": digits}


if __name__ == "__main__":
    out = {}
    for lang, (name, tab) in TABLES.items():
        r = build(tab)
        r.update(name=name, table=tab, source="liblouis " + louis.version())
        out[lang] = r
        print(f"{lang:3s} {tab:20s} cellules={len(r['cells']):2d} maj={r['capital']} num={r['number']} chiffres={len(r['digits'])}")
    for lang, (name, tab, alpha) in FORWARD.items():
        r = build_forward(tab, alpha)
        r.update(name=name, table=tab, source="liblouis " + louis.version() + " (sens texte->points)")
        out[lang] = r
        print(f"{lang:3s} {tab:20s} cellules={len(r['cells']):2d} maj={r['capital']} num={r['number']} chiffres={len(r['digits'])}  [forward]")
    json.dump(out, open("src/braille_tables.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
