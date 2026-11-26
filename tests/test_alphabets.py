import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.alphabets import languages, decode, encode, guess_language, NAMES

print(len(languages()), "langues :", " ".join(languages()))

# 1) une même cellule, plusieurs sens
for c in ("12356", "12456", "345", "246"):
    print(c, {l: decode([c], l) for l in ("fr", "es", "pt", "de", "it", "pl")})

# 2) aller-retour avec accents
SAMPLES = {
    "fr": "Le café est très chaud, où est l'été ?",
    "es": "El niño comió pingüinos en España. ¿Qué día es hoy?",
    "pt": "A informação é muito importante para a educação.",
    "de": "Die Größe der Äpfel und Öfen ist schön.",
    "it": "Perché la città è così bella e più grande?",
    "nl": "De ëëuwige gebouwen zijn niet in het Nederlands.",
    "ru": "Привет мир это хорошо",
    "el": "Καλημερα κοσμε",
}
bad = 0
for l, t in SAMPLES.items():
    back = decode(encode(t, l), l)
    norm = lambda x: x.lower().replace("\u00bf", "").replace("\u00a1", "").replace("?", "").replace("!", "")
    ok = norm(back) == norm(t)
    print(f"{l}: {'OK ' if ok else 'ECART'} {back}")
    bad += not ok

# 3) devinette de la langue sur des phrases longues (heuristique)
LONG = {
    "fr": "le chat est dans la maison et il dort pour la nuit avec les enfants qui sont dans le jardin",
    "en": "the cat is in the house and it was sleeping for the night with the children that are in the garden",
    "es": "el gato esta en la casa y los ninos que son de la familia duermen en un jardin para la noche",
    "de": "der hund ist nicht in dem haus und die kinder sind mit ihm auf der strasse und es ist ein tag",
    "pt": "o gato esta em casa e os meninos que sao da familia dormem para a noite com um cao",
    "it": "il gatto non e in casa e i bambini che sono della famiglia dormono per la notte con un cane",
}
ok = 0
for l, t in LONG.items():
    g = guess_language(encode(t, l))
    ok += g[0][0] == l
    print(f"devine {l}: {g[0][0]} {[(a, round(b, 1)) for a, b in g[:3]]}")
print(f"langue devinée correctement : {ok}/{len(LONG)}")
