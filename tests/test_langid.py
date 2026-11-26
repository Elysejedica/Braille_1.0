"""Identification de langue : on encode un texte avec l'alphabet de la langue L (comme le ferait du vrai braille),
puis on demande au programme de retrouver L SANS lui dire laquelle. Mesuré par nombre de mots."""
import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.alphabets import encode
from src.langid import detect

S = {
 "fr": ["Le petit garçon mange une pomme dans le jardin de sa grand-mère.", "Où est la bibliothèque, il fait très froid aujourd'hui !", "Les élèves écoutent attentivement le professeur après la récréation."],
 "en": ["The little boy is eating an apple in his grandmother's garden.", "Where is the library, it is very cold today and we are late.", "The students listen carefully to the teacher after the break."],
 "es": ["El niño pequeño come una manzana en el jardín de su abuela.", "¿Dónde está la biblioteca? Hoy hace mucho frío y llegamos tarde.", "Los estudiantes escuchan con atención al profesor después del recreo."],
 "pt": ["O menino pequeno come uma maçã no jardim da sua avó.", "Onde fica a biblioteca? Hoje está muito frio e estamos atrasados.", "Os alunos ouvem com atenção o professor depois do intervalo."],
 "de": ["Der kleine Junge isst einen Apfel im Garten seiner Großmutter.", "Wo ist die Bibliothek? Heute ist es sehr kalt und wir sind spät.", "Die Schüler hören nach der Pause aufmerksam dem Lehrer zu."],
 "it": ["Il bambino piccolo mangia una mela nel giardino di sua nonna.", "Dov'è la biblioteca? Oggi fa molto freddo e siamo in ritardo.", "Gli studenti ascoltano con attenzione il professore dopo la ricreazione."],
 "nl": ["De kleine jongen eet een appel in de tuin van zijn grootmoeder.", "Waar is de bibliotheek? Het is vandaag erg koud en we zijn laat.", "De leerlingen luisteren aandachtig naar de leraar na de pauze."],
 "sv": ["Den lilla pojken äter ett äpple i sin mormors trädgård.", "Var ligger biblioteket? Det är mycket kallt idag och vi är sena.", "Eleverna lyssnar noga på läraren efter rasten."],
 "da": ["Den lille dreng spiser et æble i sin bedstemors have.", "Hvor er biblioteket? Det er meget koldt i dag og vi er sene.", "Eleverne lytter opmærksomt til læreren efter frikvarteret."],
 "pl": ["Mały chłopiec je jabłko w ogrodzie swojej babci.", "Gdzie jest biblioteka? Dziś jest bardzo zimno i jesteśmy spóźnieni.", "Uczniowie uważnie słuchają nauczyciela po przerwie."],
 "cs": ["Malý chlapec jí jablko na zahradě své babičky.", "Kde je knihovna? Dnes je velká zima a my jdeme pozdě.", "Žáci pozorně poslouchají učitele po přestávce."],
 "ro": ["Băiatul mic mănâncă un măr în grădina bunicii sale.", "Unde este biblioteca? Astăzi este foarte frig și suntem târziu.", "Elevii ascultă cu atenție profesorul după pauză."],
 "hu": ["A kisfiú almát eszik a nagymamája kertjében.", "Hol van a könyvtár? Ma nagyon hideg van és elkéstünk.", "A diákok figyelmesen hallgatják a tanárt a szünet után."],
 "tr": ["Küçük çocuk büyükannesinin bahçesinde elma yiyor.", "Kütüphane nerede? Bugün hava çok soğuk ve geç kaldık.", "Öğrenciler teneffüsten sonra öğretmeni dikkatle dinliyor."],
 "ca": ["El nen petit menja una poma al jardí de la seva àvia.", "On és la biblioteca? Avui fa molt de fred i arribem tard.", "Els alumnes escolten amb atenció el professor després del pati."],
 "ru": ["Маленький мальчик ест яблоко в саду своей бабушки.", "Где находится библиотека? Сегодня очень холодно и мы опаздываем.", "Ученики внимательно слушают учителя после перемены."],
 "uk": ["Маленький хлопчик їсть яблуко в саду своєї бабусі.", "Де знаходиться бібліотека? Сьогодні дуже холодно і ми запізнюємося.", "Учні уважно слухають вчителя після перерви."],
 "el": ["Το μικρο αγορι τρωει ενα μηλο στον κηπο της γιαγιας του.", "Που ειναι η βιβλιοθηκη; Σημερα κανει πολυ κρυο και καθυστερουμε.", "Οι μαθητες ακουνε προσεκτικα τον δασκαλο μετα το διαλλειμμα."],
 "hr": ["Mali dječak jede jabuku u vrtu svoje bake.", "Gdje je knjižnica? Danas je jako hladno i kasnimo.", "Učenici pažljivo slušaju učitelja nakon odmora."],
}

def run(nwords):
    ok = tot = 0
    conf = collections.defaultdict(list); wrong = []
    for lang, sents in S.items():
        for s in sents:
            t = " ".join(s.split()[:nwords])
            if not t: continue
            g, c, r = detect(encode(t, lang))
            tot += 1; ok += g == lang
            if g != lang: wrong.append((lang, g, round(c, 2), t[:40]))
    return ok, tot, wrong

def calibration():
    bins = {"<50%": [0, 0], "50-80%": [0, 0], "80-95%": [0, 0], ">95%": [0, 0]}
    for lang, sents in S.items():
        for s in sents:
            for n in (1, 2, 3, 5, 99):
                t = " ".join(s.split()[:n])
                if n != 99 and len(s.split()) < n: continue
                g, c, r = detect(encode(t, lang))
                k = "<50%" if c < .5 else "50-80%" if c < .8 else "80-95%" if c < .95 else ">95%"
                bins[k][0] += g == lang; bins[k][1] += 1
    print("calibration (confiance annoncée -> justesse réelle) :",
          {k: f"{v[0]}/{v[1]}" + (f"={v[0]/v[1]:.0%}" if v[1] else "") for k, v in bins.items()})


if __name__ == "__main__":
    for n in (1, 2, 3, 5, 99):
        ok, tot, wrong = run(n)
        print(f"{n if n<99 else 'phrase':>6} mots : {ok}/{tot} = {ok/tot:.0%}")
        if n in (5, 99):
            for w in wrong[:8]: print("    erreur", w)
    calibration()
