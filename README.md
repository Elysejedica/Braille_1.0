# braille-ocr — lecture optique du braille (image -> texte -> audio)

## Installation
pip install -r requirements.txt          # + ultralytics si tu utilises le mode yolo
streamlit run app/streamlit_app.py       # app : image -> texte + audio, choix de méthode et de langue

## Principe : le programme trouve LUI-MÊME la langue (lang="auto", par défaut)
Une personne qui ne connaît pas le braille ne sait pas dans quelle langue il est écrit. Le programme :
1. lit les points de chaque cellule (6 points, indépendant de la langue) ;
2. décode les cellules avec l'alphabet de CHAQUE langue (31, accents compris : même cellule, sens différent :
   12356 = à fr/it, á es/pt ; 345 = ä de, ã pt) ;
3. garde la langue qui donne un texte cohérent (src/langid.py : vraisemblance des lettres + reconnaissance de langue) ;
4. n'affiche le texte que dans CETTE langue, avec un % de confiance. Si la confiance est < 80 % (texte court),
   l'app propose les langues restées plausibles. Tu peux aussi forcer la langue ou restreindre les candidats.

Mesuré (tests/test_langid.py, texte encodé puis retrouvé sans indice ; 19 langues, 57 phrases, ma propre
rédaction -> à refaire sur tes textes) : phrase complète 96 % ; 5 mots 88 % ; 3 mots 84 % ; 2 mots 75 % ; 1 mot 49 %.
Confiance calibrée : annoncée > 95 % -> juste dans 99 % des cas. Sur images rendues (digital) : 8 langues sur 8.
Confusions résiduelles : suédois/danois, russe/ukrainien, portugais/espagnol, tchèque/slovène (langues proches).
Sur 1-2 mots c'est AMBIGU par nature (« write » se décode pareil dans beaucoup de langues) : le programme le signale.

## Langues (31) — src/alphabets.py
fr, en (tableaux fournis / dataset) + 29 langues générées depuis liblouis (tools/build_tables.py) :
ar bg ca cs da de el es et fa he hi hr hu it lv nl no pl pt ro ru sk sl sv sw tr uk vi.
Limites : braille ABRÉGÉ (grade 2) non géré ; certaines langues sans majuscule/signe numérique détecté par liblouis
(-> 3456 par défaut) ; ru/uk/bg sans signe majuscule ; vérifie une table avec une source officielle avant de la citer.
Autres langues : ajouter une entrée dans TABLES de tools/build_tables.py (si liblouis a la table) ET un profil langdetect.

## Entraînement deep learning (Google Colab) — colab/braille_yolo_train.ipynb
Étape 1 : transfert depuis YOLOv8 pré-entraîné. Étape 2 : pré-entraînement MIXTE = braille synthétique multi-styles
(train/synth_dataset.py : points blancs sur fond sombre, tableaux à cercles vides, relief, points sombres sur fond coloré ;
espaces étroits ou pleins ; 63 motifs ÉQUILIBRÉS donc accents bien représentés) + vraies photos Natural Braille ×3.
Étape 3 : fine-tuning sur le réel (tête seule puis réseau entier, lr faible). Étape 4 (option) : tes propres images annotées.
STATUT : l'entraînement n'a PAS été exécuté (pas de GPU là où le notebook a été écrit). Testés : générateur (images vérifiées),
conversion, regroupement lignes/espaces (100 % avec boîtes parfaites, 527 lignes, 5 styles : python -m eval.eval_synth <dossier>).
Performances du modèle : inconnues -> lire la cellule 9 du notebook.

## Méthodes de lecture
- yolo    : détecteur YOLOv8 (63 classes). À ENTRAÎNER : colab/braille_yolo_train.ipynb (GPU). Poids -> models/braille_yolo.pt
- learned : scikit-learn (inclus, models/braille_sk.joblib), lignes recadrées de photos
- points  : points pleins uniformes (clairs sur fond sombre ou l'inverse, sans cercles vides) ; décodage colonne par colonne
           tolérant aux espaces plus étroits qu'une cellule (src/grid.py). Sur le dataset : capte 115/232 images, 64 % de lignes
           exactes (indicatif : le lecteur learned fait 51 % sur 70 de ces images, sous-ensembles non identiques).
- digital : braille dessiné (cercles pleins/vides)
- classic : seuillage OpenCV, relief sur papier propre (baseline)
- auto    : digital -> points -> yolo (si poids présents) -> learned -> classic

## Résultats MESURÉS
Jeu de test d'origine Natural Braille (232 images, 979 cellules, jamais vues) — mode learned :
  détection : précision 95,8 %, rappel 97,9 % | cellules lues exactement 78,4 % | lignes justes 49,1 % | CER cellules 0,248
  (avec l'échelle exacte : 86 % -> l'estimation d'échelle coûte ~8 points)
Mode digital : tableaux fournis lettres+accents 40/40 ; ponctuation et chiffres justes.
YOLO : PAS DE RÉSULTAT (non entraîné ici). Le notebook donne les mêmes métriques (python -m eval.eval_yolo).
lighting_test : SYNTHÉTIQUE. Il valide le code, pas la robustesse réelle à l'éclairage -> remplace par tes photos.

## Tests
python -m tests.test_digital      # tableaux de référence + braille numérique
python -m tests.test_samples     # TES images de référence (samples/) : doit afficher TOUT BON
python -m tests.test_alphabets    # langues, accents
python -m tests.test_langid       # détection automatique de la langue (précision par nombre de mots)
python -m tests.test_roundtrip    # braille papier synthétique par éclairage
python -m eval.run_eval           # CER par éclairage et par méthode
python -m eval.eval_learned <dataset>   # photos réelles (mode learned)

## Limites
Lecteur de points : dans le dataset anglais, chaque cellule accentuée n'apparaît que 4-40 fois ; le mode learned lit
les accents à 74 % (58 cellules de test) contre 78 % en moyenne (il décide point par point) ; YOLO (cellule entière) peut
être plus faible sur elles. Ne lit pas les images à points blancs sur fond sombre. Le mode learned lit une LIGNE recadrée (pas une page).
Dataset d'entraînement = braille anglais : les accents/langues non anglaises ne sont pas dans les photos
d'entraînement, mais comme on lit des points (63 motifs), la traduction multilingue ne dépend pas du dataset.
