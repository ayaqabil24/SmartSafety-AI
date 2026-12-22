# Étape 3 bis — Enrichissement et validation de SmartSafety V2

**3 104 images distinctes, 13 476 boîtes et 275 groupes de provenance.** La V2 est indépendante dans data/processed_v2. La V1 n’est pas concaténée avec la V2. Son archive conserve l’empreinte a87a2c0091e89409a30dd6db77a4228d1a3f2d40c9cd05e7afca4c7fb8650eb1. Aucune augmentation n’entre dans les effectifs. Aucun entraînement, réglage de modèle ni calcul de caractéristiques YOLO n’a eu lieu.

## Résultats par source et partition

| Source | Partition | Images | Personnes | Casques | Gilets | Total boîtes | Vues sans casque ni gilet annoté |
|---|---|---:|---:|---:|---:|---:|---:|
| PPE | Train | 1 482 | 4 153 | 2 183 | 780 | 7 116 | 577 |
| SH17 | Train | 647 | 1 292 | 518 | 269 | 2 079 | 283 |
| PPE | Validation | 419 | 1 053 | 318 | 596 | 1 967 | 5 |
| SH17 | Validation | 107 | 267 | 105 | 52 | 424 | 66 |
| PPE | Test | 297 | 649 | 396 | 386 | 1 431 | 85 |
| SH17 | Test | 152 | 293 | 111 | 55 | 459 | 84 |
| Ensemble | Train · 68,59 % | 2 129 | 5 445 | 2 701 | 1 049 | 9 195 | 860 |
| Ensemble | Validation · 16,95 % | 526 | 1 320 | 423 | 648 | 2 391 | 71 |
| Ensemble | Test · 14,47 % | 449 | 942 | 507 | 441 | 1 890 | 169 |
| **Total** | | **3 104** | **7 707** | **3 631** | **2 138** | **13 476** | **1 100** |

PPE fournit 2 198 vues et 10 514 boîtes, SH17 906 vues et 2 962 boîtes. Les trois classes sont présentes pour chaque couple source-partition. Les personnes sont 3,60 fois plus nombreuses que les gilets. Le corpus contient 1 434 vues sans casque annoté et 2 038 sans gilet annoté. Les 1 100 négatifs pour les deux classes d’EPI contiennent des personnes. Les arrière-plans sans personne ne sont pas couverts.

[Sources, licences et conditions](PROVENANCE_V2.md) · [Mesures JSON](stats_v2.json) · [Distribution des classes](figures/v2/classes.png) · [Partitions](figures/v2/splits.png)

## Réaudit des 2 605 exclusions CSS v28

Les 2 605 images du lot train ont été relues, leurs empreintes comparées à l’audit V1. Il existe 514 noms de base, dont 507 associés à cinq fichiers et sept à dix fichiers. Les SHA-256 sont tous distincts. Le nom Roboflow ne détaille pas les composants d’une mosaïque.

Le diagnostic examine en niveaux de gris les lignes et colonnes intérieures d’indices 120 à 519. Il mesure la proportion de sauts de luminosité supérieurs à 18 entre deux lignes ou deux colonnes adjacentes. Pour chaque axe on retient le maximum, puis le minimum des deux axes. Sur 2 605 vues, 2 495 ont un score ≥ 0,50. Les 110 autres ne sont pas pour autant des vues simples. Les 24 scores les plus faibles montrent encore des compositions. Ce test n’est pas une preuve d’authenticité et une structure architecturale peut aussi créer une rupture. Faute de traçabilité des composants, **aucune vue CSS v28 réintégrée**.

[Scores individuels](mosaics_v2.jsonl) · [Scores faibles](figures/v2/seams_low.jpg) · [Scores forts](figures/v2/seams_high.jpg)

## Contrôles et exclusions sur les deux nouvelles sources

5 015 fichiers candidats décodés, 0 doublon SHA-256, 0 boîte cible répétée à l’identique, 0 erreur géométrique persistante. Vérification des coins, dimensions et identifiants. Sur les 955 photos SH17, les dimensions et les boîtes cibles YOLO correspondent au XML VOC à 1,1 pixel près. 229 lignes SH17 toutes classes confondues ont nécessité une remise en borne du centre pour un écart d’arrondi ≤ 0,000002. Aucune boîte créée. Le contrôle XML vérifie la conversion, les deux fichiers peuvent partager une erreur sémantique.

| Motif exclusif, par ordre de filtrage | PPE | SH17 |
|---|---:|---:|
| Personne non annotée | 13 | 0 |
| Familles écartées | 1 364 | 0 |
| EPI isolé d’une personne | 102 | 29 |
| Côté inférieur à un pixel projeté | 3 | 1 |
| Correspondance plausible avec V1 | 72 | 0 |
| Identifiant source répété | 6 | 0 |
| Quasi-doublon pHash | 266 | 3 |
| Rapprochement ambigu entre familles | 36 | 16 |
| **Total** | **1 862** | **49** |

Le filtrage PPE par liste de préfixes documentée dans scripts/split_v2.py évite notamment les produits de catalogue r, la série Video, les vues bruitées img_, les images Pexels susceptibles de recouper SH17 et des fichiers isolés mal traçables. Une élimination de famille est conservatrice et peut retirer des vues exploitables. Le centre de l’EPI doit être dans une boîte personne élargie de 10 % en largeur et 20 % en hauteur. Ce filtre écarte également certains EPI tenus à la main. Une correspondance V1 désigne un même nom de base ou une distance perceptuelle ≤ 10. La V1 reste un historique, pas un test externe garanti indépendant de V2.

[Exclusions détaillées](exclusions_v2.jsonl) · [Échantillons par famille A](figures/v2/families0.jpg) · [Échantillons B](figures/v2/families48.jpg)

## Séparation et risques de fuite

Graine 42. L’ordre de sélection privilégie SH17 avec provenance individuelle. Les empreintes perceptuelles utilisent une DCT du gris 32 × 32, un bloc 8 × 8 seuillé à la médiane et les variantes miroir. Une distance de Hamming ≤ 8 déclenche le dédoublonnage glouton. Pour les distances de 9 à 12, les photographes SH17 concernés sont réunis et les rapprochements entre autres familles distinctes sont mis en quarantaine. Les familles du groupe PPE principal, dont IMG_, les noms numériques, youtube- et image_from_china-, restent ensemble. Les cinq groupes PPE sont des regroupements conservateurs et peuvent couvrir plusieurs scènes. SH17 est groupé par identifiant de photographe, puis par rapprochements visuels.

Les répartitions sources ont été reconstruites. Sur 6 000 allocations de groupes, le critère minimise les écarts relatifs quadratiques à 70/15/15 pour les images, les effectifs de classes, les négatifs et les effectifs SH17 par classe. Six passes de réaffectation locale affinent le résultat. Le lot d’évaluation comportant le plus de groupes est réservé au test. Cette décision repose uniquement sur les annotations et la provenance. Les 168 groupes train, 52 validation et 55 test sont disjoints. La distance minimale entre partitions sur les sources retenues est 14. Aucun SHA-256 répété sur les JPEG finaux. Une vérification complémentaire sur les images letterbox avant encodage n’a trouvé aucune paire directe ou miroir à distance ≤ 8 entre partitions.

L’absence de fuite est vérifiée pour ces règles. Un recadrage important, un autre angle ou une scène sans métadonnées communes peuvent échapper au détecteur. Le lot pos_ représente 419 des 526 vues de validation. Le test PPE provient des familles Screenshot- et z. Les fréquences ne sont donc pas interchangeables entre lots. Lors d’une évaluation future, publier les scores par source et par classe et tenir compte des groupes pour les intervalles d’incertitude. Ne jamais sélectionner de seuil ou d’hyperparamètre sur le test.

## Prétraitement et revue visuelle

Chaque image est ramenée à 416 × 416 par mise à l’échelle isotrope et marges centrées de valeur 114. Pour PPE le carré fourni est simplement réduit. Pour SH17 la géométrie est calculée sur les dimensions du JPEG conformes au XML. Les centres sont transformés avec translation des marges et les dimensions par les facteurs après arrondi, puis divisés par 416. Stockage JPEG uint8, qualité 94. Au chargement Ultralytics, garder imgsz=416 et laisser le chargeur normaliser les pixels une fois au niveau du batch.

| Aire de la boîte en % du carré final | P10 | Médiane | P90 |
|---|---:|---:|---:|
| [Personne](figures/v2/size_person.png) | 0,428 | 6,427 | 32,238 |
| [Casque](figures/v2/size_helmet.png) | 0,035 | 0,517 | 3,421 |
| [Gilet](figures/v2/size_vest.png) | 0,153 | 3,631 | 15,712 |

704 casques couvrent moins de 0,1 % du carré final. La revue montre des ouvriers éloignés, des personnes tronquées, des scènes de soudage et des photos hors chantier. Les petites instances et les protections spécialisées restent difficiles à interpréter. Les planches montrent 12 vues par couple source-partition. Bleu pour personne, jaune pour casque et vert pour gilet. La revue d’échantillons ne valide pas manuellement chaque objet visible.

- PPE — [train](figures/v2/PPE_train.jpg), [validation](figures/v2/PPE_val.jpg), [test](figures/v2/PPE_test.jpg)
- SH17 — [train](figures/v2/SH17_train.jpg), [validation](figures/v2/SH17_val.jpg), [test](figures/v2/SH17_test.jpg)

## Reproduction, tests et transfert privé Colab

Le README donne les commandes dans l’ordre. Le manifeste data/processed_v2/manifest.jsonl conserve par vue la provenance, l’identifiant, la partition source et finale, les boîtes originales remappées et finales, les empreintes et le groupe. Les JPEG et labels sources demeurent intacts. Le fichier data/processed_v2/data.yaml utilise des chemins relatifs au YAML. scripts/repartition_v2.py est un utilitaire de migration pour des fichiers déjà calculés dont seule la partition a changé. Il ne fait pas partie de la reconstruction normale.

Les 80 tests initiaux ont été rejoués séparément. La suite complète a réussi avec 89 tests, dont neuf contrôles V2 couvrant aussi la relecture de tous les JPEG, les correspondances de classes, l’indépendance, les trois chargeurs Ultralytics, les CRC du ZIP, l’import dans un répertoire temporaire et les empreintes des images et labels. Journaux dans artifacts/pytest_v1_replay.log et artifacts/pytest_v2.log.

Archive artifacts/SmartSafety416_V2.zip de 199 629 061 octets, soit 190,38 Mio. Elle contient 6 211 fichiers, sans cache ni poids de modèle. SHA-256

`e4addd816c219540b6d9017b03f67773c5e23aca6b0e37b28c3094c5e21689b0`

Dans une session Colab privée neuve, déposer scripts/colab_import_v2.py dans /content. Exécuter la cellule suivante puis sélectionner ensemble SmartSafety416_V2.zip et SmartSafety416_V2.sha256 du dossier artifacts. Le contrôle compare le ZIP au fichier d’empreinte fourni. Conserver les noms de fichier.

```python
%run /content/colab_import_v2.py
```

Le YAML adapté sera /content/SmartSafety416_V2/data.yaml. L’import a été testé localement, sans transfert externe ni exécution T4. Aucun entraînement n’est lancé par le script.
