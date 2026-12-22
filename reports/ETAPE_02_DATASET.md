# Étape 2 — Audit du corpus EPI

## Cadre et environnement

Le sujet 17 du fichier Cahiers_de_Charges_Pipelines_Complets.docx suggère Hard Hat Workers, une réduction à 416 × 416, YOLOv5-nano ou v8-nano et une inférence CPU. Les trois catégories demandées ici sont obligatoires. Le README, les deux YAML, requirements.txt et le diagnostic historique artifacts/diagnostics/diagnostic_report.json ont été examinés. Le fichier reports/ETAPE_01_INITIALISATION.md annoncé n’était pas présent.

Dans .venv, Python 3.11.9, torch 2.16.0+cpu, torchvision 0.29.2+cpu et Ultralytics 8.4.250 fonctionnent ensemble. Versions épinglées vérifiées, pip check sans conflit, NMS exécuté sur CPU, aucune réinstallation. Le traitement lit les vues une à une, avec un thread OpenCV et des limites pour BLAS et OpenMP.

## Provenance et licence

[Construction Site Safety v28](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety), Roboflow Universe Projects, export du 1er février 2023, via [Snehil Sanyal sur Kaggle](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow). Téléchargement public sans compte. La notice embarquée déclare [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Conserver attribution, lien, licence, modifications et crédits des sources composites dans README.dataset.txt. Cette déclaration ne certifie pas les droits de chaque contributeur. Les planches sont des adaptations avec sélection, redimensionnement et tracé des annotations.

Le ZIP reste intact dans data/raw/css.zip. Le SHA-256 figure dans configs/dataset_sources.yaml et NOTICE.txt. Seul le dossier css-data fournit les images. L’ordre des dix classes est confirmé par ppe_data.yaml du miroir. Les résultats, poids et notebooks tiers du miroir ne sont pas utilisés.

[Hard Hat Workers](https://universe.roboflow.com/joseph-nelson/hard-hat-workers/dataset/2), dérivé de [Hardhat de Xie Liangbin](https://doi.org/10.7910/DVN/7CBGOS), comporte head, helmet et person en export YOLO, sans vest. Le catalogue et les métadonnées Dataverse locales indiquent CC0 pour la source RAR. [HardHat-Vest v3](https://www.kaggle.com/datasets/muhammetzahitaydn/hardhat-vest-dataset-v3) est une compilation YOLO déclarée CC0 selon le catalogue, avec Helmet, Vest et Head, sans person. Ces deux options ont été étudiées sur métadonnées uniquement. Leur accès au téléchargement et leurs annotations individuelles n’ont pas été retestés. Une fusion introduirait des objets visibles sans étiquette et des risques de recouvrement. Aucun head ni indicateur NO ne devient un EPI positif.

## Mesures sur les fichiers

| Mesure | Export | Corpus préparé |
|---|---:|---:|
| Images | 2 801 | 130 |
| Dimensions uniformes | 640 × 640 | 416 × 416 |
| Toutes annotations | 38 352 | 601 |
| Personnes | 9 872 | 325 |
| Casques | 3 334 | 183 |
| Gilets | 3 135 | 93 |
| Images sans personne / casque / gilet annoté | 132 / 1 415 / 1 432 | 0 / 63 / 88 |
| Rapport personne / gilet | 3,15 | 3,49 |
| Aire relative des boîtes cibles P10 / médiane / P90 | 0,063 / 2,223 / 20,031 % | 0,077 / 1,535 / 25,858 % |

Les 2 801 JPEG ont été décodés et associés à 2 801 labels. Aucune image illisible, aucune des 38 352 lignes hors géométrie YOLO, aucune boîte cible répétée à l’identique dans une image. Les 16 341 boîtes cibles brutes sont mesurées avant sélection. Les très petites boîtes rendent les casques lointains difficiles à distinguer. Une annotation absente ne prouve pas l’absence physique d’un équipement.

## Nettoyage et limites

Les 2 605 images train, 114 valid et 82 test ne constituent pas un découpage fiable. On compte 700 noms de base avant suffixe Roboflow. Les variantes peuvent partager des fragments même sous des noms différents. La [planche de contrôle](figures/check.jpg) montre des mosaïques, malgré une notice décrivant principalement des recadrages et transformations. Des séquences IMG et youtube traversent les lots. Le rejet conservateur du lot train entier évite d’attribuer une mosaïque à une scène unique.

- 0 doublon binaire selon SHA-256. Sur toutes les paires, le pHash DCT 8 × 8, avec comparaison miroir, détecte 10 paires à distance de Hamming ≤ 8, dont 3 entre lots d’origine. Une paire ne correspond pas forcément à une suppression.
- Après retrait du lot de 2 605 vues, 53 [vues sans personne annotée](figures/exclus.jpg) sont écartées. Ce choix limite les faux négatifs mais supprime les fonds purs et biaise l’évaluation des fausses alarmes.
- Retrait d’une variante de même nom de base, de 8 quasi-doublons automatiques et de 3 vues visuellement redondantes (0073, 2787, 2800). La vue 0009 est écartée car un maillot blanc de cycliste est étiqueté gilet.
- Les vues de bureau, les occultations et les personnes partiellement visibles subsistent. La revue par planches ne certifie pas l’exhaustivité des boîtes. Les 39 vues youtube retenues se concentrent dans train. Le corpus est adapté à la vérification du pipeline. Sa petite taille limite les conclusions scientifiques.

Les fichiers artifacts/audit.json, pairs.json et selection.json conservent respectivement les mesures, les paires et les motifs d’exclusion. Les identifiants sont les indices à partir de zéro dans la liste triée des JPEG.

[Classes brutes](figures/classes_brut.png) · [Classes finales](figures/classes_final.png) · [Dimensions](figures/dimensions.png) · [Aires brutes](figures/boites_brut.png) · [Aires finales](figures/boites_final.png)
