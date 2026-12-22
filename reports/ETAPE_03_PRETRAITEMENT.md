# Étape 3 — Préparation YOLO et contrôle

| Lot | Images | Part | Personnes | Casques | Gilets | Boîtes |
|---|---:|---:|---:|---:|---:|---:|
| Train | 91 | 70,0 % | 231 | 127 | 63 | 421 |
| Validation | 19 | 14,6 % | 49 | 31 | 16 | 96 |
| Test | 20 | 15,4 % | 45 | 25 | 14 | 84 |
| Total | 130 | 100 % | 325 | 183 | 93 | 601 |

## Indépendance des lots

Les partitions du projet sont nouvelles. Après exclusion du lot de mosaïques, 53 vues de valid et 38 vues du test Roboflow alimentent train. Il serait donc incorrect de comparer directement les résultats futurs au benchmark Roboflow. Seul le nouveau test est réservé à l’évaluation finale.

La graine 42 fixe la sélection des représentants et la recherche de répartition. Les groupes relient noms de vidéo, familles de fichiers, scènes rapprochées visuellement et pHash à distance ≤ 10, miroir compris. Deux photos IMG indépendantes des séquences sont traitées séparément. Le script évalue 40 000 répartitions de groupes puis affine les affectations en cinq passes. La perte quadratique relative pondère le nombre de vues par 5, puis les trois effectifs de boîtes et la présence des deux équipements par 1. Quatre exclusions visuelles finales expliquent l’écart aux proportions cibles.

Les 57 groupes retenus sont disjoints. Aucun SHA-256 identique, nom de base partagé ou rapprochement pHash au seuil choisi ne traverse deux lots. Les identifiants de tournage incomplets empêchent de garantir que toutes les scènes apparentées ont été reconnues. Seules 5 images de validation et 6 de test portent des gilets annotés. Ne pas ajuster les paramètres à partir du test.

[Répartition](figures/splits.png) · [Train](figures/train.jpg) · [Validation](figures/val.jpg) · [Test](figures/test.jpg)

## Images et annotations

Les JPEG fournis ont déjà subi un étirement carré par l’éditeur. Le ratio antérieur à cet export est irrécupérable. Le letterbox conserve le ratio disponible avec un facteur de 0,65, sans marge sur ces vues. Pour une entrée rectangulaire, les dimensions redimensionnées sont arrondies puis centrées sur un fond 114. Les centres sont mis à l’échelle et décalés, les largeurs et hauteurs seulement mises à l’échelle, puis les quatre coordonnées divisées par 416. Les quatre bords sont contrôlés.

Les fichiers YOLO utilisent 0 person, 1 helmet, 2 vest à partir de 5, 0, 7. Les sept autres classes sont ignorées. Le manifeste JSONL contient le chemin source dans le ZIP, les SHA-256 image et label avant et après, le groupe, les deux partitions et les boîtes finales. data.yaml utilise une racine absolue régénérée lors de l’import.

Les JPEG restent en uint8. Au futur chargement Ultralytics, régler imgsz=416 et laisser le prétraitement du batch normaliser une seule fois par 255. Le test reproduit cette division après lecture du tenseur. Ne pas renormaliser les fichiers. Le module src/preprocessing/augment.py est optionnel, testé séparément et non branché à un entraînement. Sur train uniquement il applique une symétrie horizontale avec probabilité 0,5, une échelle de 90 à 100 %, un contraste de 90 à 110 % et une luminosité de ±14 niveaux. Si intégré, désactiver les transformations équivalentes du chargeur et la mosaïque. Validation et test restent déterministes.

[Avant 640 et après 416](figures/avant_apres.jpg) · [Galerie 00 à 10](figures/galerie_00.jpg) — bleu pour les personnes, jaune pour les casques, vert pour les gilets.

## Vérification et Colab

80 tests réussis, dont contrôle de tous les fichiers, lecture via YOLODataset des trois partitions sans augmentation, transformation rectangulaire, séparation, archive et import local. Les anciennes assertions sur l’étape 1 ont été actualisées pour vérifier le corpus de l’étape 3. Voir artifacts/pytest.log.

L’archive artifacts/SmartSafety416.zip mesure 8 543 965 octets (8,15 Mio). Les JPEG sont stockés directement et les textes compressés. Elle ne contient ni modèle ni cache. SHA-256 attendu

`a87a2c0091e89409a30dd6db77a4228d1a3f2d40c9cd05e7afca4c7fb8650eb1`

Dans une session Colab T4 neuve, déposer scripts/colab_import.py via le panneau Fichiers. Exécuter cette cellule puis sélectionner uniquement SmartSafety416.zip dans le sélecteur.

```python
%run /content/colab_import.py
```

Le script vérifie l’archive et les fichiers, puis adapte /content/SmartSafety416/data.yaml. La branche locale a été testée dans un dossier temporaire. Aucun transfert externe ni essai T4 effectué. Aucune extraction de caractéristiques du modèle ni aucun entraînement lancé.
