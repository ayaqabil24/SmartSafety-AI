# Étape 4 — Activations du backbone YOLOv8n

**Extraction exécutée sur CPU**, en mode évaluation, sans gradient ni modification des poids. L’archive V2 est conforme à son SHA-256 et ses CRC. Le manifeste indique 3 104 vues, 13 476 boîtes et 275 groupes disjoints. L’expérience utilise les [poids COCO Ultralytics YOLOv8n](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) d’empreinte SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`.

## Échantillon reproductible

Dans chaque source de train, tirage avec random.Random(42) par identifiant trié, d’abord parmi les vues portant les trois classes puis parmi celles annotées uniquement person. Le second groupe peut contenir d’autres types de protection. Les quatre vues servent à observer les activations et ne mesurent aucune performance.

| Source | Trois classes | Personne seule dans les annotations |
|---|---|---|
| PPE | [v2_00513](figures/features/v2_00513.png) | [v2_00083](figures/features/v2_00083.png) |
| SH17 | [v2_04921](figures/features/v2_04921.png) | [v2_04595](figures/features/v2_04595.png) |

[Manifeste, empreintes et dimensions](figures/features/sample.json) · [Tableaux NPZ et planches PNG](figures/features) · [Provenance et licences](PROVENANCE_V2.md)

## Ce qui a été calculé

Lecture du JPEG préparé à 416 × 416, conversion BGR vers RGB, passage en float32 et division par 255 une seule fois. Les dix premiers modules sont exécutés dans leur ordre natif, après vérification que chacun prend la sortie précédente. Cinq activations intermédiaires sont copiées dans chaque NPZ, soit 20 tenseurs réels. Les sorties du détecteur ne sont pas nécessaires ici.

| Index et bloc | Forme N × C × H × W | Pas spatial cumulé |
|---|---|---:|
| 0 Conv | 1 × 16 × 208 × 208 | 2 |
| 2 C2f | 1 × 32 × 104 × 104 | 4 |
| 4 C2f | 1 × 64 × 52 × 52 | 8 |
| 6 C2f | 1 × 128 × 26 × 26 | 16 |
| 9 SPPF | 1 × 256 × 13 × 13 | 32 |

Une convolution applique les mêmes filtres appris à des voisinages successifs. Le bloc Conv associe convolution, normalisation par lot et activation SiLU. C2f combine des branches de traitement et concatène des cartes intermédiaires. SPPF agrège plusieurs étendues spatiales par max-pooling successif. Une position de la carte 13 × 13 est espacée de 32 pixels de sa voisine dans l’entrée. Son champ réceptif peut être bien plus large.

![Activations sur une vue SH17](figures/features/v2_04921.png)

Chaque position représente la racine de la moyenne des carrés sur les canaux. Le contraste est recalé séparément entre les centiles 1 et 99 de chaque carte. Sur v2_04921, les limites du chantier et les marges apparaissent dès le premier bloc. Les deux ouvriers proches en bas occupent peu de cellules dans la dernière carte. La couleur indique une amplitude relative. Elle ne permet ni d’attribuer une classe à une zone ni d’expliquer causalement une décision.

## Reproduction

À la racine, exécuter `.venv/Scripts/python scripts/features_v2.py` ou ouvrir [04_features_colab.ipynb](../notebooks/04_features_colab.ipynb) sur T4. Les poids sont vérifiés avant chargement. Le notebook régénère les tenseurs à partir des images et ne dépend pas des sorties CPU. Les arrondis peuvent différer entre GPU et CPU. Le fine-tuning repart des poids complets pour conserver la rétropropagation.
