# Étape 6 · Évaluation indépendante

**449 images** en test. Le meilleur checkpoint obtient une mAP50 de **80,34 %** et une mAP50–95 de **48,53 %**. À confiance 0,25 et IoU 0,50, la précision macro vaut 79,73 %, le rappel macro 74,56 % et le F1 macro 76,75 %. Chaque moyenne donne le même poids aux trois classes.

## Protocole figé

Les deux réseaux utilisent les mêmes vues à 416 × 416 sans augmentation, en lot un, seuil de collecte 0,001, NMS à 0,70 et limite de 300 détections. Les AP utilisent l’appariement par classe d’Ultralytics à dix IoU de 0,50 à 0,95. Pour le bilan à seuil fixe, les paires sont attribuées une à une par IoU décroissante à partir de 0,50, indépendamment des classes. Une erreur de classe compte pour un FP et un FN. Les courbes par classe utilisent l’appariement des AP. Le seuil de déploiement n’a pas été optimisé sur le test.

| Source | Classe | VP | FP | FN | Précision | Rappel | F1 | AP50 | AP50–95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all (449) | person | 775 | 269 | 167 | 74,23 % | 82,27 % | 78,05 % | 84,40 % | 55,09 % |
| all (449) | helmet | 372 | 46 | 135 | 89,00 % | 73,37 % | 80,43 % | 81,82 % | 50,02 % |
| all (449) | vest | 300 | 95 | 141 | 75,95 % | 68,03 % | 71,77 % | 74,80 % | 40,47 % |
| PPE (297) | person | 572 | 169 | 77 | 77,19 % | 88,14 % | 82,30 % | 89,61 % | 60,73 % |
| PPE (297) | helmet | 315 | 26 | 81 | 92,38 % | 79,55 % | 85,48 % | 89,52 % | 54,27 % |
| PPE (297) | vest | 287 | 76 | 99 | 79,06 % | 74,35 % | 76,64 % | 82,39 % | 44,67 % |
| SH17 (152) | person | 203 | 100 | 90 | 67,00 % | 69,28 % | 68,12 % | 71,98 % | 42,75 % |
| SH17 (152) | helmet | 57 | 20 | 54 | 74,03 % | 51,35 % | 60,64 % | 54,71 % | 36,36 % |
| SH17 (152) | vest | 13 | 19 | 42 | 40,62 % | 23,64 % | 29,89 % | 22,16 % | 11,35 % |

## Référence COCO et comparaison

| Source | Classe | VP | FP | FN | Précision | Rappel | F1 | AP50 | AP50–95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all (449) | person | 744 | 92 | 198 | 89,00 % | 78,98 % | 83,69 % | 85,67 % | 63,06 % |
| PPE (297) | person | 525 | 60 | 124 | 89,74 % | 80,89 % | 85,09 % | 88,13 % | 66,11 % |
| SH17 (152) | person | 219 | 32 | 74 | 87,25 % | 74,74 % | 80,51 % | 80,22 % | 56,42 % |

Seule la catégorie person est commune. L’écart après adaptation est de -1.26 points d’AP50 et -7.97 points d’AP50–95. La référence filtre les autres classes COCO. L’adaptation conserve ses trois sorties. Il n’existe aucune référence casque ou gilet dans ce modèle COCO.

## Matrice de confusion

Lignes annotées, colonnes prédites. Le fond correspond aux objets sans appariement.

| Réel / prédit | person | helmet | vest | fond |
|---|---:|---:|---:|---:|
| person | 775 | 0 | 0 | 167 |
| helmet | 0 | 372 | 2 | 133 |
| vest | 8 | 1 | 300 | 132 |
| fond | 261 | 45 | 93 | 0 |

La dernière colonne compte 432 objets sans prédiction appariée et la dernière ligne 399 détections sans annotation appariée. Les erreurs peuvent résulter d’une localisation insuffisante, d’une occultation ou de conventions d’annotation. Ces compteurs ne suffisent pas à déterminer leur cause. Les six premières vues présentant des objets non appariés sont conservées localement avec les FN en orange et les FP en rouge.

### Inspection visuelle des trois premiers cas

- [v2_00118](figures/test/v2_00118.jpg) montre une détection de gilet sur une partie du pull rouge et les mains, à côté de la personne en jaune.
- [v2_00119](figures/test/v2_00119.jpg) montre une boîte prédite centrée sur le torse alors que la référence inclut les manches et descend davantage. Une différence de cadrage produit ici simultanément un FP et un FN.
- [v2_00120](figures/test/v2_00120.jpg) montre un gilet orange vu de dos, sans correspondance au seuil fixé. La scène ne permet pas à elle seule de conclure à un effet de la couleur ou de l’orientation.

## Vitesse locale

Sur CPU, deux threads PyTorch et quatre images de chauffe du train, le réseau adapté prend en moyenne 132.39 ms pour la passe réseau. L’appel predict prend 138.28 ms en moyenne, médiane 70.09 ms, p95 299.89 ms, soit 7.23 images/s. La référence COCO atteint 9.24 images/s. Lecture disque, dessin, encodage et interface sont exclus.

## Portée

Les images issues d’une même famille ne sont pas des observations indépendantes. Les deux sources diffèrent en cadrage et conventions d’annotation. Le test porte sur la détection et n’établit ni l’exactitude des associations personne–EPI ni celle d’une décision de conformité. Toute modification issue de ce bilan appellera un nouveau jeu indépendant.

[PR](figures/test/PR.png) · [F1](figures/test/F1.png) · [Confusion](figures/test/confusion.png) · [Pertes](figures/test/loss.png) · [Erreurs par vue](figures/test/unmatched.csv) · [Mesures brutes](figures/test/best.json) · [COCO](figures/test/coco.json)
