# Étape 5 · Fine-tuning YOLOv8n

Le calcul sur Google Colab Tesla T4 a produit **39 époques** sur un maximum de 100. Le dernier temps cumulé du journal est de 13.68 minutes. Le maximum de mAP50–95 du CSV atteint 45,42 % à l’époque 29. Le checkpoint utilisé est best.pt choisi par Ultralytics sur validation. Les scores recalculés ci-dessous peuvent varier avec la précision numérique et le regroupement en lots.

## Configuration observée

Le notebook 05 vérifie la T4, les empreintes de l’archive et des poids COCO ainsi que le mapping 0 person, 1 helmet, 2 vest. Le YAML d’apprentissage expose 2 129 vues train et 526 vues validation. Les 449 vues test restent en dehors de la sélection. Le manifeste recense 275 groupes. Le contrôle des groupes et empreintes ne garantit pas l’absence de tout lien visuel entre sources.

- Ultralytics 8.4.250, PyTorch 2.14.1+cu130, CUDA 13.0, périphérique 0.
- Entrée 416 px, batch 16 déterminé par paliers de VRAM libre, AMP True, 2 workers.
- AdamW, taux initial 0.001, graine 42, mode déterministe True, patience 10. Les résultats peuvent varier entre matériels.
- Retournement horizontal 0.5, translation 0.05, échelle 0.1, saturation 0.1, luminosité 0.15. Mosaïque et MixUp désactivés.
- Sauvegarde Drive de best.pt et last.pt avec sauvegarde périodique toutes les 5 époques. La reprise depuis last.pt en cours de run nécessite une session reconnectée et le remontage de Drive. Les poids finaux allégés peuvent ne plus contenir l’optimiseur.

## Validation recalculée sur T4

| Source | Classe | Objets | AP50 | AP50–95 |
|---|---|---:|---:|---:|
| all | COCO person | 1320 | 86,21 % | 60,03 % |
| all | person | 1320 | 84,03 % | 53,27 % |
| all | helmet | 423 | 67,66 % | 40,05 % |
| all | vest | 648 | 81,70 % | 44,63 % |
| PPE | COCO person | 1053 | 91,86 % | 63,33 % |
| PPE | person | 1053 | 89,48 % | 57,17 % |
| PPE | helmet | 318 | 80,82 % | 48,59 % |
| PPE | vest | 596 | 85,72 % | 46,87 % |
| SH17 | COCO person | 267 | 64,93 % | 46,96 % |
| SH17 | person | 267 | 61,37 % | 37,51 % |
| SH17 | helmet | 105 | 29,31 % | 15,05 % |
| SH17 | vest | 52 | 28,06 % | 16,14 % |

Moyenne des trois classes après adaptation, mAP50 77,80 % et mAP50–95 45,98 %. Les 419 vues PPE de validation appartiennent toutes à la famille pos_ (79,66 % du total). Les 107 autres viennent de SH17. Cette concentration limite la généralisation. Les mesures de précision et rappel dans les JSON de validation utilisent un maximum de F1 lissé propre à chaque population.

Fichiers privés locaux dans artifacts/v2_seed42_100 et artifacts/v2_seed42_100_metrics. Voir [journal](../artifacts/v2_seed42_100/results.csv), [paramètres](../artifacts/v2_seed42_100/args.yaml), [pertes](figures/test/loss.png), [référence CPU historique](baseline_coco.json) et [test indépendant](ETAPE_06_EVALUATION.md).

Empreinte SHA-256 de best.pt

```
c87808d6da5b02e997a123fbb63c20f42976486217e963b260925af856b63b90
```
