# Vérification du sujet 17 de vision par ordinateur

Source de référence : Cahiers_de_Charges_Pipelines_Complets.docx, rubrique Detection of Personal Protective Equipment (Image).

| Point | Constat | Éléments de preuve |
|---|---|---|
| Hard Hat Workers | Base suggérée. PPE et SH17 couvrent aussi les gilets. | Rapports 02 et 03 bis et PROVENANCE_V2.md |
| Réduction à 416 × 416 | Effectuée avec marges et transformation des boîtes | tests/test_v2.py et rapport 03 bis |
| Cartes du réseau préentraîné | Cinq couches YOLOv8n sur quatre vues du train | Rapport 04 et scripts/features_v2.py |
| Apprentissage de deux à trois classes | Fine-tuning réel de trois classes, 39 époques sur Tesla T4 | Rapport 05 et notebook 05 |
| Inférence CPU et boîtes | Exécutée sur images avec scores, rectangles et identifiants | Rapports 06 et 07 |
| Reconnaissance de la conformité | Estimation individuelle et signalement des cas à vérifier | src/compliance/association.py et tests/test_dashboard.py |

Les quatre phases sont implémentées. Le dernier critère reste limité à une décision heuristique. L’exactitude des associations et le port réglementaire ne sont pas mesurés. La caméra et la vidéo étendent le sujet image. Le sujet ne fixe aucun objectif chiffré de débit ou de précision.
