# Étape 7 · Validation applicative

Le tableau de bord et l’API partagent le checkpoint local best.pt. Les tests finaux couvrent 112 cas. Lors du premier passage, 111 ont réussi. Le test d’interface comptait les sept indicateurs de la page au lieu des quatre de l’inspection. Une fois les vérifications séparées par onglet, il a réussi lors de la relance ciblée. Les journaux sont final_tests.log et retest.log sous artifacts.

## Essais observés

- L’exemple train v2_00000 produit deux personnes avec deux équipements associés chacune. Les essais répétés sur la même image figurent séparément dans l’historique.
- Un MP4 de huit photos consécutives du train triées par nom, à deux images par seconde, a été importé dans l’interface. Les huit images ont donné 29 observations et 23 cas à vérifier. Ce sont des détections cumulées. La relecture du MP4 annoté est vérifiée sur un clip de trois vues dans la suite automatisée.
- La webcam Logitech C270 apparaît dans Windows. Media Foundation avait renvoyé -1072875772, DirectShow par index avait échoué et FFmpeg en réglage implicite avait renvoyé une erreur d’entrée/sortie. La capture par nom, en YUY2 à 320 × 240 et 5 images/s demandées, a fonctionné. Le diagnostic sur trois images puis AppTest sur 100 images réelles ont validé le traitement, les aperçus et les compteurs. Le flux est libéré et aucun média webcam personnel ne figure dans les livrables. La cause exacte du premier échec reste inconnue.
- Les deux lanceurs ont renvoyé le code 0 en mode --check. Le serveur local répond à /_stcore/health. L’autorisation de prise de photo du navigateur est distincte du test matériel du flux local.
- Les associations sont géométriques. Les données ne contiennent pas de paires porteur–équipement permettant de mesurer la précision des décisions de conformité.

## Contrôles fonctionnels

Les douze contrôles du projet ont été exercés. Ce décompte ne mesure ni la performance terrain ni la disponibilité sur un autre poste.

| Contrôle | État |
|---|---|
| Intégrité de l’archive et annotations V2 | Validé |
| Séparation des partitions selon les contrôles disponibles | Validé |
| Fine-tuning Colab T4 | Validé |
| Sauvegarde Drive et import des deux checkpoints | Validé |
| Évaluation sur test et comparaison COCO | Validé |
| Courbes, matrice et revue d’erreurs | Validé |
| Détection d’image et API | Validé |
| Traitement vidéo et relecture automatisée | Validé |
| Tableau de bord, historique et captures | Validé |
| Suite complète après correction | Validé |
| Documentation et lanceurs présents | Validé |
| Essai de la caméra physique | Validé sur la C270 locale |

[Inspection](captures/inspection.jpg) · [Historique](captures/historique.jpg) · [Guide](../docs/SOUTENANCE.md)
