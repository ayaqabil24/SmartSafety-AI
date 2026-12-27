# SmartSafety AI

Détection de personnes, casques et gilets sur chantier avec YOLOv8n. Cette application académique locale aide un opérateur à repérer les observations à vérifier. Elle ne certifie ni le port correct des équipements ni la sécurité d’un site.

## Architecture

Le notebook 05 utilise la Tesla T4 pour adapter YOLOv8n. Les scripts d’évaluation travaillent avec le checkpoint retenu sur validation. Le service CPU reçoit les images de Streamlit ou de FastAPI. Les règles de src/compliance relient chaque EPI à une seule personne au maximum. SQLite ne conserve que les agrégats des analyses.

Le curseur de confiance modifie les nouvelles détections. L’onglet Performances reprend les mesures du test au seuil de 25 %. La démo vidéo intégrée apparaît si artifacts/extrait_train.mp4 existe. Ce clip réunit huit photos du train. Les captures locales figurent dans FINAL_DELIVERY/Captures. Les médias et les livrables contenant des informations personnelles restent hors Git.

## Démarrage Windows

Sur le poste préparé, ouvrir **Demo.cmd** pour le tableau de bord ou **Soutenance.cmd** pour ouvrir également le guide et le PDF de présentation lorsqu’il est disponible. L’interface écoute sur http://127.0.0.1:18417. Arrêter avec Ctrl+C dans la console dédiée.

Sur un nouveau poste Windows 64 bits avec Python 3.11, depuis la racine du projet dans PowerShell, créer l’environnement puis installer les versions épinglées.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 torchvision==0.29.2
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
.\Demo.cmd
```

Le dépôt de code exclut les poids et les données. Placer le checkpoint personnel vérifié dans `models/best.pt` avant lancement. Les exemples intégrés utilisent les premières images du train local. Sans le dataset, choisir Image, Vidéo ou Webcam. Ne charger que des poids de confiance.

## Utilisation

- **Démonstration** utilise des exemples déjà vus à l’apprentissage. Sélectionner un fichier puis Analyser.
- **Image** accepte JPEG, PNG et WebP. Le bandeau donne les comptes de la vue. Le tableau relie les EPI aux numéros des personnes.
- **Vidéo** accepte les conteneurs lisibles par OpenCV. Le traitement image par image limite le grand côté à 1 280 pixels, puis exporte en MP4 H.264 sans audio. Privilégier des extraits courts. Le fichier final est conservé en mémoire pour le téléchargement.
- **Webcam** propose une photo via le navigateur ou 100 images de la Logitech C270 locale sous Windows par FFmpeg DirectShow en YUY2, 320 × 240, 5 images/s demandées, sur action explicite. Le débit du flux dépend du CPU.
- **Historique local** permet de comparer les sources et d’exporter les compteurs en CSV. Les 200 dernières analyses sont conservées dans `artifacts/history.sqlite`. Les identifiants de personnes sont propres à chaque image. Les observations cumulées ne comptent pas des travailleurs uniques.

Les boîtes orange demandent une revue. Les boîtes vertes indiquent deux associations géométriques. Un casque près du haut du corps ou un gilet sur le torse doit aussi être suffisamment couvert par la boîte de la personne. En cas de scores trop proches, l’association reste incertaine. Un objet non attribué porte la mention #?. Les travailleurs hors champ, les occlusions et les EPI tenus à la main nécessitent un examen humain. Le jeu ne contient pas de vérité terrain sur l’identité des porteurs.

## API locale facultative

Le tableau de bord appelle directement le moteur partagé. Pour un client HTTP, lancer séparément les commandes suivantes dans deux terminaux.

```powershell
.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 18416
curl.exe -F "file=@data/processed_v2/images/train/v2_00000.jpg" http://127.0.0.1:18416/detect
```

Documentation interactive sur http://127.0.0.1:18416/docs. GET /health indique la présence du fichier. POST /detect accepte une image de 10 Mo maximum et retourne les coordonnées xyxy en pixels, les confiances et les associations. Réserver ces services au poste local.

## Reproductibilité

1. Consulter la [provenance](reports/PROVENANCE_V2.md) et le [rapport V2](reports/ETAPE_03_BIS_ENRICHISSEMENT.md). L’archive privée `SmartSafety416_V2.zip` contient 3 104 images à 416 × 416 et 13 476 annotations. Les classes sont 0 person, 1 helmet et 2 vest.
2. Les notebooks [04](notebooks/04_features_colab.ipynb) et [05](notebooks/05_yolov8_training_colab.ipynb) embarquent leur code. Le premier visualise le backbone. Le second travaille exclusivement sur Colab T4 avec le ZIP dans MyDrive/SmartSafetyAI. Pour reprendre une interruption, reconnecter la T4, restaurer le montage Drive et réexécuter le même notebook avec AUTO_RESUME. Utiliser un nouveau nom de run pour une autre expérience.
3. Après sélection sur validation, télécharger l’export privé. Pour une première installation, exécuter `.venv\Scripts\python scripts/import_run.py chemin_du_zip sha256_drive`. Le script vérifie l’empreinte, le CRC et les paramètres avant copie. Préserver les poids existants.
4. Pour reproduire le protocole gelé avec les données extraites dans `data/processed_v2`, lancer `.venv\Scripts\python scripts/evaluate_holdout.py`. Les résultats privés figurent dans `reports/figures/test`. Ne pas ajuster les paramètres sur ces résultats.
5. Lancer `.venv\Scripts\python -m pytest -ra` pour la suite complète sur le poste équipé des archives, données V1/V2, cartes de caractéristiques et poids. Les tests unitaires de géométrie peuvent être exécutés sans ces actifs avec `-k "single_assignment or overlap or unrelated"`.

[Caractéristiques](reports/ETAPE_04_FEATURES.md) · [Apprentissage](reports/ETAPE_05_TRAINING.md) · [Test indépendant](reports/ETAPE_06_EVALUATION.md) · [Démonstration et soutenance](docs/SOUTENANCE.md)

## Version et diffusion

La version logicielle v1.0.0 utilise le dataset V2. Ultralytics 8.4.250 indique AGPL-3.0 dans ses métadonnées. Les licences de données ne concèdent aucun droit supplémentaire sur les composants logiciels. Aucune licence générale de redistribution du code n’est ajoutée ici.


Usage académique non commercial. PPE sous CC BY 4.0 et SH17 sous CC BY-NC-SA 4.0 avec conditions Pexels. Conserver les attributions et consulter les conditions des composants, dont Ultralytics, avant toute diffusion. Ne pas inclure les archives, portraits, vidéos, captures, journaux, identifiants, poids ou fichiers de session dans un dépôt public.

## Résultats de référence

Le modèle retenu à l’époque 29 a atteint 80,34 % de mAP50 et 48,53 % de mAP50–95 sur les 449 vues du test. Pour person, l’AP50–95 a reculé de 63,06 % à 55,09 % après adaptation. Le rappel des gilets sur SH17 atteint seulement 23,64 % au seuil de 0,25. Une revue humaine reste indispensable.

[Validation de l’application](reports/ETAPE_07_APPLICATION.md) · [Audit du sujet 17](reports/AUDIT_SUJET_17.md)


## Flux de traitement et vérification

```mermaid
flowchart LR
  Streamlit --> CPU[Inférence YOLOv8n]
  FastAPI --> CPU
  CPU --> A[Association des équipements aux personnes]
  A --> B[Agrégats SQLite]
```

Pour comparer une nouvelle analyse aux mesures de référence, conserver le seuil de confiance de 25 % et le même checkpoint. Les associations restent à vérifier par un opérateur.
