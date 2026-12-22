# SmartSafety AI — Guide oral EMSI

**5ᵉ année IA & Data.** Prévoir environ 10 minutes dont deux pour la démonstration. Garder le PDF, le clip et le dossier de captures accessibles hors ligne.

## Discours par diapositive

### 1. SmartSafety AI

Bonjour. Un casque visible sur une photo appartient-il à la personne que l’on contrôle ? Cette question guide mon projet. Je vais distinguer ce que le modèle détecte de ce que l’on peut conclure sur le port des équipements.

### 2. À qui appartient le casque ?

Dans cette scène, une boîte rouge signale un faux positif sur le pull d’un travailleur. La proximité du gilet d’une autre personne rend la lecture délicate. Une décision globale sur l’image ne suffit donc pas.

### 3. Objectifs du sujet 17

J’ai choisi trois sorties pour couvrir les deux équipements demandés et leur porteur. Le cahier des charges vise l’image. J’ai ajouté la vidéo et la webcam pour démontrer le traitement séquentiel.

### 4. De la détection à la revue individuelle

La détection produit des rectangles et des scores. Pour un casque, je privilégie le haut du corps. Pour un gilet, je cherche le torse. La distance au centre attendu départage les candidats. Ces règles restent à évaluer avec des associations annotées.

### 5. Architecture du système

Le fichier de configuration d’apprentissage exclut la partition de test. Après vérification des empreintes, le poste local charge best.pt. L’interface appelle directement le même service que l’API, ce qui évite un aller-retour réseau.

### 6. 3 104 images et 13 476 annotations

La première version conservait 130 images. Pour préserver la provenance, j’ai écarté les mosaïques dont je ne pouvais pas retrouver les composants. J’ai vérifié le sens des étiquettes des deux nouvelles sources, sans transformer les indications d’absence en équipements présents.

### 7. 275 groupes pour limiter les fuites

Je vérifie les empreintes exactes et perceptuelles, y compris en miroir. Je garde ensemble les familles de fichiers et les photographes proches. Seul le train reçoit des variations de couleur, d’échelle et de position. La famille pos_ concentre 419 vues de validation.

### 8. YOLOv8n extrait des motifs à plusieurs échelles

J’ai enregistré les activations de cinq couches du réseau préentraîné. Leur amplitude résume les canaux. Le contraste varie d’une carte à l’autre. Une zone claire n’apporte donc aucune preuve causale sur la décision du détecteur.

### 9. La validation retient l’époque 29

Le transfert commence avec les poids COCO. La tête s’adapte aux trois classes. Les pertes décrivent la position, la classification et les distances aux bords. Le choix du checkpoint suit la mAP50–95 de validation, qui culmine à 45,42 % dans le journal.

### 10. Le test indépendant couvre 449 images

Chaque courbe exprime le compromis entre précision et rappel. Le seuil de confiance à 25 % était fixé avant le test. La moyenne sur dix seuils de recouvrement pénalise davantage les erreurs de localisation.

### 11. Les erreurs dépassent les confusions de classes

Je lis les annotations en ligne et les prédictions en colonne. Le fond à droite matérialise les objets manqués. Onze erreurs supplémentaires confondent deux classes. Chacune ajoute un faux positif et un faux négatif.

### 12. Une alerte appelle un contrôle visuel

Sur cet exemple du train, je lis les identifiants de personnes et d’équipements. Une non-détection peut venir d’une occlusion. Les données ne fournissent pas les liens entre porteurs et équipements qui permettraient de mesurer l’exactitude de cette règle.

### 13. Inspection d’une image dans SmartSafety AI

Je commence la démonstration au seuil de référence. J’ouvre la vue v2_00000 puis les coordonnées des prédictions. Cet exemple illustre le fonctionnement et ne contribue pas aux scores du test indépendant.

### 14. Démonstration vidéo et webcam

L’historique montre le montage de test. Chaque personne peut compter plusieurs fois. La webcam fournit un flux distinct à 320 par 240. J’utilise le clip pour la soutenance si je ne peux pas filmer les personnes présentes.

### 15. Deux limites guident la suite du projet

Le transfert ajoute deux classes utiles, mais la localisation des personnes baisse de 7,97 points d’AP50–95. Je propose de comparer le gel partiel du réseau et différentes résolutions sur une validation mieux équilibrée, puis de tester sur des sites inédits. À ce stade, le système sert à la revue humaine.

## Démonstration en deux minutes

1. Avant la séance, lancer Soutenance.cmd. Vérifier le tableau de bord sur http://127.0.0.1:18417 et conserver la confiance à 25 %. Le premier chargement peut prendre quelques secondes.
2. Ouvrir Démonstration, sélectionner v2_00000 et cliquer sur Analyser. Montrer deux personnes avec deux équipements associés chacune. Déplier les coordonnées et exporter le PNG.
3. Sélectionner v2_00001 pour observer des gilets non détectés puis v2_00003 pour une scène à six personnes dont trois à vérifier. Les exemples viennent du train. Dire « Le système demande une vérification. Une occultation reste possible. »
4. Cocher Démo vidéo. Le clip assemble huit images différentes en quatre secondes. Lancer l’analyse et ouvrir l’historique. Les 29 observations du premier essai incluent des répétitions possibles. Les 23 alertes ne désignent pas 23 travailleurs distincts.
5. Avec l’accord des personnes filmées, choisir Webcam puis Flux local C270 et Analyser. Le flux s’arrête après 100 images. Ne pas filmer le jury sans accord. Le mode photo dépend de la permission du navigateur.
6. Montrer les courbes de l’onglet Performances. Faire varier le seuil pour une nouvelle inspection, puis rétablir 25 %. Les résultats historiques du test restent fixes. Terminer sur les deux limites de la diapositive 15.

## Questions probables du jury

**Pourquoi la détection plutôt que la classification ?** Une classification résume l’image. La détection renvoie une classe, une confiance et un rectangle par instance. La segmentation irait jusqu’au pixel et nécessiterait d’autres annotations.

**Comment fonctionne un CNN ?** Un filtre parcourt des voisinages et calcule des sommes pondérées. Les mêmes poids servent partout. Les non-linéarités permettent de combiner ces réponses. Les couches profondes couvrent des régions plus larges. Les activations extraites ne sont pas des explications causales.

**Pourquoi YOLOv8n ?** Le sujet autorise sa variante nano. Sa taille permet l’inférence CPU. Le backbone extrait les cartes, le cou fusionne les échelles et la tête estime les classes et les distances aux bords. Les niveaux de pas 8, 16 et 32 donnent 52, 26 et 13 positions par axe pour 416 pixels.

**Comment représentez-vous les boîtes ?** Un label YOLO contient la classe puis le centre x, le centre y, la largeur et la hauteur divisés par les dimensions correspondantes. Le rendu emploie les coins en pixels.

**IoU et NMS sont-elles identiques ?** L’IoU divise l’aire commune par celle de l’union. La NMS trie les prédictions par confiance et élimine les doublons de même classe dont l’IoU dépasse 0,70. Le bilan à seuil fixe apparie prédiction et vérité à partir de 0,50.

**Comment apprend le modèle ?** Le transfert réutilise des poids COCO. Chaque mini-lot produit une perte de classification, de localisation et de distribution des distances (DFL). La rétropropagation calcule les gradients et AdamW ajuste les paramètres. AMP utilise une précision mixte. La validation choisit le checkpoint sans mettre à jour les poids.

**Comment calculez-vous les scores ?** Précision = VP/(VP+FP), rappel = VP/(VP+FN), F1 = 2VP/(2VP+FP+FN). Chaque classe pèse autant dans le F1 macro. L’AP résume la courbe précision-rappel. La mAP50 moyenne les AP à IoU 0,50. La mAP50–95 ajoute dix seuils de 0,50 à 0,95 par pas de 0,05.

**Pourquoi 45,42 %, 45,98 % et 48,53 % ?** Le premier chiffre est le maximum du journal de validation. Le deuxième provient de la réévaluation du meilleur fichier sur validation avec le protocole commun. Le dernier concerne les 449 images de test. Les procédures et les populations diffèrent.

**Pourquoi les résultats des personnes baissent-ils ?** L’AP50–95 recule de 7,97 points sur le test. Le rappel à seuil fixe augmente, mais on observe 269 faux positifs au lieu de 92. Un changement de domaine ou de conventions est plausible. Une ablation contrôlée serait nécessaire pour identifier la cause.

**Pourquoi SH17 pose-t-il problème ?** Le modèle retrouve 13 des 55 gilets de SH17 contre 287 sur 386 pour PPE. Le vêtement, l’échelle et les annotations peuvent varier. Les petits effectifs et le regroupement des vues rendent toute attribution causale fragile.

**Quels risques de fuite subsistent ?** SHA-256, empreinte perceptuelle et regroupement par familles et photographes limitent les recouvrements. Une scène sans identifiant peut échapper au filtrage. La validation contient 419 vues de la même famille.

**Une personne en vert est-elle conforme ?** Le programme associe deux objets par leur géométrie. Il ne vérifie ni l’attache du casque ni la certification du gilet. Il faut annoter des couples porteur–EPI et évaluer les décisions séparément.

**Est-ce du temps réel ?** Le test CPU donne 7,23 prédictions/s en moyenne hors affichage et encodage. La caméra demande 5 images/s. Le débit réellement affiché de bout en bout n’a pas été chronométré.

**Pourquoi éviter de régler le seuil sur le test ?** Cela biaiserait la mesure finale. Une nouvelle optimisation utiliserait la validation et un nouveau test indépendant.

## Secours

- Si la C270 est indisponible, sélectionner Démonstration et le montage vidéo. Ne pas modifier les autorisations système pendant la séance.
- Si le navigateur ne s’ouvre pas, essayer http://127.0.0.1:18417 puis Demo.cmd. Ne pas arrêter un autre processus qui utilise ce port.
- Si les poids sont absents, conserver les captures et le PDF. Annoncer qu’il s’agit d’une exécution antérieure. Les poids privés ne sont pas dans GitHub.
- En cas de question hors protocole, distinguer mesure, hypothèse et expérience future. Ne pas annoncer un taux de conformité terrain.
