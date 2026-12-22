"""Rédiger les rapports locaux à partir des mesures, sans nouvelle inférence."""
import csv
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/"reports"
TEST = REPORT/"figures/test"
RUN = ROOT/"artifacts/v2_seed42_100"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def pct(x):
    return f"{x*100:.2f} %".replace(".",",")


def performance(report,base=False):
    lines=["| Source | Classe | VP | FP | FN | Précision | Rappel | F1 | AP50 | AP50–95 |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for src in ["all","PPE","SH17"]:
        group=report[src]
        for name in (["person"] if base else ["person","helmet","vest"]):
            s=group[name]
            lines.append(f"| {src} ({group['images']}) | {name} | {s['TP']} | {s['FP']} | {s['FN']} | "+
                         " | ".join(pct(s[k]) for k in ["precision","recall","F1","AP50","AP50_95"])+" |")
    return "\n".join(lines)


def write():
    with (RUN/"results.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    args=yaml.safe_load((RUN/"args.yaml").read_text())
    aux=RUN.parent/(RUN.name+"_metrics")
    best=load(aux/"best_val.json")
    initial=load(aux/"coco_val.json")
    test=load(TEST/"best.json")
    coco=load(TEST/"coco.json")
    top=max(rows,key=lambda r:float(r["metrics/mAP50-95(B)"]))
    val=["| Source | Classe | Objets | AP50 | AP50–95 |","|---|---|---:|---:|---:|"]
    for source in ["all","PPE","SH17"]:
        for name,s in [("COCO person",initial[source]["person"])]+[(n,best[source][n]) for n in ["person","helmet","vest"]]:
            val.append(f"| {source} | {name} | {s['n']} | {pct(s['AP50'])} | {pct(s['AP50_95'])} |")
    training=f"""# Étape 5 · Fine-tuning YOLOv8n

Le calcul sur Google Colab Tesla T4 a produit **{len(rows)} époques** sur un maximum de 100. Le dernier temps cumulé du journal est de {float(rows[-1]['time'])/60:.2f} minutes. Le maximum de mAP50–95 du CSV atteint {pct(float(top['metrics/mAP50-95(B)']))} à l’époque {top['epoch']}. Le checkpoint utilisé est best.pt choisi par Ultralytics sur validation. Les scores recalculés ci-dessous peuvent varier avec la précision numérique et le regroupement en lots.

## Configuration observée

Le notebook 05 vérifie la T4, les empreintes de l’archive et des poids COCO ainsi que le mapping 0 person, 1 helmet, 2 vest. Le YAML d’apprentissage expose 2 129 vues train et 526 vues validation. Les 449 vues test restent en dehors de la sélection. Le manifeste recense 275 groupes. Le contrôle des groupes et empreintes ne garantit pas l’absence de tout lien visuel entre sources.

- Ultralytics 8.4.250, PyTorch 2.14.1+cu130, CUDA 13.0, périphérique {args['device']}.
- Entrée {args['imgsz']} px, batch {args['batch']} déterminé par paliers de VRAM libre, AMP {args['amp']}, {args['workers']} workers.
- {args['optimizer']}, taux initial {args['lr0']}, graine {args['seed']}, mode déterministe {args['deterministic']}, patience {args['patience']}. Les résultats peuvent varier entre matériels.
- Retournement horizontal {args['fliplr']}, translation {args['translate']}, échelle {args['scale']}, saturation {args['hsv_s']}, luminosité {args['hsv_v']}. Mosaïque et MixUp désactivés.
- Sauvegarde Drive de best.pt et last.pt avec sauvegarde périodique toutes les {args['save_period']} époques. La reprise depuis last.pt en cours de run nécessite une session reconnectée et le remontage de Drive. Les poids finaux allégés peuvent ne plus contenir l’optimiseur.

## Validation recalculée sur T4

{chr(10).join(val)}

Moyenne des trois classes après adaptation, mAP50 {pct(best['all']['mean_AP50'])} et mAP50–95 {pct(best['all']['mean_AP50_95'])}. Les 419 vues PPE de validation appartiennent toutes à la famille pos_ (79,66 % du total). Les 107 autres viennent de SH17. Cette concentration limite la généralisation. Les mesures de précision et rappel dans les JSON de validation utilisent un maximum de F1 lissé propre à chaque population.

Fichiers privés locaux dans artifacts/{RUN.name} et artifacts/{RUN.name}_metrics. Voir [journal](../artifacts/{RUN.name}/results.csv), [paramètres](../artifacts/{RUN.name}/args.yaml), [pertes](figures/test/loss.png), [référence CPU historique](baseline_coco.json) et [test indépendant](ETAPE_06_EVALUATION.md).

Empreinte SHA-256 de best.pt

```
{test['sha256']}
```
"""
    (REPORT/"ETAPE_05_TRAINING.md").write_text(training,encoding="utf8")
    s=test["all"]
    delta=[100*(s["person"][k]-coco["all"]["person"][k]) for k in ("AP50","AP50_95")]
    cm=s["confusion"]
    conf="\n".join("| "+name+" | "+" | ".join(map(str,row))+" |" for name,row in zip(["person","helmet","vest","fond"],cm))
    evaluation=f"""# Étape 6 · Évaluation indépendante

**449 images** en test. Le meilleur checkpoint obtient une mAP50 de **{pct(s['AP50'])}** et une mAP50–95 de **{pct(s['AP50_95'])}**. À confiance 0,25 et IoU 0,50, la précision macro vaut {pct(s['precision'])}, le rappel macro {pct(s['recall'])} et le F1 macro {pct(s['F1'])}. Chaque moyenne donne le même poids aux trois classes.

## Protocole figé

Les deux réseaux utilisent les mêmes vues à 416 × 416 sans augmentation, en lot un, seuil de collecte 0,001, NMS à 0,70 et limite de 300 détections. Les AP utilisent l’appariement par classe d’Ultralytics à dix IoU de 0,50 à 0,95. Pour le bilan à seuil fixe, les paires sont attribuées une à une par IoU décroissante à partir de 0,50, indépendamment des classes. Une erreur de classe compte pour un FP et un FN. Les courbes par classe utilisent l’appariement des AP. Le seuil de déploiement n’a pas été optimisé sur le test.

{performance(test)}

## Référence COCO et comparaison

{performance(coco,True)}

Seule la catégorie person est commune. L’écart après adaptation est de {delta[0]:+.2f} points d’AP50 et {delta[1]:+.2f} points d’AP50–95. La référence filtre les autres classes COCO. L’adaptation conserve ses trois sorties. Il n’existe aucune référence casque ou gilet dans ce modèle COCO.

## Matrice de confusion

Lignes annotées, colonnes prédites. Le fond correspond aux objets sans appariement.

| Réel / prédit | person | helmet | vest | fond |
|---|---:|---:|---:|---:|
{conf}

La dernière colonne compte {sum(r[-1] for r in cm[:-1])} objets sans prédiction appariée et la dernière ligne {sum(cm[-1])} détections sans annotation appariée. Les erreurs peuvent résulter d’une localisation insuffisante, d’une occultation ou de conventions d’annotation. Ces compteurs ne suffisent pas à déterminer leur cause. Les six premières vues présentant des objets non appariés sont conservées localement avec les FN en orange et les FP en rouge.

### Inspection visuelle des trois premiers cas

- [v2_00118](figures/test/v2_00118.jpg) montre une détection de gilet sur une partie du pull rouge et les mains, à côté de la personne en jaune.
- [v2_00119](figures/test/v2_00119.jpg) montre une boîte prédite centrée sur le torse alors que la référence inclut les manches et descend davantage. Une différence de cadrage produit ici simultanément un FP et un FN.
- [v2_00120](figures/test/v2_00120.jpg) montre un gilet orange vu de dos, sans correspondance au seuil fixé. La scène ne permet pas à elle seule de conclure à un effet de la couleur ou de l’orientation.

## Vitesse locale

Sur CPU, deux threads PyTorch et quatre images de chauffe du train, le réseau adapté prend en moyenne {test['network_ms']:.2f} ms pour la passe réseau. L’appel predict prend {test['mean_ms']:.2f} ms en moyenne, médiane {test['median_ms']:.2f} ms, p95 {test['p95_ms']:.2f} ms, soit {test['fps']:.2f} images/s. La référence COCO atteint {coco['fps']:.2f} images/s. Lecture disque, dessin, encodage et interface sont exclus.

## Portée

Les images issues d’une même famille ne sont pas des observations indépendantes. Les deux sources diffèrent en cadrage et conventions d’annotation. Le test porte sur la détection et n’établit ni l’exactitude des associations personne–EPI ni celle d’une décision de conformité. Toute modification issue de ce bilan appellera un nouveau jeu indépendant.

[PR](figures/test/PR.png) · [F1](figures/test/F1.png) · [Confusion](figures/test/confusion.png) · [Pertes](figures/test/loss.png) · [Erreurs par vue](figures/test/unmatched.csv) · [Mesures brutes](figures/test/best.json) · [COCO](figures/test/coco.json)
"""
    (REPORT/"ETAPE_06_EVALUATION.md").write_text(evaluation,encoding="utf8")


if __name__=="__main__":
    write()

