"""Generate self-contained, output-free notebooks from the versioned Python sources."""
import json
from pathlib import Path
import yaml

def code(s):
    return dict(cell_type="code",source=s.strip().splitlines(True),metadata={},outputs=[],execution_count=None)

def md(s):
    return dict(cell_type="markdown",source=s.strip().splitlines(True),metadata={})

def source(name):
    return Path("scripts/"+name+".py").read_text(encoding="utf-8-sig").split('if __name__')[0].replace("from experiment_v2 import *","")

def write(name,cells):
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(accelerator="GPU",colab=dict(gpuType="T4"),
        kernelspec=dict(name="python3",display_name="Python 3",language="python")),
        cells=[dict(c,id=f"cell-{i:02}") for i,c in enumerate(cells)])
    Path("notebooks/"+name+".ipynb").write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf-8")

def common(title):
    return [md("# SmartSafety AI · "+title+"""

Dans un runtime Colab neuf, choisir GPU T4 puis exécuter dans l’ordre. Importer uniquement SmartSafety416_V2.zip. Le ZIP est contrôlé par son empreinte intégrée. Les sorties restent temporaires sans Drive. Pour les conserver sur Drive, activer USE_DRIVE et accorder le montage. Utiliser un espace privé et respecter NOTICE.txt. Aucun score sur test.

Pour reprendre le notebook 05 après interruption, réutiliser le même Drive et le même RUN, garder AUTO_RESUME actif puis relancer toutes les cellules. Sans Drive, remettre les fichiers sauvegardés du run sous /content/SmartSafetyAI/05/<RUN>/ avant la cellule de reprise, notamment weights/last.pt, weights/best.pt et results.csv. Seuls les checkpoints personnels de cette expérience sont admis."""),
    code("""USE_DRIVE = True
AUTO_RESUME = True
RUN = "v2_seed42_100"
import os, sys, subprocess
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
subprocess.check_call([sys.executable,"-m","pip","install","-q","ultralytics==8.4.250","matplotlib","polars","scipy","pyyaml"])"""),
    md("## Fonctions de contrôle et de mesure\nLa référence COCO est mesurée sur person uniquement. La confiance minimale est 0,001 et la NMS utilise une IoU de 0,7."),
    code(source("experiment_v2")),
    code("""from google.colab import files
import ultralytics, torchvision
assert ultralytics.__version__=="8.4.250"
def require_t4():
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Sélectionner un GPU T4 dans Colab")
    return torch.cuda.mem_get_info(0)[0]/2**30
free=require_t4()
print(torch.__version__, torchvision.__version__,torch.version.cuda,torch.cuda.get_device_name(0), free,"Gio libres")
assert torchvision.ops.nms(torch.tensor([[1.,1.,3.,3.]],device="cuda"),torch.ones(1,device="cuda"),.5).numel()==1
base=Path("/content/SmartSafetyAI")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    base=Path("/content/drive/MyDrive/SmartSafetyAI")
base.mkdir(parents=True,exist_ok=True)
archive=Path("/content/SmartSafety416_V2.zip")
import shutil
if USE_DRIVE and (base/archive.name).is_file():
    if not archive.exists() or sha(archive)!=ZIP_SHA:
        shutil.copyfile(base/archive.name,archive)
if not archive.exists():
    uploaded=files.upload()
    if archive.name not in uploaded:
        raise ValueError("Importer SmartSafety416_V2.zip dans /content")
    del uploaded
root=Path("/content/SmartSafety416_V2")
rows=prepare(archive,root)
w=weights(Path("/content/yolov8n.pt"))
print(Counter(r["split"] for r in rows), NAMES, sha(w))""")]

def generate():
    write("04_features_colab",common("04 · Activations du backbone")+[
        md("""## Extraction sur train
Une vue des trois classes et une vue avec seulement person pour chaque source. Exécution en mode évaluation sans gradient. Les cinq sorties sont enregistrées en float32 dans chaque NPZ. Chaque image affiche la moyenne quadratique des canaux entre ses centiles 1 et 99. Le jaune indique une réponse locale forte relativement à la carte. Les amplitudes ne sont pas comparables entre cartes et ne fournissent aucune explication causale."""),
        code(source("features_v2")),
        code("""from IPython.display import display,Image
import shutil
dest=base/"04"
sample=extract(YOLO(w),root,rows,"cuda:0",dest)
for r in sample:
    print(r)
    display(Image(filename=str(dest/(r["id"]+".png"))))
if not USE_DRIVE:
    files.download(shutil.make_archive("/content/features_v2","zip",dest))""")])
    cfg=yaml.safe_load(Path("configs/yolov8n_v2.yaml").read_text())
    write("05_yolov8_training_colab",common("05 · Fine-tuning YOLOv8n")+[
        md("""## Protocole
Le groupe pos_ couvre 419 vues de validation sur 526. Comparer séparément les deux sources. Le modèle COCO ne possède ni casque ni gilet. Seule la différence d’AP person est directement comparable. La sélection repose sur la mAP50–95 des trois classes de validation. Le fichier development.yaml exclut le test."""),
        code("""import re, shutil
assert re.fullmatch(r"[A-Za-z0-9_-]+",RUN)
project=base/"05"
run=project/RUN
last=run/"weights/last.pt"
best=run/"weights/best.pt"
RESUME=AUTO_RESUME and last.is_file()
if run.exists() and not RESUME:
    raise FileExistsError("Run incomplet sans last.pt. Inspecter les sorties avant reprise.")
aux=project/(RUN+"_metrics")
aux.mkdir(parents=True,exist_ok=True)
(aux/"environment.txt").write_bytes(subprocess.check_output([sys.executable,"-m","pip","freeze"]))
ref=aux/"coco_val.json"
before=json.loads(ref.read_text()) if RESUME and ref.exists() else evaluate(YOLO(w),root,rows,0,ref,True)
torch.cuda.empty_cache()"""),
        md("## Apprentissage sur T4 uniquement\nDeux workers, taille de lot selon la mémoire libre. Après interruption, les poids de reprise doivent encore contenir l’optimiseur. Un run terminé est évalué directement avec la dernière cellule de mesure."),
        code("cfg="+repr(cfg)+"""
free=require_t4()
batch=16 if free>=10 else 8 if free>=6 else 4
dev=str(root/"development.yaml")
assert yaml.safe_load(Path(dev).read_text())==dict(path=str(root),names=NAMES,train="images/train",val="images/val")
def verify_head(trainer):
    assert trainer.data["names"]==dict(enumerate(NAMES))
    assert trainer.model.model[-1].nc==3
    assert Path(trainer.data["train"]).resolve()==root/"images/train"
    assert Path(trainer.data["val"]).resolve()==root/"images/val"
model=YOLO(last if RESUME else w)
model.add_callback("on_train_start",verify_head)
if RESUME:
    args=model.ckpt["train_args"]
    assert args["data"]==dev and args["epochs"]==100 and args["imgsz"]==416
    if model.ckpt.get("optimizer") is not None and model.ckpt["epoch"]>=0:
        model.train(resume=True,device=0)
    else:
        assert model.ckpt["epoch"]==-1 and best.is_file()
        print("Run terminé, passage aux métriques")
else:
    if run.exists():
        raise FileExistsError(run)
    model.train(data=dev,project=str(project),name=RUN,batch=batch,**cfg)
assert last.exists() and best.exists()
print(run)"""),
        md("## Mesures après adaptation\nLire les courbes et les mesures par source. Les résultats de validation ne constituent pas une estimation indépendante sur test."),
        code("""from IPython.display import display,Image
import pandas as pd
require_t4()
history=pd.read_csv(run/"results.csv")
display(history.tail())
if (run/"results.png").exists():
    display(Image(filename=str(run/"results.png")))
after=evaluate(YOLO(best),root,rows,0,aux/"best_val.json",False)
comparison={s:{key:after[s]["person"][key]-before[s]["person"][key] for key in ("AP50","AP50_95")} for s in before}
print("Écarts absolus person après moins avant",comparison)
(aux/"comparison.json").write_text(json.dumps(comparison,indent=2))
print("SHA-256 best / last",sha(best),sha(last))
bundle=project/(RUN+"_export.zip")
with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as z:
    for folder in (run,aux):
        for p in sorted(folder.rglob("*")):
            if p.is_file() and (p.suffix!=".pt" or p.name in ("best.pt","last.pt")):
                z.write(p,p.relative_to(project))
print("Archive",bundle,sha(bundle))
if not USE_DRIVE:
    files.download(str(bundle))""")])

if __name__=="__main__":
    generate()
