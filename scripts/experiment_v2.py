"""Shared Colab and local evaluation functions. No training on import."""
import os
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",YOLO_AUTOINSTALL="false")
import random, hashlib, json, zipfile, urllib.request
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import cv2, numpy as np, torch, yaml
from ultralytics import YOLO
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, box_iou
from ultralytics.utils.ops import xywh2xyxy

NAMES=["person","helmet","vest"]
ZIP_SHA="e4addd816c219540b6d9017b03f67773c5e23aca6b0e37b28c3094c5e21689b0"
MODEL_SHA="f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
WEIGHT_URL="https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
cv2.setNumThreads(1)
torch.set_num_threads(2)
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def weights(p):
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        urllib.request.urlretrieve(WEIGHT_URL,p)
    if sha(p)!=MODEL_SHA:
        raise ValueError("Poids inattendus")
    return p

def audit(root):
    rows=list(map(json.loads,(root/"manifest.jsonl").read_text().splitlines()))
    assert yaml.safe_load((root/"data.yaml").read_text())["names"]==NAMES
    assert Counter(r["split"] for r in rows)==dict(train=2129,val=526,test=449)
    assert Counter(b[0] for r in rows for b in r["boxes"])=={0:7707,1:3631,2:2138}
    assert len({(r["group"],r["split"]) for r in rows})==len({r["group"] for r in rows})==275
    for key in ("images","labels"):
        assert {p.relative_to(root).as_posix() for p in (root/key).glob("*/*")}=={r[key] for r in rows}
        for r in rows:
            assert Path(r[key]).parent.name==r["split"] and sha(root/r[key])==r[key+"_sha"]
    print("Validation",Counter(r["family"] for r in rows if r["split"]=="val").most_common(3))
    return rows

def prepare(archive,root):
    if sha(archive)!=ZIP_SHA:
        raise ValueError("SHA-256 V2 incorrect")
    with zipfile.ZipFile(archive) as z:
        z.extractall(root)
    rows=audit(root)
    # Independent YAML, inaccessible test split for training and model selection.
    (root/"development.yaml").write_text(yaml.safe_dump(dict(path=str(root.resolve()),names=NAMES,train="images/train",val="images/val")))
    return rows

def evaluate(model,root,rows,device,output,baseline):
    if baseline:
        assert len(model.names)==80 and model.names[0]=="person"
    else:
        assert model.names==dict(enumerate(NAMES))
    val=[r for r in rows if r["split"]=="val"]
    stats=[]
    matcher=SimpleNamespace(iouv=torch.linspace(.5,.95,10))
    for i in range(0,len(val),8):
        batch=val[i:i+8]
        imgs=[cv2.imread(str(root/r["images"])) for r in batch]
        assert all(im.shape==(416,416,3) for im in imgs)
        predictions=model.predict(imgs,imgsz=416,device=device,conf=.001,iou=.7,max_det=300,
                                  classes=[0] if baseline else None,verbose=False,save=False)
        for r,p in zip(batch,predictions,strict=True):
            gt=torch.tensor(r["boxes"],dtype=torch.float32)
            if baseline:
                gt=gt[gt[:,0]==0]
            det=p.boxes.cpu()
            iou=box_iou(xywh2xyxy(gt[:,1:]*416),det.xyxy)
            hit=BaseValidator.match_predictions(matcher,det.cls,gt[:,0],iou)
            stats.append((r["source"],hit.numpy(),det.conf.numpy(),det.cls.numpy(),gt[:,0].numpy()))
    report={}
    for source in ["all","PPE","SH17"]:
        subset=[s[1:] for s in stats if source in ("all",s[0])]
        args=[np.concatenate(v) for v in zip(*subset)]
        _,_,prec,rec,_,ap,ids,*_=ap_per_class(*args)
        report[source]=dict(images=len(subset),mean_AP50=float(ap[:,0].mean()),mean_AP50_95=float(ap.mean()))
        for j,c in enumerate(ids):
            report[source][NAMES[c]]=dict(n=int((args[-1]==c).sum()),precision=float(prec[j]),
                recall=float(rec[j]),AP50=float(ap[j,0]),AP50_95=float(ap[j].mean()))
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)
    return report

if __name__=="__main__":
    root=Path("data/processed_v2")
    assert sha(Path("artifacts/SmartSafety416_V2.zip"))==ZIP_SHA
    rows=audit(root)
    evaluate(YOLO(weights(Path("models/yolov8n.pt"))),root,rows,"cpu",Path("reports/baseline_coco.json"),True)
