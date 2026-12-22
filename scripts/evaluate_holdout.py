"""Évaluation figée après sélection sur validation. Aucune optimisation sur test."""
from time import perf_counter
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment_v2 import (NAMES, YOLO, Path, np, torch, cv2, audit, weights, sha, json,
                           ap_per_class, box_iou, xywh2xyxy, SimpleNamespace, BaseValidator)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data/processed_v2"
OUT = ROOT/"reports/figures/test"
RUN = ROOT/"artifacts/v2_seed42_100"
THRESHOLD = .25


def fixed(gt, pred, iou, size):
    """Matching géométrique 1:1, lignes vérité, colonnes prédiction."""
    cm = np.zeros((size+1,size+1),dtype=int)
    truth, found = set(),set()
    pairs = np.argwhere(iou >= .5)
    for a,b in sorted(pairs,key=lambda ab:-iou[tuple(ab)]):
        if a not in truth and b not in found:
            cm[int(gt[a]),int(pred[b])] += 1
            truth.add(a)
            found.add(b)
    missed = set(range(len(gt)))-truth
    extra = set(range(len(pred)))-found
    for a in missed:
        cm[int(gt[a]),size]+=1
    for b in extra:
        cm[size,int(pred[b])]+=1
    return cm,missed,extra


def scores(cm):
    tp = cm.diagonal()[:-1]
    fp = cm.sum(axis=0)[:-1]-tp
    fn = cm.sum(axis=1)[:-1]-tp
    p = tp/np.maximum(1,tp+fp)
    r = tp/np.maximum(1,tp+fn)
    f = 2*tp/np.maximum(1,2*tp+fp+fn)
    return tp,fp,fn,p,r,f


def plot_curves(x,pr,f1,cm):
    for y,title,xlabel,ylabel in [(pr,"PR","Rappel","Précision"),(f1,"F1","Confiance","F1")]:
        fig,ax = plt.subplots(figsize=(7,5))
        for name,values in zip(NAMES,y,strict=True):
            ax.plot(x,values,label=name)
        ax.set(xlabel=xlabel,ylabel=ylabel,xlim=(0,1),ylim=(0,1.01),title=title+" · test indépendant · IoU 0,50")
        ax.legend()
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(OUT/(title+".png"),dpi=160)
        plt.close(fig)
    fig,ax=plt.subplots()
    names=NAMES+["fond"]
    ax.imshow(np.log1p(cm),cmap="Blues")
    ax.set(xticks=range(4),xticklabels=names,yticks=range(4),yticklabels=names,
           xlabel="Prédiction",ylabel="Annotation",title="Test · confiance ≥ 0,25 · IoU ≥ 0,50")
    for (a,b),n in np.ndenumerate(cm):
        ax.text(b,a,str(n),ha="center",va="center",color="white" if n>np.sqrt(cm.max()) else "black")
    fig.tight_layout()
    fig.savefig(OUT/"confusion.png",dpi=160)
    plt.close(fig)


def summarize(records,baseline):
    args=[np.concatenate(k) for k in zip(*(s[1:5] for s in records))]
    _,_,_,_,_,ap,ids,_,_,f1,x,pr=ap_per_class(*args)
    cm = sum(s[5] for s in records)
    tp,fp,fn,p,r,f=scores(cm)
    result = dict(images=len(records),confusion=cm.tolist(),AP50=float(ap[:,0].mean()),
                  AP50_95=float(ap.mean()),precision=float(p.mean()),recall=float(r.mean()),F1=float(f.mean()))
    for j,i in enumerate(ids):
        result[NAMES[i]]=dict(TP=int(tp[i]),FP=int(fp[i]),FN=int(fn[i]),precision=float(p[i]),
              recall=float(r[i]),F1=float(f[i]),AP50=float(ap[j,0]),AP50_95=float(ap[j].mean()))
    if not baseline and len(records)==449:
        plot_curves(x,pr,f1,cm)
    return result


def measure(path,rows,baseline):
    model=YOLO(str(path))
    if baseline:
        assert len(model.names)==80 and model.names[0]=="person"
    else:
        assert model.names==dict(enumerate(NAMES))
    def predict(image):
        return model.predict(image,imgsz=416,device="cpu",classes=[0] if baseline else None,
                             conf=.001,iou=.7,max_det=300,verbose=False,save=False)[0]
    for row in [s for s in rows if s["split"]=="train"][:4]:
        predict(cv2.imread(str(DATA/row["images"])))
    records,times,forward,errors=[],[],[],[]
    matcher=SimpleNamespace(iouv=torch.linspace(.5,.95,10))
    for row in rows:
        if row["split"]!="test":
            continue
        image=cv2.imread(str(DATA/row["images"]))
        assert image.shape==(416,416,3)
        start=perf_counter()
        res=predict(image)
        times.append((perf_counter()-start)*1000)
        forward.append(res.speed["inference"])
        gt=torch.tensor(row["boxes"],dtype=torch.float32).reshape(-1,5)
        if baseline:
            gt=gt[gt[:,0]==0]
        boxes=xywh2xyxy(gt[:,1:]*416)
        det=res.boxes.cpu()
        iou=box_iou(boxes,det.xyxy)
        hit=BaseValidator.match_predictions(matcher,det.cls,gt[:,0],iou)
        keep=det.conf>=THRESHOLD
        chosen=det[keep]
        cm,missed,extra=fixed(gt[:,0].numpy(),chosen.cls.numpy(),iou[:,keep].numpy(),1 if baseline else 3)
        records.append((row["source"],hit.numpy(),det.conf.numpy(),det.cls.numpy(),gt[:,0].numpy(),cm))
        if not baseline and (missed or extra):
            errors.append([row["id"],row["source"],len(extra),len(missed)])
            for idxs,coords,color,text in [(missed,boxes,(0,190,255),"FN"),(extra,chosen.xyxy,(60,60,255),"FP")]:
                for i in idxs:
                    a,b,c,d=map(int,coords[i])
                    cv2.rectangle(image,(a,b),(c,d),color,2)
                    cls=int(gt[i,0] if text=="FN" else chosen.cls[i])
                    cv2.putText(image,text+" "+NAMES[cls],(a,max(14,b-3)),0,.45,color,1,cv2.LINE_AA)
            if len(errors)<=6:
                cv2.imwrite(str(OUT/(row["id"]+".jpg")),image)
    result = {s:summarize([r for r in records if s in ("all",r[0])],baseline) for s in ("all","PPE","SH17")}
    result.update(sha256=sha(path),mean_ms=float(np.mean(times)),median_ms=float(np.median(times)),
                  p95_ms=float(np.percentile(times,95)),fps=float(1000/np.mean(times)),network_ms=float(np.mean(forward)))
    if not baseline:
        with (OUT/"unmatched.csv").open("w",newline="") as stream:
            csv.writer(stream).writerows([["id","source","extra","missed"],*errors])
    return result


def losses():
    with (RUN/"results.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,kind in zip(axes,["box","cls","dfl"]):
        for split in ("train","val"):
            ax.plot([int(r["epoch"]) for r in rows],[float(r[split+"/"+kind+"_loss"]) for r in rows],label=split)
        ax.set(title=kind.upper(),xlabel="Époque")
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/"loss.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    rows=audit(DATA)
    losses()
    assert sha(ROOT/"models/best.pt")==sha(RUN/"weights/best.pt")
    for name,path in [("coco",weights(ROOT/"models/yolov8n.pt")),("best",ROOT/"models/best.pt")]:
        report=measure(path,rows,name=="coco")
        (OUT/(name+".json")).write_text(json.dumps(report,indent=2,allow_nan=False))
        print(name,report["all"],flush=True)
