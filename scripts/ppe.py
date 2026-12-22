"""Run from project root. Only read image/label members of the pinned export."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import json, hashlib, random, re, zipfile, math
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np
import requests
import yaml

cv2.setNumThreads(1)
RAW = Path("data/raw/css.zip")
OUT = Path("data/processed")
FIG = Path("reports/figures")
URL = "https://www.kaggle.com/api/v1/datasets/download/snehilsanyal/construction-site-safety-image-dataset-roboflow"
SHA = "f1acf02c7116a09cdbb2b3ace1ee9b597977c0eb0bd0025e8949f81091fb2a3d"
MAP = {5:0, 0:1, 7:2}
NAMES = ["person","helmet","vest"]
SPLITS = ["train","val","test"]

def digest(b):
    return hashlib.sha256(b).hexdigest()

def download():
    path = RAW if RAW.exists() else RAW.with_suffix(".part")
    if path != RAW:
        with requests.get(URL, stream=True, timeout=120) as r, path.open("wb") as f:
            r.raise_for_status()
            for block in r.iter_content(1048576):
                f.write(block)
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA:
            raise ValueError("Export différent de la version auditée")
    if path != RAW:
        path.rename(RAW)

def valid(box, n=3):
    k,x,y,w,h=box
    return k in range(n) and w>0 and h>0 and min(x-w/2,y-h/2)>=-1e-7 and max(x+w/2,y+h/2)<=1.0000001 and all(map(math.isfinite,box))

def letterbox(im, boxes):
    H,W=im.shape[:2]
    scale=416/max(H,W)
    a,b=round(W*scale),round(H*scale)
    l,t=(416-a)//2,(416-b)//2
    out=np.full((416,416,3),114,np.uint8)
    out[t:t+b,l:l+a]=cv2.resize(im,(a,b))
    return out, [[k,(x*a+l)/416,(y*b+t)/416,w*a/416,h*b/416] for k,x,y,w,h in boxes]

def phash(im):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    d=cv2.dct(cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype("float32"))[:8,:8]
    return int.from_bytes(np.packbits(d>np.median(d)),"big")

def read(z,n):
    return cv2.imdecode(np.frombuffer(z.read(n),np.uint8),1)

def family(s):
    s=s.lower()
    for p in ("youtube-", "img_","movie-on","rpreplay","autox","mask2","class1_","class2_","class5_","maksssksksss"):
        if s.startswith(p):
            return p
    return re.split("_(mp4|mov)",s)[0]

def audit(z):
    rows=[]
    for n in sorted(z.namelist()):
        if not n.startswith("css-data/") or not n.endswith(".jpg"):
            continue
        lab=n.replace("/images/","/labels/")[:-4]+".txt"
        im=read(z,n)
        raw=z.read(lab)
        s=Path(n).name.split(".rf.")[0]
        r=dict(source=n,original=n.split("/")[1],stem=s,family=family(s),sha=digest(z.read(n)),
               label_sha=digest(raw),boxes=[],invalid=[],counts=Counter(),duplicates=0)
        rows.append(r)
        if im is None:
            r["reason"]="corrupt"
            continue
        r.update(size=list(im.shape[:2]),ph=phash(im),mirror=phash(im[:,::-1]))
        for line in raw.decode().splitlines():
            k,*v=line.split()
            box=[int(k),*map(float,v)]
            r["counts"][k]+=1
            if not valid(box,10):
                r["invalid"].append(line)
            elif int(k) in MAP:
                box[0]=MAP[int(k)]
                if box in r["boxes"]:
                    r["duplicates"]+=1
                else:
                    r["boxes"].append(box)
    Path("artifacts/audit.json").write_text(json.dumps(rows))
    print(len(rows),sum(len(r["invalid"]) for r in rows),Counter(tuple(r["size"]) for r in rows))
    print([r["invalid"][:1] for r in rows if r["invalid"]][:4])

if __name__=="__main__":
    download()
    with zipfile.ZipFile(RAW) as z:
        audit(z)
