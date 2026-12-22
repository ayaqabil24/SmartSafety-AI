"""Audit the pinned public 4060-image corpus without extracting its contents."""
from ppe import *
from fetch_sh17 import index,root,selected
import xml.etree.ElementTree as ET

ZIP=Path("data/raw/ppe4060.zip")
PIN="1c940e8d64316e6620db21e7bef79e06540513ee2acdd863559f31c4b5500c01"
URL2="https://www.kaggle.com/api/v1/datasets/download/ndomalau/personal-protective-equipment-ppe-dataset"
DEST=Path("reports/figures/v2")
DEST.mkdir(parents=True,exist_ok=True)
COLORS=[(255,190,40),(0,195,255),(90,255,30)]

def draw(im,boxes,size):
    a=cv2.resize(im,(size,size))
    for k,x,y,w,h in boxes:
        cv2.rectangle(a,(int((x-w/2)*size),int((y-h/2)*size)),(int((x+w/2)*size),int((y+h/2)*size)),COLORS[k],1)
    return a

def analyze(im,b,n,lab,mapping,group,source,split):
    r=dict(source=source,file=n,sha=digest(b),label_sha=digest(lab),family=group,official=split,boxes=[],counts=Counter(),bad=0,duplicate_boxes=0,rounded=0)
    if im is None:
        r["reason"]="corrupt"
        return r
    r["size"]=list(im.shape[:2])
    r["ph"]=phash(im)
    r["mirror"]=phash(im[:,::-1])
    for line in lab.splitlines():
        k,*v=line.split()
        k=int(k)
        r["counts"][k]+=1
        box=[k,*map(float,v)]
        if not valid(box,5 if source=="PPE" else 17):
            _,x,y,w,h=box
            if min(x-w/2,y-h/2,1-x-w/2,1-y-h/2)>=-2e-6 and w>0 and h>0:
                box=[k,max(w/2,min(x,1-w/2)),max(h/2,min(y,1-h/2)),w,h]
                r["rounded"]+=1
            if not valid(box,5 if source=="PPE" else 17):
                r["bad"]+=1
                continue
        if k in mapping:
            box[0]=mapping[k]
            if box in r["boxes"]:
                r["duplicate_boxes"]+=1
            else:
                r["boxes"].append(box)
    if r["bad"]:
        r["reason"]="invalid"
    elif not any(b[0]==0 for b in r["boxes"]):
        r["reason"]="no_person"
    return r

def ppe():
    if not ZIP.exists():
        import subprocess
        subprocess.run(["curl.exe","-fsSL",URL2,"-o",str(ZIP)],check=True)
    with ZIP.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==PIN
    rows=[]
    with zipfile.ZipFile(ZIP) as z:
        assert yaml.safe_load(z.read(z.namelist()[0]))["names"]==["helmet","no_helmet","no_vest","person","vest"]
        for n in sorted(z.namelist()):
            if not n.endswith(".jpg"):
                continue
            stem=Path(n).name.split(".rf.")[0]
            family=re.split("[0-9]",stem)[0] or "numeric"
            b=z.read(n)
            lab=z.read(n.replace("/images/","/labels/")[:-4]+".txt")
            r=analyze(cv2.imdecode(np.frombuffer(b,np.uint8),1),b,n,lab,{3:0,0:1,4:2},family,"PPE",n.split("/")[-3])
            r["stem"]=stem
            rows.append(r)
        print(len(rows),Counter(r.get("reason") for r in rows),Counter(tuple(r["size"]) for r in rows).most_common(5))
        Path("artifacts/ppe_index.json").write_text(json.dumps(rows))
        tiles=[]
        for f,count in Counter(r["family"] for r in rows).most_common(16):
            pool=[r for r in rows if r["family"]==f]
            print(f,count,Counter(b[0] for r in pool for b in r["boxes"]),sum("reason" in r for r in pool))
            for r in random.Random(42).sample(pool,6):
                im=draw(read(z,r["file"]),r["boxes"],128)
                cv2.putText(im,f[:12],(1,14),0,.37,(255,255,255))
                tiles.append(im)
        for i in [0,48]:
            cv2.imwrite(str(DEST/f"families{i}.jpg"),np.vstack([np.hstack(tiles[j:j+6]) for j in range(i,i+48,6)]))

if __name__=="__main__":
    ppe()
