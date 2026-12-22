from ppe import *

def group(rows):
    parent=list(range(len(rows)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def link(i,j):
        parent[root(i)]=root(j)
    # Visually matched scenes (indices refer to sorted pinned ZIP).
    for ids in ([49,50],[34,35,36,2735,2736,2737],[2696,2697,2706,2707,2708,2709],
                [38,2739,2744,2745,2748,2749,2752],[54,55]):
        for i in ids:
            link(ids[0],i)
    seen={}
    pairs=[]
    for i,r in enumerate(rows):
        if i not in (22,2755): link(i,seen.setdefault(r["family"],i))
        p,m=r["ph"],r["mirror"]
        for j in range(i):
            q=rows[j]["ph"]
            d=min((q^p).bit_count(),(q^m).bit_count())
            if d<=10:
                link(i,j)
                pairs.append((i,j,d))
    for i,r in enumerate(rows):
        r["group"]=root(i)
    return pairs

def partition(rows):
    rng=random.Random(42)
    pairs=group(rows)
    close=defaultdict(set)
    for i,j,d in pairs:
        if d<=8:
            close[i].add(j)
            close[j].add(i)
    chosen=set()
    stems=set()
    pool=defaultdict(list)
    for i in sorted(range(len(rows)), key=lambda i:(rows[i]["original"]=="train",rng.random())):
        r=rows[i]
        if r["original"]=="train":
            r["reason"]="mosaic_batch"
        elif "5" not in r["counts"]:
            r["reason"]="no_person"
        elif r["stem"] in stems:
            r["reason"]="variant"
        elif chosen & close[i]:
            r["reason"]="near"
        else:
            chosen.add(i)
            stems.add(r["stem"])
            pool[r["group"]].append(i)
    groups=list(pool.values())
    def stats(ids):
        return np.array([len(ids)]+[sum(rows[i]["counts"].get(str(k),0) for i in ids) for k in (5,0,7)]+[sum(str(k) in rows[i]["counts"] for i in ids) for k in (0,7)])
    counts=np.array([stats(g) for g in groups])
    target=np.outer([.70,.15,.15],counts.sum(0))
    def score(mask):
        actual=np.array([counts[mask==k].sum(0) for k in range(3)])
        return (((actual/target-1)**2)*[5,1,1,1,1,1]).sum()
    masks=np.random.default_rng(42).choice(3,(40000,len(groups)),p=[.70,.15,.15])
    best=min(masks,key=score)
    for _ in range(5):
        for j in range(len(groups)):
            best=min((np.where(np.arange(len(groups))==j,k,best) for k in range(3)),key=score)
    train,val,test=([i for b,g in zip(best,groups) if b==k for i in g] for k in range(3))
    for split,ids in zip(SPLITS,[train,val,test]):
        print("Before visual review",split,stats(ids))
        for i in ids:
            rows[i]["split"]=split
    for i in (9,73,2787,2800):
        del rows[i]["split"]
        rows[i]["reason"]="ambiguous_vest" if i==9 else "visual_near"
    print(Counter(r.get("reason") for r in rows),len(pairs),sum(d<=8 for i,j,d in pairs),
          sum(rows[i]["original"]!=rows[j]["original"] for i,j,d in pairs))
    Path("artifacts/pairs.json").write_text(json.dumps(pairs))

def build(rows,z):
    FIG.mkdir(parents=True,exist_ok=True)
    data=dict(path=OUT.resolve().as_posix(),names=NAMES,**{s:"images/"+s for s in SPLITS})
    (OUT/"data.yaml").write_text(yaml.safe_dump(data))
    for n in z.namelist()[:2]:
        (OUT/Path(n).name).write_bytes(z.read(n))
    (OUT/"NOTICE.txt").write_text(f"Construction Site Safety v28, Roboflow Universe Projects, via Snehil Sanyal\n{URL}\nSHA256 {SHA}\nCC BY 4.0 https://creativecommons.org/licenses/by/4.0/\nSee README.dataset.txt for upstream credits. SmartSafety-AI: selection, regrouping, letterbox 416, JPEG, classes 5/0/7 to 0/1/2.\n")
    manifest=[]
    tiles=defaultdict(list)
    for i,r in enumerate(rows):
        if "split" not in r:
            continue
        s=r["split"]
        im=read(z,r["source"])
        out,boxes=letterbox(im,r["boxes"])
        assert all(map(valid,boxes))
        r["boxes"]=boxes
        for kind,ext,blob in [("images","jpg",cv2.imencode(".jpg",out,[1,95])[1].tobytes()),
                              ("labels","txt","".join("%d %.10f %.10f %.10f %.10f\n"%tuple(b) for b in boxes).encode())]:
            path=f"{kind}/{s}/{i:04}.{ext}"
            (OUT/path).parent.mkdir(exist_ok=True,parents=True)
            (OUT/path).write_bytes(blob)
            r[kind]=path
            r[kind+"_sha"]=digest(blob)
        manifest.append(r)
        thumb=cv2.resize(out,(80,80))
        cv2.putText(thumb,str(i),(1,12),0,.38,(0,255,255),1)
        tiles[s].append(thumb)
    for s,t in tiles.items():
        w=16 if s=="train" else 8
        t.extend([np.zeros_like(t[0])]*(-len(t)%w))
        cv2.imwrite(str(FIG/(s+".jpg")),np.vstack([np.hstack(t[i:i+w]) for i in range(0,len(t),w)]))
    (OUT/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in manifest))
    Path("artifacts/selection.json").write_text(json.dumps(rows))
    with zipfile.ZipFile("artifacts/SmartSafety416.zip","w") as f:
        for p in sorted(OUT.rglob("*")):
            if p.suffix in (".jpg",".txt",".jsonl",".yaml"):
                info=zipfile.ZipInfo(p.relative_to(OUT).as_posix())
                f.writestr(info,p.read_bytes(),compress_type=0 if p.suffix==".jpg" else 8)

if __name__=="__main__":
    download()
    rows=json.loads(Path("artifacts/audit.json").read_text())
    partition(rows)
    with zipfile.ZipFile(RAW) as z:
        build(rows,z)



