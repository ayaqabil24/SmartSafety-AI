"""Fixed scientific screening rules. No model or metric from training used."""
from v2_index import *

KEEP={"IMG_","numeric","pos_","image_from_china-","Screenshot-","youtube-","z","image_","Image_","ppe_","construction-"}
ART=Path("artifacts")
SEED=42

def distance(r,s):
    return min((r["ph"]^s["ph"]).bit_count(),(r["mirror"]^s["ph"]).bit_count(),
               (r["ph"]^s["mirror"]).bit_count(),(r["mirror"]^s["mirror"]).bit_count())

def risk(boxes):
    return any(k and not any(l==0 and abs(x-u)<=w*.55 and abs(y-v)<=h*.60
                             for l,u,v,w,h in boxes) for k,x,y,_,_ in boxes)

def eligible(r):
    if "reason" in r:
        return r["reason"]
    if r["source"]=="PPE" and r["family"] not in KEEP:
        return "family_excluded"
    if risk(r["boxes"]):
        return "isolated_ppe"
    if min(min(w*min(1,r["size"][1]/r["size"][0]),h*min(1,r["size"][0]/r["size"][1])) for k,x,y,w,h in r["boxes"])*416 < 1:
        return "subpixel"
    return None

def screen(rows):
    # Preserve independence from recognisable V1 scenes across all V2 splits.
    v1=[json.loads(l) for l in (OUT/"manifest.jsonl").read_text().splitlines()]
    taken={}
    retained=[]
    seen={}
    rng=random.Random(SEED)
    order=sorted(rows,key=lambda r:(r["source"]!="SH17",rng.random()))
    for r in order:
        reason=eligible(r)
        ident=(r["source"],r.get("pexels",r["stem"]))
        if not reason and any(r["stem"]==v["stem"] or distance(r,v)<=10 for v in v1):
            reason="V1_match"
        if not reason and r["sha"] in seen:
            reason="exact"
        if not reason and ident in taken:
            reason="same_name"
        if not reason:
            for s in retained:
                if distance(r,s)<=8:
                    reason="near"
                    r["near_id"]=s["id"]
                    break
        if reason:
            r["reason"]=reason
        else:
            taken[ident]=r["id"]
            seen[r["sha"]]=r["id"]
            retained.append(r)
    return sorted(retained,key=lambda r:r["id"])

def groups(selected_rows):
    parents={}
    def root_group(a):
        parents.setdefault(a,a)
        if parents[a]!=a:
            parents[a]=root_group(parents[a])
        return parents[a]
    for f in ("numeric","IMG_","youtube-","Image_","image_from_china-","ppe_","construction-"):
        parents[f]="core"
    edges=[]
    quarantine=set()
    for i,r in enumerate(selected_rows):
        a=root_group(r["family"])
        for j in range(i):
            s=selected_rows[j]
            d=distance(r,s)
            if d<=12:
                b=root_group(s["family"])
                if a!=b:
                    if r["source"]==s["source"]=="SH17":
                        parents[b]=a
                    else:
                        quarantine.update([r["id"],s["id"]])
                edges.append((r["id"],s["id"],d))
    result=defaultdict(list)
    for r in selected_rows:
        if r["id"] in quarantine:
            r["reason"]="cross_family"
            continue
        r["group"]=root_group(r["family"])
        result[r["group"]].append(r)
    (ART/"edges_v2.json").write_text(json.dumps(edges))
    return list(result.values())

def assign(pools):
    # Minimise relative differences over images, annotations, negatives and SH17 share.
    def features(pool):
        return [len(pool)]+[sum(b[0]==k for r in pool for b in r["boxes"]) for k in range(3)]+[
            sum(all(b[0]==0 for b in r["boxes"]) for r in pool),
            sum(r["source"]=="SH17" for r in pool)]+[sum(b[0]==k for r in pool if r["source"]=="SH17" for b in r["boxes"]) for k in range(3)]
    X=np.array([features(pool) for pool in pools])
    target=np.outer([.7,.15,.15],X.sum(0))
    def loss(a):
        return np.sum(((a/target-1)**2)*[24,1,1,1,1,2,1,2,3],axis=(-1,-2))
    rng=np.random.default_rng(SEED)
    choices=rng.choice(3,size=(6000,len(X)),p=[.7,.15,.15])
    sums=np.stack([(choices==k)@X for k in range(3)],axis=1)
    best=choices[loss(sums).argmin()].copy()
    counts=np.stack([X[best==k].sum(0) for k in range(3)])
    for _ in range(6):
        for i in rng.permutation(len(X)):
            counts[best[i]]-=X[i]
            best[i]=loss(counts+np.eye(3)[:,:,None]*X[i]).argmin()
            counts[best[i]]+=X[i]
    # Keep the most heterogeneous evaluation pool as the final test.
    if sum(best==1)>sum(best==2):
        best=np.choose(best,[0,2,1])
        counts=counts[[0,2,1]]
    print("images, person, helmet, vest, negatives, SH17 images and classes",counts)
    for pool,k in zip(pools,best):
        for r in pool:
            r["split"]=SPLITS[k]

if __name__=="__main__":
    rows=[]
    for name in ("ppe","sh17"):
        part=json.loads((ART/f"{name}_index.json").read_text())
        if name=="sh17":
            assert len(part)==955
        rows.extend(part)
    for i,r in enumerate(rows):
        r["id"]=f"v2_{i:05}"
    chosen=screen(rows)
    print(Counter(r.get("reason") for r in rows))
    pools=groups(chosen)
    print(len(pools),sorted(map(len,pools),reverse=True)[:12])
    assign(pools)
    chosen=[r for pool in pools for r in pool]
    (ART/"selection_v2.json").write_text(json.dumps(rows))
    Path("reports/exclusions_v2.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows if "reason" in r))
    print(Counter((r["source"],r["split"]) for r in chosen))



