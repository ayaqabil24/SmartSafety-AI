from build_v2 import *
from split_v2 import distance

def stats(rows):
    box=[b for r in rows for b in r["boxes"]]
    return dict(images=len(rows),boxes=len(box),classes=[sum(b[0]==k for b in box) for k in range(3)],
                absent=[sum(not any(b[0]==k for b in r["boxes"]) for r in rows) for k in range(3)],
                negatives=sum(all(b[0]==0 for b in r["boxes"]) for r in rows),
                groups=len({r["group"] for r in rows}))

def chart(name,title,keys,values):
    im=Image.new("RGB",(850,100+len(keys)*62),"#101C2A")
    d=ImageDraw.Draw(im)
    d.text((24,20),title,font=ImageFont.truetype("arialbd.ttf",25),fill="white")
    for i,(key,v) in enumerate(zip(keys,values)):
        y=84+i*62
        d.text((24,y),key,font=ImageFont.truetype("arial.ttf",20),fill="white")
        x=215+int(490*v/max(values))
        d.rectangle((215,y,x,y+24),fill=("#38BDF8","#FFCA39","#52DE9C")[i%3])
        d.text((x+12,y),str(v),font=ImageFont.truetype("arialbd.ttf",20),fill="white")
    im.save(DEST/(name+".png"))

def report():
    rows=[json.loads(l) for l in (V2/"manifest.jsonl").read_text().splitlines()]
    result={}
    for src in ("all","PPE","SH17"):
        for split in ["all"]+SPLITS:
            pool=[r for r in rows if src in ("all",r["source"]) and split in ("all",r["split"])]
            result[src+"_"+split]=stats(pool)
            if src!="all" and split!="all" and pool:
                tiles=[]
                for r in random.Random(42).choices(pool,k=12) if len(pool)<12 else random.Random(42).sample(pool,12):
                    im=draw(cv2.imread(str(V2/r["images"])),r["boxes"],248)
                    cv2.rectangle(im,(0,0),(92,18),(12,22,32),-1)
                    cv2.putText(im,r["id"],(3,14),0,.46,(255,255,255),1)
                    tiles.append(im)
                cv2.imwrite(str(DEST/f"{src}_{split}.jpg"),np.vstack([np.hstack(tiles[j:j+4]) for j in (0,4,8)]))
    print(result)
    chart("classes","V2 / Annotations après sélection",NAMES,result["all_all"]["classes"])
    chart("splits","V2 / Images par partition",SPLITS,[result["all_"+s]["images"] for s in SPLITS])
    for k,label in enumerate(NAMES):
        a=[w*h*100 for r in rows for c,x,y,w,h in r["boxes"] if c==k]
        counts=np.histogram(a,[0,.1,1,5,20,101])[0]
        result[label+"_area_pct"]=dict(p10_p50_p90=np.percentile(a,[10,50,90]).tolist(),histogram=counts.tolist())
        chart("size_"+label,f"V2 / {label} · Aire relative sur 416 × 416 (%)",["< 0,1","0,1 à < 1","1 à < 5","5 à < 20","20 et plus"],counts)
    allrows=json.loads((ART/"selection_v2.json").read_text())
    for src in ("PPE","SH17"):
        a=[r for r in allrows if r["source"]==src]
        result[src+"_excluded"]=Counter(r["reason"] for r in a if "reason" in r)
        result[src+"_raw"]=dict(images=len(a),classes=sum((Counter(r["counts"]) for r in a),Counter()),
                                 duplicates=len(a)-len(set(r["sha"] for r in a)),rounded=sum(r["rounded"] for r in a),
                                 bad=sum(r["bad"] for r in a),duplicate_boxes=sum(r["duplicate_boxes"] for r in a))
    result["sha_repeated"]=len(rows)-len(set(r["sha"] for r in rows))
    result["group_overlaps"]=sum(len(set(r["split"] for r in rows if r["group"]==g))>1 for g in {r["group"] for r in rows})
    result["min_inter_split"]=min(distance(r,s) for i,r in enumerate(rows) for s in rows[:i] if r["split"]!=s["split"])
    print(result["min_inter_split"])
    Path("reports/stats_v2.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    report()
