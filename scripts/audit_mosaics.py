"""Heuristic screening only. A low score does not certify an original."""
from ppe import *

def seam(a):
    jumps=np.abs(np.diff(a.astype(np.int16),axis=0))
    frac=(jumps>18).mean(axis=1)
    return round(float(frac[120:520].max()),4)

if __name__=="__main__":
    rows=json.loads(Path("artifacts/audit.json").read_text())
    groups=Counter(r["stem"] for r in rows if r["original"]=="train")
    print(len(groups),Counter(groups.values()))
    dest=Path("reports/figures/v2")
    dest.mkdir(parents=True,exist_ok=True)
    audit=[]
    with zipfile.ZipFile(RAW) as z:
        for r in rows:
            if r["original"]!="train":
                continue
            b=z.read(r["source"])
            assert digest(b)==r["sha"]
            im=cv2.imdecode(np.frombuffer(b,np.uint8),0)
            h,v=seam(im),seam(im.T)
            audit.append(dict(source=r["source"],sha=r["sha"],stem=r["stem"],h=h,v=v,
                              score=min(h,v),reason="no_component_lineage"))
        audit.sort(key=lambda r:r["score"])
        for name,sample in [("low",audit[:24]),("high",audit[-24:])]:
            tiles=[cv2.resize(read(z,r["source"]),(164,164)) for r in sample]
            cv2.imwrite(str(dest/f"seams_{name}.jpg"),np.vstack([np.hstack(tiles[i:i+6]) for i in range(0,24,6)]))
    print(len(audit),sum(r["score"]>=.50 for r in audit),len(set(r["sha"] for r in audit)))
    Path("reports/mosaics_v2.jsonl").write_text("".join(json.dumps(r)+"\n" for r in audit))

