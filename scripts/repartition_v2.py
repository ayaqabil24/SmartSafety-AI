"""Reassign only verified V2 outputs after changing split constraints."""
from build_v2 import *

if __name__=="__main__":
    base=V2.resolve()
    manifest=V2/"manifest.jsonl"
    old=[json.loads(l) for l in manifest.read_text().splitlines()]
    new={r["id"]:r for r in json.loads((ART/"selection_v2.json").read_text()) if "split" in r}
    assert set(new)=={r["id"] for r in old}
    changes=[]
    for r in old:
        n=new[r["id"]]
        assert r["sha"]==n["sha"] and r["original_boxes"]==n["boxes"] and r["group"]==n["group"]
        if n["split"]!=r["split"]:
            for k in ("images","labels"):
                p=V2/r[k]
                target=V2/k/n["split"]/p.name
                assert p.resolve().is_relative_to(base) and target.resolve().is_relative_to(base)
                assert digest(p.read_bytes())==r[k+"_sha"] and not target.exists()
                changes.append((p,target))
                r[k]=target.relative_to(V2).as_posix()
            r["split"]=n["split"]
    for p,t in changes:
        p.rename(t)
    manifest.write_bytes("".join(json.dumps(r)+"\n" for r in old).encode())
    package(old)
