"""Integration tests for the local, pinned V2 build."""
from build_v2 import *
from split_v2 import distance
from colab_import_v2 import unpack
import pytest

rows=[json.loads(l) for l in (V2/"manifest.jsonl").read_text().splitlines()]

def test_v1_unchanged():
    assert digest((ART/"SmartSafety416.zip").read_bytes())=="a87a2c0091e89409a30dd6db77a4228d1a3f2d40c9cd05e7afca4c7fb8650eb1"
    assert len((OUT/"manifest.jsonl").read_text().splitlines())==130

def test_v2_coverage():
    excluded=[json.loads(l) for l in Path("reports/exclusions_v2.jsonl").read_text().splitlines()]
    assert len(set(r["id"] for r in rows+excluded))==len(rows)+len(excluded)==5015
    assert all("reason" in r for r in excluded)
    assert len(Path("reports/mosaics_v2.jsonl").read_text().splitlines())==2605
    assert {r["source"] for r in rows}=={"PPE","SH17"}
    for s in SPLITS:
        a=[r for r in rows if r["split"]==s]
        assert {b[0] for r in a for b in r["boxes"]}=={0,1,2}
        assert any(all(not b[0] for b in r["boxes"]) for r in a)

def test_v2_independence():
    assert len({r["sha"] for r in rows})==len(rows)==len({r["images_sha"] for r in rows})
    for key in ("family","group"):
        seen={}
        for r in rows:
            assert seen.setdefault(r[key],r["split"])==r["split"]
    for i,r in enumerate(rows):
        for j in range(i):
            s=rows[j]
            assert distance(r,s)>(8 if r["split"]==s["split"] else 12)

def test_v2_mapping_and_letterbox():
    with zipfile.ZipFile(ZIP) as ppe,index() as sh:
        for r in rows:
            if r["source"]=="SH17":
                raw=sh.read("labels/"+r["stem"]+".txt")
                mapping={0:0,10:1,16:2}
                assert r["author"] and r["url"]
            else:
                raw=ppe.read(r["file"].replace("/images/","/labels/")[:-4]+".txt")
                mapping={3:0,0:1,4:2}
            assert digest(raw)==r["label_sha"]
            counts=Counter(mapping[int(l.split()[0])] for l in raw.splitlines() if int(l.split()[0]) in mapping)
            assert counts==Counter(b[0] for b in r["boxes"])
            h,w=r["size"]
            a,b=round(w*416/max(w,h)),round(h*416/max(w,h))
            for orig,box in zip(r["original_boxes"],r["boxes"],strict=True):
                k,x,y,u,v=orig
                assert np.allclose(box,[k,((416-a)//2+a*x)/416,((416-b)//2+b*y)/416,a*u/416,b*v/416])
                assert valid(box)

def test_v2_files():
    for k in ("images","labels"):
        assert {p.relative_to(V2).as_posix() for p in (V2/k).glob("*/*")}=={r[k] for r in rows}
    for r in rows:
        for k in ("images","labels"):
            assert digest((V2/r[k]).read_bytes())==r[k+"_sha"]
        assert cv2.imread(str(V2/r["images"])).shape==(416,416,3)
        assert np.allclose(np.loadtxt(V2/r["labels"],ndmin=2),r["boxes"])

def test_v2_zip(tmp_path):
    with zipfile.ZipFile(PACK) as z:
        assert z.testzip() is None and len(z.namelist())==2*len(rows)+3
        assert z.read("manifest.jsonl")== (V2/"manifest.jsonl").read_bytes()
    p=unpack(PACK,PACK.with_suffix(".sha256"),tmp_path/"v2")
    assert yaml.safe_load(p.read_text())["path"]==p.parent.resolve().as_posix()

@pytest.mark.parametrize("split",SPLITS)
def test_v2_loader(split):
    import ultralytics.data.dataset as mod
    mod.NUM_THREADS=2
    cfg=yaml.safe_load((V2/"data.yaml").read_text())
    assert cfg["names"]==NAMES
    ds=mod.YOLODataset(img_path=str((V2/cfg[split]).resolve()),data=cfg,imgsz=416,augment=False,cache=False)
    assert len(ds)==sum(r["split"]==split for r in rows)
    assert sum(len(l["cls"]) for l in ds.labels)==sum(len(r["boxes"]) for r in rows if r["split"]==split)
    assert tuple(ds[0]["img"].shape)==(3,416,416)
