from scripts.ppe import *
import pytest

rows=[json.loads(l) for l in (OUT/"manifest.jsonl").read_text().splitlines()]

def test_mapping():
    assert MAP=={5:0,0:1,7:2}
    assert not set(MAP)&{2,4}
    assert not valid([0,.9,.5,.4,.1])
    assert not valid([3,.5,.5,.2,.2])

def test_padding():
    im=cv2.imread(str(OUT/rows[0]["images"]))[:208]
    new,b=letterbox(im,[[1,.25,.25,.5,.5]])
    assert new.shape==(416,416,3) and np.all(new[:104]==114)
    assert b==[[1,.25,.375,.5,.25]]
    assert letterbox(im.transpose(1,0,2),[[1,.25,.25,.5,.5]])[1]==[[1,.375,.25,.25,.5]]

def test_integrity():
    with zipfile.ZipFile(RAW) as z, zipfile.ZipFile("artifacts/SmartSafety416.zip") as pack:
        assert pack.testzip() is None
        for kind in ("images","labels"):
            assert {p.relative_to(OUT).as_posix() for p in (OUT/kind).glob("*/*")}=={r[kind] for r in rows}
        for r in rows:
            for k in ("images","labels"):
                b=(OUT/r[k]).read_bytes()
                assert digest(b)==r[k+"_sha"] and pack.read(r[k])==b
            assert digest(z.read(r["source"]))==r["sha"]
            assert cv2.imread(str(OUT/r["images"])).shape==(416,416,3)
            a=np.loadtxt(OUT/r["labels"],ndmin=2)
            assert all(map(valid,a)) and np.allclose(a,r["boxes"])
            assert Path(r["images"]).stem==Path(r["labels"]).stem
            assert Path(r["images"]).parent.name==Path(r["labels"]).parent.name==r["split"]

def test_groups():
    assert len(rows)==len({r["sha"] for r in rows})==len({r["stem"] for r in rows})==130
    for i,r in enumerate(rows):
        assert r["original"]!="train"
        for q in rows[:i]:
            if r["split"]!=q["split"]:
                assert r["group"]!=q["group"]
                assert min((r[k]^q["ph"]).bit_count() for k in ("ph","mirror"))>10

@pytest.mark.parametrize("split",SPLITS)
def test_ultralytics(split):
    from ultralytics.data.dataset import YOLODataset
    import ultralytics.data.dataset as module
    module.NUM_THREADS=2
    data=yaml.safe_load((OUT/"data.yaml").read_text())
    assert data["names"]==NAMES
    ds=YOLODataset(img_path=str(Path(data["path"])/data[split]),data=data,imgsz=416,augment=False,cache=False)
    assert len(ds)==sum(r["split"]==split for r in rows)
    assert sum(len(l["cls"]) for l in ds.labels)==sum(len(r["boxes"]) for r in rows if r["split"]==split)
    for item in ds:
        pixels=item["img"].float()/255
        assert tuple(pixels.shape)==(3,416,416) and 0<=pixels.min()<=pixels.max()<=1



def test_import(tmp_path):
    from scripts.colab_import import unpack
    p=unpack(Path("artifacts/SmartSafety416.zip").read_bytes(),tmp_path)
    assert yaml.safe_load(p.read_text())["path"]==tmp_path.as_posix()

def test_augment():
    from src.preprocessing.augment import augment
    image=cv2.imread(str(OUT/rows[0]["images"]))
    boxes=rows[0]["boxes"]
    rng=np.random.default_rng(42)
    for s in ("val","test"):
        a,b=augment(image,boxes,s,rng)
        assert np.array_equal(image,a) and b==boxes
    for _ in range(12):
        a,b=augment(image,boxes,"train",rng)
        assert a.shape==image.shape and all(map(valid,b)) and b!=boxes
