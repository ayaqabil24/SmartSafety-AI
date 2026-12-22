import json
from pathlib import Path
import numpy as np
import yaml
import pytest
from experiment_v2 import sha,MODEL_SHA,ZIP_SHA,NAMES,prepare

def notebook(name):
    return json.loads(next(Path("notebooks").glob(name+"*.ipynb")).read_text(encoding="utf8"))

@pytest.mark.parametrize("name",["04","05"])
def test_notebook_code(name):
    cells=notebook(name)["cells"]
    for i,c in enumerate(cells):
        if c["cell_type"]=="code":
            compile("".join(c["source"]),str(i),"exec")
    text=str(cells)
    assert ZIP_SHA in text and MODEL_SHA in text and "require_t4()" in text
    assert ("model.train(" in text)==(name=="05")

def test_config_colab():
    from ultralytics.cfg import get_cfg
    args=yaml.safe_load(Path("configs/yolov8n_v2.yaml").read_text())
    cfg=get_cfg(overrides=args)
    assert (cfg.imgsz,cfg.device,cfg.patience,cfg.epochs,cfg.split)==(416,0,10,100,"val")
    assert repr(args) in "".join(notebook("05")["cells"][-3]["source"])

def test_backbone_outputs():
    p=Path("reports/figures/features")
    sample=json.loads((p/"sample.json").read_text())
    assert len(sample)==4
    for r in sample:
        assert r["split"]=="train" and sha(Path("data/processed_v2")/r["image"])==r["sha"]
        with np.load(p/(r["id"]+".npz")) as maps:
            assert len(maps)==5
            for j,k in enumerate(maps.files):
                a=maps[k]
                assert a.shape==(1,16*2**j,208//2**j,208//2**j)
                assert np.isfinite(a).all() and a.std()>0

def test_baseline_scope():
    data=json.loads(Path("reports/baseline_coco.json").read_text())
    assert sha(Path("models/yolov8n.pt"))==MODEL_SHA
    for k,n,objects in [("all",526,1320),("PPE",419,1053),("SH17",107,267)]:
        assert data[k]["images"]==n and data[k]["person"]["n"]==objects
        assert "helmet" not in data[k] and "vest" not in data[k]
        assert 0<=data[k]["person"]["AP50_95"]<=data[k]["person"]["AP50"]<=1

def test_colab_data(tmp_path):
    with pytest.raises(ValueError):
        prepare(Path("README.md"),tmp_path)
    rows=prepare(Path("artifacts/SmartSafety416_V2.zip"),tmp_path)
    cfg=yaml.safe_load((tmp_path/"development.yaml").read_text())
    assert cfg==dict(names=NAMES,path=str(tmp_path.resolve()),train="images/train",val="images/val")
    assert sum(r["split"]=="val" and r["family"]=="pos_" for r in rows)==419
