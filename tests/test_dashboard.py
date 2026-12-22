import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from api.main import app
from src.compliance.association import associate
from src.inference import service as svc
from evaluate_holdout import fixed, scores

def obj(label,box):
    return {"label":label,"box":box,"confidence":.9}


def test_single_assignment():
    items=[obj("person",[20,10,90,180]),obj("person",[100,10,170,180]),
           obj("helmet",[36,10,65,40]),obj("vest",[27,55,80,110])]
    rows=associate(items,(200,200))
    assert [r["review"] for r in rows]==[False,True]
    assert items[-1]["person_id"]==items[-2]["person_id"]==1


def test_overlap():
    items=[obj("person",[20,10,90,180]),obj("person",[24,10,94,180]),obj("helmet",[40,10,72,40])]
    assert all(r["helmet"]=="incertain" for r in associate(items,(200,200)))
    assert "person_id" not in items[-1]


@pytest.mark.parametrize("gear,box",[("helmet",[30,125,65,145]),("vest",[110,45,180,110])])
def test_unrelated(gear,box):
    items=[obj("person",[20,10,90,180]),obj(gear,box)]
    assert associate(items,(200,200))[0][gear]=="non détecté"
    assert "person_id" not in items[-1]


def test_crop_and_empty():
    assert associate([],(100,100))==[]
    row=associate([obj("person",[10,0,90,100])],(100,100))[0]
    assert row["helmet"]==row["vest"]=="incertain"


def test_fixed_confusion():
    cm,missed,extra=fixed([0,1,2],[0,0,2],np.array([[.9,.6,0],[0,0,.5],[0,0,.1]]),3)
    assert extra=={1} and missed=={2}
    assert cm[1,2]==1
    tp,fp,fn,p,r,f=scores(cm)
    assert list(tp)==[1,0,0] and list(fp)==[1,0,1] and list(fn)==[0,1,1]
    assert f[0]==pytest.approx(2/3)


def test_history(tmp_path):
    db=tmp_path/"history.sqlite"
    assert svc.history(path=db)==[]
    svc.history(("Image",1,4,2),db)
    assert svc.history(path=db)[0][1:]==("Image",1,4,2)


def test_bad_inputs(tmp_path):
    with TestClient(app) as client:
        assert client.get("/health").json()["checkpoint_present"]==svc.MODEL.is_file()
        assert client.post("/detect",files={"file":("bad.jpg",b"broken")}).status_code==422
    with pytest.raises(ValueError):
        svc.video(str(tmp_path/"missing.avi"),tmp_path/"output.mp4",None)


live=pytest.mark.skipif(not svc.MODEL.exists(),reason="checkpoint privé absent")
samples=sorted((svc.ROOT/"data/processed_v2/images/train").glob("*.jpg"))[:3]


@live
def test_real_api():
    with TestClient(app) as client:
        resp=client.post("/detect",files={"file":("train.jpg",samples[0].read_bytes())})
    assert resp.status_code==200
    out=resp.json()
    assert out["workers"]
    assert all(b["label"] in ("person","helmet","vest") and .25<=b["confidence"]<=1 for b in out["objects"])


@live
@pytest.mark.parametrize("limit,expected",[(None,3),(2,2)])
def test_video_and_limited_stream(tmp_path,limit,expected):
    raw=str(tmp_path/"input.avi")
    w=cv2.VideoWriter(raw,cv2.VideoWriter_fourcc(*"MJPG"),5,(416,416))
    for p in samples:
        w.write(cv2.imread(str(p)))
    w.release()
    out=tmp_path/"review.mp4"
    seen=[]
    n,persons,alerts=svc.video(raw,out,lambda f,r,i:seen.append(i),limit)
    assert n==seen[-1]==expected and persons>=alerts>=0
    check=cv2.VideoCapture(str(out))
    assert int(check.get(cv2.CAP_PROP_FRAME_COUNT))==n
    assert check.read()[0]
    check.release()


@live
def test_streamlit(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    original=svc.history
    monkeypatch.setattr(svc,"history",lambda record=None:original(record,tmp_path/"test.sqlite"))
    at=AppTest.from_file(str(svc.ROOT/"app/main.py"),default_timeout=30).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception and len(at.tabs[0].metric)==4
    assert int(at.tabs[0].metric[0].value)>0
    assert [m.label for m in at.tabs[2].metric]==["mAP50","mAP50–95","F1 macro"]
    for mode in ["Image","Vidéo","Webcam"]:
        at.radio[0].set_value(mode).run()
        assert not at.exception

