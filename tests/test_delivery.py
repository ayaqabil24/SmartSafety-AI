from pathlib import Path
import pytest
from src.inference import camera, service


def test_camera_bounds():
    for n in (0,101):
        with pytest.raises(ValueError):
            next(camera.capture(n))


@pytest.mark.skipif(not service.MODEL.exists(),reason="Poids privés absents")
def test_confidence_monotonic():
    import cv2
    frame=cv2.imread(str(service.ROOT/"data/processed_v2/images/train/v2_00000.jpg"))
    low=service.detect(frame,.25)
    high=service.detect(frame,.95)
    assert len(low["objects"])>len(high["objects"])
    assert all(o["confidence"]>=.95 for o in high["objects"])


def test_offline_demo(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    if not (service.ROOT/"artifacts/extrait_train.mp4").exists() or not service.MODEL.exists():
        pytest.skip("Actifs de démonstration privés")
    old=service.history
    monkeypatch.setattr(service,"history",lambda record=None:old(record,tmp_path/"test.sqlite"))
    a=AppTest.from_file(str(service.ROOT/"app/main.py"),default_timeout=60).run()
    a.checkbox[0].check().run()
    a.button[0].click().run()
    assert not a.exception and not a.error and a.metric[3].value=="8"
    assert a.session_state.result[-1]
