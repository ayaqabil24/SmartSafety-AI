import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import cv2
import imageio_ffmpeg
from src.compliance.association import associate

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/best.pt"
DB = ROOT / "artifacts/history.sqlite"
LOCK = threading.RLock()
_model = None


def detect(frame, confidence=.25):
    global _model
    with LOCK:
        if _model is None:
            if not MODEL.is_file():
                raise FileNotFoundError("Checkpoint best.pt absent")
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(2)
            cv2.setNumThreads(1)
            candidate = YOLO(str(MODEL))
            if candidate.names != {0:"person",1:"helmet",2:"vest"}:
                raise ValueError("Classes du modèle incompatibles")
            _model = candidate
        result = _model.predict(frame, imgsz=416, device="cpu", conf=confidence, iou=.7,
                                verbose=False, save=False)[0]
        boxes = [dict(box=b[:4], confidence=b[4], label=result.names[int(b[5])])
                 for b in result.boxes.data.tolist()]
    return {"objects":boxes, "workers":associate(boxes, frame.shape)}


def annotate(frame, report):
    out = frame.copy()
    workers = iter(report["workers"])
    for obj in report["objects"]:
        x, y, r, b = map(round, obj["box"])
        if obj["label"] == "person":
            row = next(workers)
            color = (50,149,255) if row["review"] else (160,222,40)
            label = f"#{row['id']} " + ("Revoir" if row["review"] else "2 EPI")
        else:
            color = (249,194,94)
            label = ("Casque" if obj["label"]=="helmet" else "Gilet") + " #" + str(obj.get("person_id","?"))
        label += f" {obj['confidence']:.0%}"
        cv2.rectangle(out,(x,y),(r,b),color,2)
        top = max(0,b-17) if obj["label"] == "person" else max(0,y-17)
        cv2.rectangle(out,(x,top),(x+cv2.getTextSize(label,0,.42,1)[0][0]+6,top+16),color,-1)
        cv2.putText(out,label,(x+3,top+12),0,.42,(20,28,35),1,cv2.LINE_AA)
    return out


def history(record=None, path=DB):
    path.parent.mkdir(exist_ok=True,parents=True)
    with closing(sqlite3.connect(path)) as con, con:
        con.execute("CREATE TABLE IF NOT EXISTS events (date TEXT, mode TEXT, frames INTEGER, persons INTEGER, alerts INTEGER)")
        if record:
            con.execute("INSERT INTO events VALUES (datetime('now','localtime'),?,?,?,?)",record)
            con.execute("DELETE FROM events WHERE rowid NOT IN (SELECT rowid FROM events ORDER BY rowid DESC LIMIT 200)")
        return con.execute("SELECT * FROM events ORDER BY rowid DESC").fetchall()


def video(source, output, preview, limit=None, confidence=.25):
    cap = cv2.VideoCapture(source)
    writer = None
    frames = persons = alerts = 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 1 <= fps <= 120:
            fps = 25
        while limit is None or frames < limit:
            ok, frame = cap.read()
            if not ok:
                break
            h,w = frame.shape[:2]
            scale = min(1,1280/max(h,w))
            frame = cv2.resize(frame,(int(w*scale)//2*2,int(h*scale)//2*2))
            if writer is None:
                writer = imageio_ffmpeg.write_frames(str(output),frame.shape[1::-1],fps=fps,
                    codec="libx264",macro_block_size=2, output_params=["-threads","2","-preset","veryfast"])
                writer.send(None)
            report = detect(frame,confidence)
            out = annotate(frame,report)
            writer.send(cv2.cvtColor(out,cv2.COLOR_BGR2RGB).tobytes())
            persons += len(report["workers"])
            alerts += sum(p["review"] for p in report["workers"])
            frames += 1
            if frames == 1 or frames%5 == 0 or limit:
                preview(out,report,frames)
        if not frames:
            raise ValueError("Source vidéo indisponible ou illisible")
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if limit is None and total > frames+1:
            raise ValueError("Décodage vidéo interrompu")
        preview(out,report,frames)
        return frames,persons,alerts
    finally:
        cap.release()
        if writer:
            writer.close()
