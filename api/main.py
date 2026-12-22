from fastapi import FastAPI, HTTPException, UploadFile
import cv2
import numpy as np
from src.inference.service import MODEL, detect

app = FastAPI(title="SmartSafety AI", version="2.0")


@app.get("/health")
def health():
    return {"checkpoint_present":MODEL.is_file()}


@app.post("/detect")
def analyze(file: UploadFile):
    data = file.file.read(10_000_001)
    if len(data)>10_000_000:
        raise HTTPException(413, "Image supérieure à 10 Mo")
    frame = cv2.imdecode(np.frombuffer(data,np.uint8),1) if data else None
    if frame is None:
        raise HTTPException(422,"Image illisible")
    try:
        return detect(frame)
    except (FileNotFoundError,ValueError) as exc:
        raise HTTPException(503,str(exc)) from exc
