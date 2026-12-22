"""Local Logitech C270, Windows DirectShow. No audio, disk or network output."""
from contextlib import closing
import subprocess
from threading import Timer
import imageio_ffmpeg
import numpy as np

from src.inference.service import annotate, detect


def capture(limit):
    if not 1 <= limit <= 100:
        raise ValueError("Entre 1 et 100 images attendues")
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error",
               "-f", "dshow", "-pixel_format", "yuyv422", "-video_size", "320x240",
               "-framerate", "5", "-i", "video=Logi C270 HD WebCam", "-an",
               "-frames:v", str(limit), "-threads", "1", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc:
        timer = Timer(30 + limit * .6, proc.kill)
        timer.start()
        try:
            for _ in range(limit):
                data = proc.stdout.read(320*240*3)
                if len(data) != 320*240*3:
                    raise RuntimeError("Flux C270 interrompu ou indisponible. Utilisez Image ou Vidéo.")
                yield np.frombuffer(data, np.uint8).reshape(240,320,3)
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.terminate()


def webcam(preview, limit=100, confidence=.25):
    people = alerts = 0
    with closing(capture(limit)) as frames:
        for n, frame in enumerate(frames,1):
            report = detect(frame,confidence)
            people += len(report["workers"])
            alerts += sum(w["review"] for w in report["workers"])
            preview(annotate(frame,report),report,n)
    return limit,people,alerts
