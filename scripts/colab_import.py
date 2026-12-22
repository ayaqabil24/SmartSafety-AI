"""Run in Colab with %run colab_import.py, or pass a local ZIP as argument."""
from pathlib import Path
import hashlib
import json
import sys
import zipfile
import yaml

SHA="a87a2c0091e89409a30dd6db77a4228d1a3f2d40c9cd05e7afca4c7fb8650eb1"

def unpack(blob, dest):
    if hashlib.sha256(blob).hexdigest()!=SHA:
        raise ValueError("Archive inattendue")
    from io import BytesIO
    with zipfile.ZipFile(BytesIO(blob)) as z:
        z.extractall(dest)
    for line in (dest/"manifest.jsonl").read_text().splitlines():
        r=json.loads(line)
        for k in ("images","labels"):
            if hashlib.sha256((dest/r[k]).read_bytes()).hexdigest()!=r[k+"_sha"]:
                raise ValueError(r[k])
    path=dest/"data.yaml"
    data=yaml.safe_load(path.read_text())
    data["path"]=dest.resolve().as_posix()
    path.write_text(yaml.safe_dump(data))
    return path

if __name__=="__main__":
    if len(sys.argv)>1:
        blob=Path(sys.argv[1]).read_bytes()
    else:
        from google.colab import files
        blob,=files.upload().values()
    print(unpack(blob,Path.cwd()/"SmartSafety416"))
