"""Rapatrier un export personnel Drive vérifié. Ne jamais charger de poids tiers."""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
NAME = "v2_seed42_100"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def install(source,checksum,root=ROOT):
    if digest(source)!=checksum.lower():
        raise ValueError("Empreinte inattendue")
    base=root/"artifacts"
    with tempfile.TemporaryDirectory(dir=base) as temp, zipfile.ZipFile(source) as archive:
        folder=Path(temp)
        if sum(f.file_size for f in archive.infolist())>512*1024**2:
            raise ValueError("Export trop volumineux")
        for member in archive.namelist():
            dest=(folder/member).resolve()
            if not any(dest.is_relative_to(folder/name) for name in (NAME,NAME+"_metrics")):
                raise ValueError("Chemin inattendu")
        if archive.testzip():
            raise ValueError("CRC")
        archive.extractall(folder)
        args=yaml.safe_load((folder/NAME/"args.yaml").read_text())
        for k,v in dict(epochs=100,imgsz=416,patience=10,seed=42,split="val").items():
            if args[k]!=v:
                raise ValueError(k)
        for sub in ["results.csv","weights/best.pt","weights/last.pt"]:
            if not (folder/NAME/sub).stat().st_size:
                raise ValueError(sub)
        for sub in ["best_val.json","coco_val.json"]:
            if json.loads((folder/(NAME+"_metrics")/sub).read_text())["all"]["images"]!=526:
                raise ValueError(sub)
        for name in ["best.pt","last.pt"]:
            target=root/"models"/name
            if target.exists() and digest(target)!=digest(folder/NAME/"weights"/name):
                raise FileExistsError(target)
        for name in [NAME,NAME+"_metrics"]:
            if (base/name).exists():
                raise FileExistsError(base/name)
        for name in [NAME,NAME+"_metrics"]:
            shutil.copytree(folder/name,base/name)
        for name in ["best.pt","last.pt"]:
            target=root/"models"/name
            shutil.copy2(base/NAME/"weights"/name,target)
            print(name,digest(target))
        (base/"export.sha256").write_text(checksum+"  "+source.name+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("checksum")
    args=parser.parse_args()
    install(args.source,args.checksum)
