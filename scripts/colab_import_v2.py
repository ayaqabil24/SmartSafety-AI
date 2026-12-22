"""Upload SmartSafety416_V2.zip and its .sha256 companion together."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import sys
import yaml

def unpack(archive, checksum, dest):
    with archive.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==checksum.read_text().strip()
    dest.mkdir(parents=True,exist_ok=False)
    with ZipFile(archive) as z:
        for entry in z.infolist():
            if not (dest/entry.filename).resolve().is_relative_to(dest.resolve()):
                raise ValueError(entry.filename)
        z.extractall(dest)
    for line in (dest/"manifest.jsonl").read_text().splitlines():
        r=json.loads(line)
        for field in ("images","labels"):
            assert hashlib.sha256((dest/r[field]).read_bytes()).hexdigest()==r[field+"_sha"]
    p=dest/"data.yaml"
    cfg=yaml.safe_load(p.read_text())
    cfg["path"]=dest.resolve().as_posix()
    p.write_text(yaml.safe_dump(cfg))
    return p

if __name__=="__main__":
    if len(sys.argv)==1:
        from google.colab import files
        files.upload()
        archive=Path("SmartSafety416_V2.zip")
    else:
        archive=Path(sys.argv[1])
    print(unpack(archive,archive.with_suffix(".sha256"),Path.cwd()/"SmartSafety416_V2"))
