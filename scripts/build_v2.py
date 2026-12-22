"""Build and package just the selected V2 files. V1 is never a destination."""
from v2_index import *
from split_v2 import ART
from fetch_sh17 import url,sha
from PIL import Image,ImageDraw,ImageFont

V2=Path("data/processed_v2")
PACK=ART/"SmartSafety416_V2.zip"
NOTICE=f"""SmartSafety-AI V2. Academic, non-commercial use. Modified by selection, regrouping, mapping and 416px letterbox.
PPE: Fransiscus Rolanda Malau, Personal-Protective-Equipment (PPE) Dataset, v1, CC BY 4.0
https://creativecommons.org/licenses/by/4.0/
{URL2}
ZIP SHA-256 {PIN}
SH17: Hafiz Mughees Ahmad and Afshin Rahimi, SH17: A Dataset for Human Safety and Personal Protective Equipment Detection in Manufacturing Industry (2024)
https://github.com/ahmadmughees/SH17dataset
{url}
ZIP final 16000000 bytes SHA-256 {sha}
SH17 annotations and adaptations: CC BY-NC-SA 4.0 https://creativecommons.org/licenses/by-nc-sa/4.0/
Pexels photos: individual authors and URLs in manifest.jsonl, https://www.pexels.com/license/
Internal educational use only. Do not redistribute stock photos. Retain source terms and credits.
"""

def convert(r,z):
    if r["source"]=="PPE":
        blob=z.read(r["file"])
        r["license"]="CC BY 4.0"
    else:
        blob=(root/Path(r["file"]).name).read_bytes()
        r["license"]="CC BY-NC-SA 4.0 / Pexels"
    assert digest(blob)==r["sha"]
    im=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    assert list(im.shape[:2])==r["size"]
    out,boxes=letterbox(im,r["boxes"])
    assert all(valid(b) for b in boxes)
    r["original_boxes"]=r["boxes"]
    r["boxes"]=boxes
    r["final_ph"]=phash(out)
    r["final_mirror"]=phash(out[:,::-1])
    for kind,ext,b in [("images","jpg",cv2.imencode(".jpg",out,[1,94])[1].tobytes()),
                       ("labels","txt","".join("%d %.10f %.10f %.10f %.10f\n"%tuple(b) for b in boxes).encode())]:
        path=f"{kind}/{r['split']}/{r['id']}.{ext}"
        (V2/path).write_bytes(b)
        r[kind]=path
        r[kind+"_sha"]=digest(b)

def package(rows):
    paths=["NOTICE.txt","manifest.jsonl","data.yaml"]+[r[k] for r in rows for k in ("images","labels")]
    with zipfile.ZipFile(PACK,"w") as f:
        for name in sorted(paths):
            f.writestr(zipfile.ZipInfo(name),(V2/name).read_bytes(),compress_type=0 if name.endswith("jpg") else 8)
    with PACK.open("rb") as f:
        checksum=hashlib.file_digest(f,"sha256").hexdigest()
    PACK.with_suffix(".sha256").write_text(checksum+"\n")
    print(PACK.stat().st_size,checksum)

def main():
    rows=[r for r in json.loads((ART/"selection_v2.json").read_text()) if "split" in r]
    for s in SPLITS:
        for d in ["images","labels"]:
            folder=V2/d/s
            folder.mkdir(parents=True,exist_ok=True)
            permitted={r["id"] for r in rows if r["split"]==s}
            assert all(p.stem in permitted for p in folder.iterdir()), "Unexpected V2 files"
    from concurrent.futures import ThreadPoolExecutor
    with zipfile.ZipFile(ZIP) as z, ThreadPoolExecutor(2) as pool:
        for i,_ in enumerate(pool.map(lambda r:convert(r,z),rows)):
            if i%500==0:
                print(i,flush=True)
    data=dict(names=NAMES,**{s:"images/"+s for s in SPLITS})
    # Without a fixed path Ultralytics resolves relative to the YAML directory.
    (V2/"data.yaml").write_bytes(yaml.safe_dump(data).encode())
    (V2/"NOTICE.txt").write_bytes(NOTICE.encode())
    (V2/"manifest.jsonl").write_bytes("".join(json.dumps(r)+"\n" for r in rows).encode())
    package(rows)

if __name__=="__main__":
    main()

