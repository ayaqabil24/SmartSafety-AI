"""Read selected original JPEG members by HTTP Range. Run from project root."""
import zipfile, subprocess, hashlib, zlib, struct, json, concurrent.futures, time
from pathlib import Path

url="https://www.kaggle.com/api/v1/datasets/download/mugheesahmad/sh17-dataset-for-ppe-detection"
tail=Path("artifacts/sh.tail")
root=Path("data/raw/sh17")
total=14096291832
sha="9bb0adfbdb06fe4e88f3929e37d32d9929ea0b0e1f324184341223665fafdf40"

def index():
    if not tail.exists():
        subprocess.run(["curl.exe","-fsSL","--max-filesize","16000000","-r","-16000000",url,"-o",str(tail)],check=True)
    assert hashlib.sha256(tail.read_bytes()).hexdigest()==sha
    return zipfile.ZipFile(tail)

def selected(z):
    for i in z.infolist()[:8099]:
        ids={int(l.split()[0]) for l in z.read("labels/"+Path(i.filename).stem+".txt").splitlines()}
        if 0 in ids and (ids & {10,16} or {7,9}<=ids):
            yield i

def get(i):
    p=root/Path(i.filename).name
    if p.exists():
        assert zlib.crc32(p.read_bytes())==i.CRC
        return
    start=i.header_offset+total-16000000
    end=start+i.compress_size+512
    for delay in (0,1,4):
        time.sleep(delay)
        try:
            b=subprocess.check_output(["curl.exe","-fsS","--max-time","90","--max-filesize",str(end-start+1),"-r",f"{start}-{end}",direct])
            assert b[:4]==b"PK\x03\x04"
            pos=30+sum(struct.unpack_from("<HH",b,26))
            out=zlib.decompress(b[pos:pos+i.compress_size],-15)
            assert zlib.crc32(out)==i.CRC and len(out)==i.file_size
            p.write_bytes(out)
            return
        except Exception:
            continue
    print("failed",p.name,flush=True)

if __name__=="__main__":
    root.mkdir(exist_ok=True)
    with index() as z:
        jobs=list(selected(z))
        print(len(jobs),sum(i.file_size for i in jobs),flush=True)
        direct=subprocess.check_output(["curl.exe","-fsS","-o","NUL","-w","%{redirect_url}",url]).decode()
        from urllib.parse import urlparse
        print(urlparse(direct).hostname,flush=True)
        assert urlparse(direct).hostname=="storage.googleapis.com" and urlparse(direct).scheme=="https"
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            list(pool.map(get,jobs))


