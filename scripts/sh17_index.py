from v2_index import *

MAP17={0:0,10:1,16:2}
VOC={"person":0,"helmet":1,"safety-vest":2}

def verify_xml(content,r):
    tree=ET.fromstring(content)
    w,h=(int(tree.findtext("size/"+k)) for k in ("width","height"))
    if r["size"]!=[h,w]:
        return "dimension"
    xml=[]
    for o in tree.findall("object"):
        if o.findtext("name") not in VOC:
            continue
        x1,x2,y1,y2=[int(o.findtext("bndbox/"+k)) for k in ("xmin","xmax","ymin","ymax")]
        xml.append([VOC[o.findtext("name")],x1,x2,y1,y2])
    for k,x,y,a,b in r["boxes"]:
        corners=np.array([k,(x-a/2)*w,(x+a/2)*w,(y-b/2)*h,(y+b/2)*h])
        for j,obj in enumerate(xml):
            if k==obj[0] and np.max(np.abs(corners-obj))<=1.1:
                xml.pop(j)
                break
        else:
            return "voc_mismatch"
    if xml:
        return "voc_mismatch"

def sh17():
    cache=Path("artifacts/sh17_index.json")
    old={r["file"]:r for r in json.loads(cache.read_text())} if cache.exists() else {}
    with index() as z:
        val=set(z.read("val_files.txt").decode().splitlines())
        train=set(z.read("train_files.txt").decode().splitlines())
        for i in selected(z):
            p=root/Path(i.filename).name
            if not p.exists() or p.stat().st_size!=i.file_size:
                continue
            b=p.read_bytes()
            assert zlib.crc32(b)==i.CRC
            if i.filename in old:
                assert digest(b)==old[i.filename]["sha"]
                continue
            meta=json.loads(z.read("meta-data/"+p.stem+".json"))
            lab=z.read("labels/"+p.stem+".txt")
            im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            split="val" if p.name in val else "train" if p.name in train else "unknown"
            r=analyze(im,b,i.filename,lab,MAP17,"author_"+str(meta["photographer_id"]),"SH17",split)
            if im is not None:
                error=verify_xml(z.read("voc_labels/"+p.stem+".xml"),r)
                if error:
                    r["reason"]=error
            del im
            r.update(stem=p.stem,author=meta["photographer"],url=meta["url"],pexels=meta["id"])
            old[i.filename]=r
    rows=sorted(old.values(),key=lambda r:r["file"])
    print(len(rows),Counter(r.get("reason") for r in rows),Counter(r["official"] for r in rows))
    cache.write_text(json.dumps(rows))

if __name__=="__main__":
    import zlib
    sh17()
