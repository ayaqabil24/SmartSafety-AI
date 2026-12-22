from experiment_v2 import *

def extract(model,root,rows,device,dest):
    dest.mkdir(parents=True,exist_ok=True)
    rng=random.Random(42)
    net=model.model.to(device).eval()
    sample=[]
    for src in ["PPE","SH17"]:
        for ids in ({0,1,2},{0}):
            pool=[r for r in rows if r["split"]=="train" and r["source"]==src and {b[0] for b in r["boxes"]}==ids]
            r=rng.choice(sorted(pool,key=lambda r:r["id"]))
            im=cv2.imread(str(root/r["images"]))
            tensor=torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1).unsqueeze(0).to(device).float()/255
            maps={}
            with torch.inference_mode():
                for i,layer in enumerate(net.model[:10]):
                    assert layer.f==-1
                    tensor=layer(tensor)
                    if i in (0,2,4,6,9):
                        maps[f"{i}_{type(layer).__name__}"]=tensor.cpu().numpy().copy()
            panels=[]
            def panel(a,title):
                out=cv2.copyMakeBorder(cv2.resize(a,(210,210)),32,0,0,0,0,value=(35,25,16))
                cv2.putText(out,title,(8,22),0,.48,(245,245,245),1,cv2.LINE_AA)
                return out
            panels.append(panel(im,src+" / "+r["id"]))
            for name,a in maps.items():
                assert np.isfinite(a).all()
                energy=np.sqrt(np.mean(a[0]**2,axis=0))
                lo,hi=np.percentile(energy,[1,99])
                heat=np.clip((energy-lo)/(hi-lo+1e-9)*255,0,255).astype("uint8")
                panels.append(panel(cv2.applyColorMap(heat,cv2.COLORMAP_VIRIDIS),f"{name}   {a.shape[1]}x{a.shape[2]}x{a.shape[3]}"))
            np.savez_compressed(dest/(r["id"]+".npz"),**maps)
            cv2.imwrite(str(dest/(r["id"]+".png")),np.hstack(panels))
            sample.append(dict(id=r["id"],source=src,split=r["split"],image=r["images"],sha=r["images_sha"],
                               labels=sorted(ids),shapes={k:list(v.shape) for k,v in maps.items()}))
    (dest/"sample.json").write_text(json.dumps(sample,indent=2))
    return sample

if __name__=="__main__":
    root=Path("data/processed_v2")
    rows=list(map(json.loads,(root/"manifest.jsonl").read_text().splitlines()))
    print(extract(YOLO(weights(Path("models/yolov8n.pt"))),root,rows,"cpu",Path("reports/figures/features")))
