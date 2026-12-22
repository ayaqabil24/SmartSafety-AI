from ppe import *
from PIL import Image, ImageDraw, ImageFont

rows=json.loads(Path("artifacts/selection.json").read_text())
final=[r for r in rows if "split" in r]
palette=["#38BDF8","#FFCA39","#52DE9C"]
def chart(name,title,labels,values):
    im=Image.new("RGB",(820,104+62*len(labels)),"#101C2A")
    d=ImageDraw.Draw(im)
    d.text((28,20),title,font=ImageFont.truetype("arialbd.ttf",26),fill="white")
    for i,(label,v) in enumerate(zip(labels,values)):
        y=84+62*i
        d.text((30,y),label,font=ImageFont.truetype("arial.ttf",20),fill="white")
        x=208+int(490*v/max(values))
        d.rectangle((208,y,x,y+24),fill=palette[i%3])
        d.text((x+12,y),str(v),font=ImageFont.truetype("arialbd.ttf",20),fill="white")
    im.save(FIG/(name+".png"))

for key,items in [("brut",rows),("final",final)]:
    boxes=[b for r in items for b in r["boxes"]]
    chart("classes_"+key,"Annotations cibles / "+key,NAMES,[sum(b[0]==k for b in boxes) for k in range(3)])
    areas=[w*h*100 for k,x,y,w,h in boxes]
    chart("boites_"+key,"Surface des boîtes en % de l’image / "+key,["< 0,1","0,1 à < 1","1 à < 5","5 à < 20","20 et plus"],np.histogram(areas,[0,.1,1,5,20,101])[0])
    print(key,len(boxes),np.percentile(areas,[10,50,90]),[sum(all(b[0]!=k for b in r["boxes"]) for r in items) for k in range(3)])
chart("dimensions","Dimensions en pixels / nombre de vues",["640 × 640 brut","416 × 416 final"],[len(rows),len(final)])
chart("splits","Images par partition",SPLITS,[sum(r["split"]==s for r in final) for s in SPLITS])
with zipfile.ZipFile(RAW) as z:
    for i in range(0,len(final),12):
        page=Image.new("RGB",(4*320,3*353),"#101C2A")
        for j,r in enumerate(final[i:i+12]):
            im=Image.open(OUT/r["images"]).resize((320,320))
            d=ImageDraw.Draw(im)
            for k,x,y,w,h in r["boxes"]:
                d.rectangle(((x-w/2)*320,(y-h/2)*320,(x+w/2)*320,(y+h/2)*320),outline=palette[k],width=2)
            u,v=320*(j%4),353*(j//4)
            page.paste(im,(u,v))
            ImageDraw.Draw(page).text((u+8,v+325),r["images"],fill="white",font=ImageFont.truetype("arial.ttf",16))
        page.save(FIG/f"galerie_{i//12:02}.jpg",quality=93)
    for r in final:
        if Path(r["images"]).stem=="0007":
            panel=np.full((640,1072,3),28,np.uint8)
            panel[:,:640]=read(z,r["source"])
            panel[112:528,656:]=cv2.imread(str(OUT/r["images"]))
            cv2.imwrite(str(FIG/"avant_apres.jpg"),panel)

