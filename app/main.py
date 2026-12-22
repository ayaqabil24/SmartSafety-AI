"""Console locale SmartSafety."""
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.inference.camera import webcam
from src.inference.service import ROOT, MODEL, detect, annotate, history, video

st.set_page_config(page_title="SmartSafety AI", page_icon="⛑️", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.1rem;max-width:1450px}
header[data-testid=stHeader]{background:transparent}
[data-testid=stSidebar] .stMainBlockContainer,[data-testid=stSidebarUserContent]{padding-top:1rem!important} h1{padding-bottom:.25rem!important} .brand{font-size:27px;letter-spacing:-1px;font-weight:800;margin-bottom:6px}
.brand b{color:#ffbc44}.tag{letter-spacing:2px;font:600 11px monospace;color:#66daca}
[data-testid=stMetric]{border:1px solid #304358;background:#152538;border-radius:13px;padding:12px 18px}
[data-testid=stMetricValue]{font-weight:700}
[data-testid=stImage] img{border-radius:12px}
h1{letter-spacing:-1.3px;font-size:2rem}
</style>""",unsafe_allow_html=True)
with st.sidebar:
    st.markdown('<div class="brand">◩ SmartSafety <b>AI</b></div>',unsafe_allow_html=True)
    mode = st.radio("SOURCE",["Démonstration","Image","Vidéo","Webcam"])
    st.divider()
    st.caption("MOTEUR DE DÉTECTION")
    st.write("YOLOv8n · 416 px · CPU")
    threshold = st.slider("Confiance minimale (%)",5,95,25,5)/100
    st.caption("NMS 0,70 · Test de référence à 25 %")
    st.caption("Usage académique local. Les médias restent dans la session. Seuls les compteurs sont journalisés.")
    if not MODEL.is_file():
        st.error("models/best.pt absent")
        st.stop()

st.markdown('<div class="tag">SÉCURITÉ CHANTIER &nbsp; / &nbsp; POSTE LOCAL</div>',unsafe_allow_html=True)
st.title("Contrôle des équipements")
live, logs, scores = st.tabs(["Inspection","Historique local","Performances"])
with live:
    data = None
    clip = None
    key = mode+str(threshold)
    if mode=="Démonstration":
        samples = sorted((ROOT/"data/processed_v2/images/train").glob("*.jpg"))[:24]
        demo = ROOT/"artifacts/extrait_train.mp4"
        if demo.exists() and st.sidebar.checkbox("Démo vidéo · 8 photos du train"):
            clip = demo
            key += "demo_video"
            st.caption("Montage de huit vues du train, sans continuité temporelle.")
        elif samples:
            sample = st.sidebar.selectbox("Exemple du train",samples,format_func=lambda p:p.stem)
            key += sample.stem
            data = sample.read_bytes()
            st.sidebar.caption("Illustration sur le train, hors évaluation.")
        else:
            st.info("Exemples absents. Sélectionnez Image pour importer une photo.")
    elif mode=="Webcam":
        if st.sidebar.toggle("Flux local C270 · 100 images",value=True):
            st.sidebar.caption("Windows · YUY2 · 320 × 240 · 5 images/s demandées. Démarrage sur Analyser.")
            clip = 0
            key += "flux"
        else:
            photo = st.camera_input("Prendre une photo")
            if photo:
                data = photo.getvalue()
                key += photo.file_id
    else:
        upload = st.file_uploader("Choisir un fichier",type=["jpg","jpeg","png","webp"] if mode=="Image" else ["mp4","avi","mov","webm"])
        if upload:
            key += upload.file_id
            if mode=="Image":
                data = upload.getvalue()
            else:
                clip = upload
    if key != st.session_state.get("key"):
        st.session_state.update(key=key, result=None)
    metrics = st.empty()
    visual, details = st.columns([1.15,1],gap="large")
    space = visual.empty()
    if data or clip is not None:
        start = st.sidebar.button("Analyser",type="primary",width="stretch")
        if data and not st.session_state.result:
            source = cv2.imdecode(np.frombuffer(data,np.uint8),1)
            if source is None:
                st.error("Image illisible")
                start = False
            else:
                space.image(source,channels="BGR",width="stretch")
        if start:
            st.session_state.result = None
            try:
                movie = None
                if clip is None:
                    source = cv2.imdecode(np.frombuffer(data,np.uint8),1)
                    report = detect(source,threshold)
                    image = annotate(source,report)
                    totals = (1,len(report["workers"]),sum(p["review"] for p in report["workers"]))
                else:
                    last = []
                    def preview(frame,info,n):
                        last[:] = [frame,info]
                        space.image(frame,channels="BGR",caption=f"Image {n} · {len(info['workers'])} personne(s)",width="stretch")
                    if clip == 0:
                        totals = webcam(preview,confidence=threshold)
                    else:
                        with tempfile.TemporaryDirectory() as folder:
                            path = Path(folder)/"analyse.mp4"
                            if isinstance(clip,Path):
                                original = clip
                            else:
                                original = Path(folder)/("source"+Path(clip.name).suffix)
                                original.write_bytes(clip.getbuffer())
                            totals = video(str(original),path,preview,confidence=threshold)
                            movie = path.read_bytes()
                    image,report = last
                history((("Démo vidéo" if isinstance(clip,Path) else mode)+f" ({threshold:.0%})",*totals))
                st.session_state.result = image,report,totals,movie
            except (ValueError,RuntimeError,OSError,cv2.error) as exc:
                st.error(str(exc))
    if st.session_state.result:
        image,report,totals,movie = st.session_state.result
        rows = report["workers"]
        alerts = sum(p["review"] for p in rows)
        with metrics.container():
            for col,title,num in zip(st.columns(4),["Personnes","Deux EPI associés","À vérifier","Images traitées"],
                                      [len(rows),len(rows)-alerts,alerts,totals[0]]):
                col.metric(title,num)
        space.image(image,channels="BGR",width="stretch")
        with details:
            st.subheader("Revue par personne")
            if totals[0]>1:
                st.caption(f"Détail de la dernière image · {totals[2]} alertes sur {totals[1]} observations cumulées.")
            if alerts:
                st.warning(f"{alerts} contrôle(s) visuel(s) recommandé(s)")
            elif rows:
                st.success("Deux équipements associés à chaque personne détectée")
            else:
                st.info("Aucune personne détectée")
            if rows:
                st.dataframe(pd.DataFrame(rows).drop(columns="review").rename(columns={"id":"N°","helmet":"Casque","vest":"Gilet"}),hide_index=True)
                for kind,name in [("helmet","Casques"),("vest","Gilets")]:
                    n = sum(p[kind]=="détecté" for p in rows)
                    st.progress(n/len(rows),text=f"{name} associés  ·  {n} / {len(rows)}")
            st.caption("Une absence de détection ne prouve pas un manquement. Vérifier les occultations, le cadrage et les associations. #? indique un EPI non attribué.")
            with st.expander("Détections et coordonnées"):
                st.json(report["objects"])
        if movie:
            st.video(movie)
            st.download_button("Exporter la vidéo sans audio",movie,"controle.mp4","video/mp4")
        else:
            st.download_button("Exporter l’image",cv2.imencode(".png",image)[1].tobytes(),"controle.png","image/png")
    elif data or clip is not None:
        details.info("Cliquez sur Analyser pour contrôler les casques et les gilets.")
with logs:
    records = pd.DataFrame(history(),columns=["Date","Source","Images","Observations","À vérifier"])
    st.caption("200 dernières analyses sur cet ordinateur. Une personne visible sur plusieurs images est comptée plusieurs fois.")
    if not records.empty:
        st.bar_chart(records.groupby("Source")[["Observations","À vérifier"]].sum(),stack=False)
        st.dataframe(records,hide_index=True,width="stretch")
        st.download_button("Exporter le journal",records.to_csv(index=False).encode("utf-8-sig"),"historique.csv","text/csv")
    else:
        st.info("Aucune analyse enregistrée.")
with scores:
    st.subheader("Détection sur le test indépendant")
    st.write("YOLOv8n localise les personnes, casques et gilets. Les associations géométriques demandent une vérification humaine.")
    folder = ROOT/"reports/figures/test"
    result = folder/"best.json"
    if result.exists():
        raw = json.loads(result.read_text())
        g = raw["all"]
        st.caption(f"{g['images']} vues · confiance de référence 25 % pour précision, rappel et F1. Le curseur agit uniquement sur les nouvelles inspections.")
        for col,label,k in zip(st.columns(3),["mAP50","mAP50–95","F1 macro"],["AP50","AP50_95","F1"]):
            col.metric(label,f"{g[k]:.2%}")
        st.dataframe(pd.DataFrame({k:g[k] for k in ("person","helmet","vest")}).T)
        st.warning("Sur SH17, seuls 13 des 55 gilets sont retrouvés. L’AP50–95 des personnes passe de 63,06 % à 55,09 % après adaptation.")
        chart=st.selectbox("Figure",["confusion","PR","F1","loss"])
        if (folder/(chart+".png")).exists():
            st.image(str(folder/(chart+".png")),width="stretch")
    else:
        st.info("Les mesures locales sont absentes. Consultez le rapport d’évaluation.")
