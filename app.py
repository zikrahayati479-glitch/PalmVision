# ============================================================
# PALMVISION AI v3 — Oil Palm Ripeness Classification
# EfficientNetB3 | TensorFlow | Streamlit
# ============================================================
from pathlib import Path
from datetime import datetime
import base64, hashlib, html as hl, io, time

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "efficientnetb3_stage2_best.keras"
IMG_SIZE = (300, 300)
CLASS_NAMES = ["matang", "mengkal", "mentah"]
CLASS_INFO = {
    "matang": {"label": "Matang", "en": "Ripe", "color": "#F0883A", "description": "Ripe. Typically ready for harvest."},
    "mengkal": {"label": "Mengkal", "en": "Underripe", "color": "#E3C040", "description": "Underripe. Still transitioning."},
    "mentah": {"label": "Mentah", "en": "Unripe", "color": "#5BAA75", "description": "Unripe. Not yet ready for harvest."},
}

st.set_page_config(page_title="PalmVision AI", page_icon="🌴", layout="wide", initial_sidebar_state="expanded")


def H(t):
    return "\n".join(l.strip() for l in t.strip().splitlines() if l.strip())


def md(t):
    st.markdown(H(t), unsafe_allow_html=True)


# ============================================================
# DESIGN SYSTEM
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Sora:wght@500;600;700&display=swap');
:root{--ink:#10241A;--ink2:#17332A;--canopy:#1E4D36;--bg:#F3F5F0;--card:#fff;--line:#E2E7DE;--tx:#1A2B21;--mu:#6B7A70;--ok:#3FAE6A;--bad:#E0574F;--lime:#CDEB6B;
--spec:linear-gradient(90deg,#3F8A5A 0%,#8DB84A 30%,#E3C040 52%,#F0883A 78%,#D9531E 100%)}
html,body,[class*="css"]{font-family:'Inter',sans-serif}
.stApp{background:var(--bg)}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label{color:var(--tx)}
.block-container{max-width:1380px;padding-top:1.6rem;padding-bottom:3rem}
#MainMenu,footer{visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
.sora{font-family:'Sora',sans-serif}

/* sidebar */
[data-testid="stSidebar"]{background:var(--ink)}
[data-testid="stSidebar"] *{color:#E8EFE9}
[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.09)}
.brand{display:flex;align-items:center;gap:11px;font-family:'Sora';font-weight:700;font-size:18px;letter-spacing:-.4px}
.mark{width:26px;height:26px;border-radius:9px;background:var(--spec);background-size:200% 100%;animation:flow 6s linear infinite alternate;box-shadow:0 4px 14px rgba(240,136,58,.35)}
.side-cap{font-size:11px;color:#8FA498!important;margin:4px 0 8px}
[data-testid="stSidebar"] [role="radiogroup"]{gap:4px}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:10px 13px;border-radius:11px;transition:background .2s,transform .2s;cursor:pointer}
[data-testid="stSidebar"] [role="radiogroup"] label>div:first-child{display:none}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:rgba(255,255,255,.06);transform:translateX(3px)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:rgba(205,235,107,.14)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p{color:var(--lime)!important;font-weight:600}
.sstat{padding:13px 14px;border-radius:13px;background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.08)}
.sstat.bad{border-color:rgba(224,87,79,.6);background:rgba(224,87,79,.1)}
.sstat .h{display:flex;align-items:center;gap:9px;font-size:13px;font-weight:600}
.sstat .r{display:flex;justify-content:space-between;font-size:11.5px;margin-top:7px;color:#8FA498}
.sstat .r b{color:#E8EFE9;font-weight:500;max-width:60%;text-align:right;word-break:break-all}
.sstat .e{margin-top:8px;font-size:11.5px;color:#FFB4AF;line-height:1.5;word-break:break-word}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;position:relative;flex:none}
.dot.ok{background:var(--ok)}.dot.bad{background:var(--bad)}
.dot::after{content:"";position:absolute;inset:0;border-radius:50%;background:inherit;animation:ping 2s ease-out infinite}

/* hero */
.hero{position:relative;overflow:hidden;border-radius:24px;padding:40px 44px 0;margin-bottom:28px;color:#fff;
background:radial-gradient(700px 320px at 92% 0%,rgba(240,136,58,.22),transparent 60%),radial-gradient(600px 300px at 0% 100%,rgba(91,170,117,.25),transparent 60%),linear-gradient(135deg,#10241A,#17332A);
display:grid;grid-template-columns:1.15fr .85fr;gap:36px;animation:rise .8s cubic-bezier(.2,.8,.2,1) both}
.hero::after{content:"";position:absolute;inset:0;background:linear-gradient(105deg,transparent 42%,rgba(255,255,255,.05) 50%,transparent 58%);transform:translateX(-100%);animation:sheen 7s ease-in-out 1.5s infinite;pointer-events:none}
.pill{display:inline-flex;align-items:center;gap:9px;padding:6px 13px;border-radius:30px;font-size:12px;font-weight:500;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.14)}
.hero .t{font-family:'Sora';font-weight:700;font-size:clamp(34px,4vw,52px);line-height:1.08;letter-spacing:-1.8px;margin:20px 0 14px;animation:rise .8s .15s both}
.hero .d{color:#B9CABF;font-size:15px;line-height:1.7;max-width:520px;animation:rise .8s .3s both}
.hero-side{align-self:center;padding:22px 24px;border-radius:18px;background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.1);backdrop-filter:blur(6px);animation:rise .8s .4s both}
.hero-side .c{font-size:12px;color:#9FB4A7;margin-top:18px;line-height:1.6}
.strip{grid-column:1/-1;display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));border-top:1px solid rgba(255,255,255,.1);margin-top:6px;animation:rise .8s .55s both}
.strip div{padding:20px 0 22px;border-right:1px solid rgba(255,255,255,.08);padding-left:22px}
.strip div:first-child{padding-left:0}.strip div:last-child{border:0}
.strip b{display:block;font-family:'Sora';font-size:18px;font-weight:600}
.strip span{font-size:12px;color:#8FA498}

/* spectrum gauge (signature element) */
.gauge .track{position:relative;height:12px;border-radius:12px;background:var(--spec);margin:14px 0 12px}
.gauge .gl{display:flex;justify-content:space-between;font-size:11.5px;color:#9FB4A7;font-weight:500}
.pin{position:absolute;top:50%;left:var(--pos,50%);width:24px;height:24px;margin:-12px 0 0 -12px;border-radius:50%;background:#fff;border:5px solid var(--ink);box-shadow:0 0 0 2px rgba(255,255,255,.7),0 6px 16px rgba(0,0,0,.4);animation:pinTo 1.7s .3s cubic-bezier(.34,1.35,.5,1) both}
.pin.sweep{animation:sweep 8s ease-in-out infinite alternate}

/* cards */
.st-key-in_card,.st-key-out_card{background:var(--card);border:1px solid var(--line);border-radius:22px;padding:26px 28px;box-shadow:0 1px 2px rgba(16,36,26,.04),0 12px 32px rgba(16,36,26,.04)}
.ct{font-family:'Sora';font-size:17px;font-weight:600;color:var(--tx);letter-spacing:-.3px}
.cs{color:var(--mu);font-size:13px;margin:3px 0 4px}
.sec{font-family:'Sora';font-size:22px;font-weight:600;letter-spacing:-.6px;color:var(--tx)}
.sec-s{color:var(--mu);font-size:13.5px;margin:4px 0 18px}
[data-testid="stFileUploaderDropzone"]{background:#F8FAF6;border:1.5px dashed #B5C7BA;border-radius:15px;padding:22px;transition:all .25s}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--canopy);background:#F0F6EC;transform:scale(1.01)}
[data-testid="stFileUploaderDropzone"] *{color:var(--tx)!important}
div.stButton>button,div.stDownloadButton>button{position:relative;overflow:hidden;width:100%;min-height:50px;border-radius:13px;font-weight:600;background:var(--ink);color:#fff;border:0;transition:all .25s}
div.stButton>button::after{content:"";position:absolute;top:0;left:-70%;width:40%;height:100%;background:linear-gradient(100deg,transparent,rgba(205,235,107,.35),transparent);transform:skewX(-20deg);animation:btn 3.4s ease-in-out infinite}
div.stButton>button:hover,div.stDownloadButton>button:hover{background:var(--canopy);box-shadow:0 10px 24px rgba(16,36,26,.25);transform:translateY(-2px)}
div.stButton>button:active{transform:scale(.98)}
div.stButton>button:disabled{background:#B8C3BB;color:#fff}div.stButton>button:disabled::after{display:none}
div.stButton>button p,div.stDownloadButton>button p{color:inherit!important}
[data-testid="stSidebar"] div.stButton>button{background:rgba(255,255,255,.07);min-height:40px;font-size:13px}

/* image stage + scan */
.stage{position:relative;overflow:hidden;border-radius:16px;background:#E9EEE5;margin-top:14px;animation:rise .5s both}
.stage img{display:block;width:100%;max-height:420px;object-fit:contain}
.stage .cap{position:absolute;left:0;right:0;bottom:0;padding:26px 16px 12px;font-size:12px;font-weight:500;color:#fff;background:linear-gradient(transparent,rgba(16,36,26,.8))}
.stage.scan img{filter:brightness(.9) saturate(.9)}
.sg{position:absolute;inset:0;background-image:linear-gradient(rgba(205,235,107,.2) 1px,transparent 1px),linear-gradient(90deg,rgba(205,235,107,.2) 1px,transparent 1px);background-size:30px 30px;animation:grid 1.2s linear infinite}
.sl{position:absolute;left:0;width:100%;height:3px;background:var(--lime);box-shadow:0 0 24px 5px rgba(205,235,107,.8);animation:scan 1.6s ease-in-out infinite}
.cn{position:absolute;width:26px;height:26px;border:3px solid var(--lime);animation:corner 1.2s ease-in-out infinite}
.cn.a{top:12px;left:12px;border-right:0;border-bottom:0}.cn.b{top:12px;right:12px;border-left:0;border-bottom:0}
.cn.c{bottom:46px;left:12px;border-right:0;border-top:0}.cn.d{bottom:46px;right:12px;border-left:0;border-top:0}
.empty{text-align:center;padding:38px 16px;border:1px dashed var(--line);border-radius:16px;margin-top:14px;color:var(--mu);font-size:13px}
.empty b{display:block;color:var(--tx);font-family:'Sora';font-size:15px;margin:10px 0 4px}
.empty i{font-style:normal;font-size:34px;display:inline-block;animation:bob 2.6s ease-in-out infinite}

/* process steps */
.steps{display:flex;flex-direction:column;gap:11px;margin-top:16px}
.step{display:flex;align-items:center;gap:12px;font-size:13.5px;font-weight:500;color:#9AA79D;transition:color .3s}
.step .ic{width:20px;height:20px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;flex:none;border:1.5px solid #CBD5CD}
.step.active{color:var(--tx)}.step.active .ic{border:2px solid #D5E2D6;border-top-color:var(--canopy);animation:spin .8s linear infinite}
.step.done{color:var(--tx)}.step.done .ic{background:var(--ok);border-color:var(--ok);color:#fff;animation:pop .35s both}
.step.error .ic{background:var(--bad);border-color:var(--bad);color:#fff}
.boot .step{color:#6E8678}.boot .step.active,.boot .step.done{color:#E8EFE9}.boot .step .ic{border-color:#4C6558}
.boot .step.active .ic{border:2px solid rgba(205,235,107,.2);border-top-color:var(--lime)}

/* result */
.res{border-radius:20px;padding:26px 28px;color:#fff;background:radial-gradient(400px 200px at 100% 0%,rgba(240,136,58,.2),transparent 60%),linear-gradient(135deg,#10241A,#1B3D2E);animation:pop2 .6s cubic-bezier(.2,.9,.3,1.15) both;margin-top:14px}
.res-row{display:flex;justify-content:space-between;align-items:center;gap:18px}
.res-sub{font-size:12.5px;color:#9FB4A7}
.res-name{font-family:'Sora';font-size:40px;font-weight:700;letter-spacing:-1.5px;margin-top:6px;animation:slide .7s .2s both}
.res-desc{font-size:13px;color:#B9CABF;margin-top:4px}
.chip{display:inline-block;margin-top:14px;padding:5px 12px;border-radius:20px;font-size:12px;font-weight:500;animation:rise .6s 1s both}
.chip.high{background:rgba(63,174,106,.22);color:#9CEDBA}.chip.mid{background:rgba(227,192,64,.2);color:#F5DC85}.chip.low{background:rgba(224,87,79,.22);color:#FFB4AF}
.ring{position:relative;width:118px;height:118px;flex:none}
.ring svg{width:118px;height:118px;transform:rotate(-90deg)}
.rb{fill:none;stroke:rgba(255,255,255,.12);stroke-width:8}
.rf{fill:none;stroke:var(--lime);stroke-width:8;stroke-linecap:round;stroke-dasharray:339.3;stroke-dashoffset:339.3;filter:drop-shadow(0 0 6px rgba(205,235,107,.5));animation:ringF 1.7s .25s cubic-bezier(.3,.7,.2,1) forwards}
.rn{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-family:'Sora';font-size:26px;font-weight:700}
.rn small{font-size:12px;opacity:.75;margin-left:1px}
.rn .dc{font-size:12px;opacity:0;animation:fade .5s 1.8s forwards}
@property --num{syntax:'<integer>';inherits:false;initial-value:0}
.count{animation:cnt 1.7s .25s cubic-bezier(.3,.7,.2,1) forwards;counter-reset:num var(--num)}.count::after{content:counter(num)}
.res .gauge{margin-top:24px}
.bars{margin-top:22px}
.bt{font-size:13px;font-weight:600;color:var(--tx);margin-bottom:12px}
.br{display:grid;grid-template-columns:86px 1fr 52px;align-items:center;gap:12px;margin-bottom:11px;animation:rise .5s both;animation-delay:var(--d)}
.bn{font-size:13px;color:var(--mu);font-weight:500}.br.top .bn{color:var(--tx);font-weight:600}
.btk{height:10px;border-radius:10px;background:#EBEFE8;overflow:hidden}
.bf{height:100%;width:0;border-radius:10px;animation:grow 1.2s cubic-bezier(.3,.7,.2,1) forwards;animation-delay:calc(var(--d) + .3s)}
.bv{font-size:12.5px;font-weight:600;text-align:right;color:var(--tx)}
.note{font-size:12px;color:var(--mu);margin-top:6px;line-height:1.5}

/* banners / tables / flow */
.alert{display:flex;gap:14px;align-items:flex-start;padding:16px 20px;border-radius:15px;margin-bottom:22px;background:#FFF5F4;border:1px solid #F3CBC8;border-left:5px solid var(--bad);animation:rise .5s both}
.alert b{color:var(--tx);font-size:14px}.alert div div{color:var(--mu);font-size:12.5px;margin-top:3px;line-height:1.6}
.tw{overflow-x:auto;border-radius:16px;border:1px solid var(--line);background:#fff;animation:rise .6s both}
table.tb{width:100%;border-collapse:collapse;font-size:13px}
table.tb th{text-align:left;padding:14px 18px;font-size:12px;font-weight:500;color:var(--mu);background:#FAFBF8;border-bottom:1px solid var(--line)}
table.tb td{padding:13px 18px;color:var(--tx);border-bottom:1px solid #F0F3EE}
table.tb tbody tr{animation:row .5s both;animation-delay:var(--d);transition:background .2s}table.tb tbody tr:hover{background:#F6FAF2}
.bd{display:inline-block;padding:3px 11px;border-radius:20px;font-size:12px;font-weight:600;color:#fff}
.flow{display:flex;align-items:center;gap:12px;margin:6px 0 26px;flex-wrap:wrap}
.flow div{flex:1;min-width:130px;background:#fff;border:1px solid var(--line);border-radius:14px;padding:16px 18px;font-family:'Sora';font-weight:600;font-size:14px;animation:rise .6s both;animation-delay:var(--d)}
.flow div span{display:block;font-family:'Inter';font-weight:400;font-size:12px;color:var(--mu);margin-top:3px}
.flow i{width:34px;height:2px;background:repeating-linear-gradient(90deg,var(--canopy) 0 6px,transparent 6px 12px);background-size:12px 2px;animation:dash .8s linear infinite}
.leg{display:flex;gap:14px;align-items:flex-start;padding:18px 20px;background:#fff;border:1px solid var(--line);border-radius:16px;animation:rise .6s both;animation-delay:var(--d);transition:transform .25s,box-shadow .25s}
.leg:hover{transform:translateY(-3px);box-shadow:0 12px 28px rgba(16,36,26,.07)}
.leg .sw{width:12px;height:42px;border-radius:6px;flex:none}
.leg b{font-family:'Sora';font-size:15px;color:var(--tx)}.leg span{display:block;font-size:12.5px;color:var(--mu);margin-top:3px;line-height:1.5}
.foot{border-top:1px solid var(--line);margin-top:36px;padding-top:16px;color:var(--mu);font-size:12px}

/* boot screen */
.boot{position:fixed;inset:0;z-index:999999;display:flex;flex-direction:column;align-items:center;justify-content:center;background:radial-gradient(circle at 50% 30%,#1F4A36,#10241A 55%,#08150E);animation:fade .4s both}
.orb{position:relative;width:120px;height:120px;margin-bottom:22px}
.orb i{position:absolute;inset:0;border-radius:50%;border:1px solid rgba(205,235,107,.35);animation:spin 6s linear infinite}
.orb i:nth-child(2){inset:18px;border-style:dashed;animation-duration:9s;animation-direction:reverse}
.orb i::after{content:"";position:absolute;top:-4px;left:50%;width:8px;height:8px;margin-left:-4px;border-radius:50%;background:var(--lime);box-shadow:0 0 14px var(--lime)}
.orb b{position:absolute;inset:38px;border-radius:50%;background:var(--spec);background-size:200% 100%;animation:flow 3s linear infinite alternate,breathe 2s ease-in-out infinite}
.bt1{font-family:'Sora';font-size:26px;font-weight:700;color:#fff;letter-spacing:-.6px}
.bt2{color:#8FA498;font-size:13px;margin:4px 0 24px}
.bbar{width:min(360px,80vw);height:5px;border-radius:5px;background:rgba(255,255,255,.1);overflow:hidden;margin-top:22px}
.bbar div{height:100%;background:var(--spec);background-size:300% 100%;transition:width .5s;animation:flow 2s linear infinite alternate}
.bm{color:#9FB4A7;font-size:12.5px;margin-top:12px}

@keyframes rise{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}
@keyframes fade{from{opacity:0}to{opacity:1}}
@keyframes slide{from{opacity:0;transform:translateX(-16px)}to{opacity:1;transform:none}}
@keyframes row{from{opacity:0;transform:translateX(-12px)}to{opacity:1;transform:none}}
@keyframes pop{0%{transform:scale(0)}70%{transform:scale(1.25)}100%{transform:scale(1)}}
@keyframes pop2{0%{opacity:0;transform:scale(.94) translateY(10px)}100%{opacity:1;transform:none}}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes ping{0%{transform:scale(1);opacity:.7}80%,100%{transform:scale(2.7);opacity:0}}
@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-8px)}}
@keyframes breathe{0%,100%{transform:scale(1)}50%{transform:scale(1.18)}}
@keyframes sheen{0%{transform:translateX(-100%)}55%,100%{transform:translateX(120%)}}
@keyframes btn{0%{left:-70%}45%,100%{left:140%}}
@keyframes scan{0%,100%{top:0}50%{top:98%}}
@keyframes grid{to{background-position:30px 30px}}
@keyframes corner{0%,100%{opacity:.6}50%{opacity:1}}
@keyframes sweep{from{left:8%}to{left:92%}}
@keyframes pinTo{from{left:3%}to{left:var(--pos)}}
@keyframes flow{to{background-position:100% 0}}
@keyframes grow{to{width:var(--w)}}
@keyframes ringF{to{stroke-dashoffset:var(--off)}}
@keyframes cnt{from{--num:0}to{--num:var(--target)}}
@keyframes dash{to{background-position:12px 0}}
@media(max-width:900px){.hero{grid-template-columns:1fr;padding:28px 24px 0}.strip{grid-template-columns:1fr 1fr}.strip div{padding-left:0!important}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}}
</style>
""", unsafe_allow_html=True)


# ============================================================
# MODEL LOADER (reports real status)
# ============================================================
@st.cache_resource(show_spinner=False)
def load_model_bundle():
    r = {"ok": False, "model": None, "error": None, "filename": MODEL_PATH.name, "exists": MODEL_PATH.exists(),
         "size_mb": None, "load_time": None, "warmup_time": None, "params": None, "layers": None,
         "input_shape": None, "output_shape": None, "classes_match": None, "loaded_at": None}
    if not r["exists"]:
        r["error"] = f"File model tidak ditemukan di: {MODEL_PATH}"
        return r
    try:
        r["size_mb"] = MODEL_PATH.stat().st_size / 1048576
        t = time.perf_counter()
        m = tf.keras.models.load_model(MODEL_PATH, compile=False)
        r["load_time"] = time.perf_counter() - t
        r["model"] = m
        t = time.perf_counter()
        out = m(tf.zeros((1, *IMG_SIZE, 3)), training=False).numpy()
        r["warmup_time"] = time.perf_counter() - t
        r["params"], r["layers"] = int(m.count_params()), len(m.layers)
        r["input_shape"], r["output_shape"] = str(tuple(m.input_shape)), str(tuple(m.output_shape))
        r["classes_match"] = int(out.shape[-1]) == len(CLASS_NAMES)
        if not r["classes_match"]:
            r["error"] = f"Model punya {int(out.shape[-1])} output, aplikasi mengharapkan {len(CLASS_NAMES)}."
            return r
        r["ok"], r["loaded_at"] = True, datetime.now().strftime("%H:%M:%S")
    except Exception as e:
        r["error"] = f"{type(e).__name__}: {e}"
    return r


# ============================================================
# HELPERS
# ============================================================
def open_image(data):
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


@st.cache_data(show_spinner=False, max_entries=16)
def to_b64(data, max_w=900):
    img = open_image(data)
    if img.width > max_w:
        img = img.resize((max_w, int(img.height * max_w / img.width)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def preprocess_image(image):
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    return tf.expand_dims(tf.image.resize(arr, IMG_SIZE, method="bilinear"), 0)


def predict_image(model, image):
    x = preprocess_image(image)
    t = time.perf_counter()
    p = model(x, training=False).numpy()[0]
    el = time.perf_counter() - t
    i = int(np.argmax(p))
    return {"class": CLASS_NAMES[i], "confidence": float(p[i]), "elapsed": el,
            "probabilities": {n: float(p[k]) for k, n in enumerate(CLASS_NAMES)}}


def stage(b64, cap, scan=False):
    fx = '<div class="sg"></div><div class="sl"></div><div class="cn a"></div><div class="cn b"></div><div class="cn c"></div><div class="cn d"></div>' if scan else ""
    return H(f'<div class="stage{" scan" if scan else ""}"><img src="data:image/jpeg;base64,{b64}"/>{fx}<div class="cap">{hl.escape(cap)}</div></div>')


def gauge(p=None):
    pin = '<i class="pin sweep"></i>' if p is None else f'<i class="pin" style="--pos:{p:.1f}%"></i>'
    return f'<div class="gauge"><div class="track">{pin}</div><div class="gl"><span>Mentah</span><span>Mengkal</span><span>Matang</span></div></div>'


def steps(labels, states):
    ic = {"pending": "", "active": "", "done": "✓", "error": "✕"}
    return '<div class="steps">' + "".join(f'<div class="step {s}"><span class="ic">{ic[s]}</span>{l}</div>' for l, s in zip(labels, states)) + "</div>"


BOOT = ["Locating model file", "Loading EfficientNetB3 weights", "Warming up inference engine", "Validating output classes"]
PROC = ["Reading image", "Building image tensor", "Running neural network", "Computing probabilities"]


def splash(states, pct, msg):
    return H(f'<div class="boot"><div class="orb"><i></i><i></i><b></b></div><div class="bt1">PalmVision</div>'
             f'<div class="bt2">Oil palm ripeness intelligence</div>{steps(BOOT, states)}'
             f'<div class="bbar"><div style="width:{pct}%"></div></div><div class="bm">{hl.escape(msg)}</div></div>')


def run_boot():
    ph = st.empty()
    s = ["active", "pending", "pending", "pending"]
    ph.markdown(splash(s, 8, "Checking model directory…"), unsafe_allow_html=True)
    time.sleep(.6)
    ex = MODEL_PATH.exists()
    s[0], s[1] = ("done", "active") if ex else ("error", "pending")
    ph.markdown(splash(s, 28, "Reading weights into memory…" if ex else "Model file not found"), unsafe_allow_html=True)
    b = load_model_bundle()
    if b["model"] is not None:
        s[1], s[2] = "done", "active"
        ph.markdown(splash(s, 62, "Weights loaded"), unsafe_allow_html=True)
        time.sleep(.5)
        s[2], s[3] = ("done", "active") if b["warmup_time"] is not None else ("error", "pending")
        ph.markdown(splash(s, 84, "Warm-up complete"), unsafe_allow_html=True)
        time.sleep(.5)
        if b["warmup_time"] is not None:
            s[3] = "done" if b["classes_match"] else "error"
    elif ex:
        s[1] = "error"
    ph.markdown(splash(s, 100, "Model ready" if b["ok"] else "Model could not be loaded"), unsafe_allow_html=True)
    time.sleep(.8 if b["ok"] else 1.6)
    ph.empty()
    return b


def sidebar_status(b):
    bad = "" if b["ok"] else " bad"
    title = "Model ready" if b["ok"] else ("Model file not found" if not b["exists"] else "Model failed to load")
    rows = [("File", b["filename"])]
    if b["size_mb"] is not None: rows.append(("Size", f'{b["size_mb"]:.1f} MB'))
    if b["load_time"] is not None: rows.append(("Load time", f'{b["load_time"]:.2f} s'))
    if b["params"] is not None: rows.append(("Parameters", f'{b["params"]/1e6:.2f} M'))
    r = "".join(f'<div class="r"><span>{k}</span><b>{hl.escape(str(v))}</b></div>' for k, v in rows)
    e = f'<div class="e">{hl.escape(b["error"])}</div>' if b["error"] else ""
    return f'<div class="sstat{bad}"><div class="h"><span class="dot {"ok" if b["ok"] else "bad"}"></span>{title}</div>{r}{e}</div>'


def hero(title, desc, strip, ok=None, side=True):
    pill = ""
    if ok is not None:
        pill = f'<div class="pill"><span class="dot {"ok" if ok else "bad"}"></span>{"Model ready" if ok else "Model unavailable"}</div>'
    sd = (f'<div class="hero-side"><div class="ct" style="color:#fff;font-size:15px">Ripeness spectrum</div>{gauge()}'
          '<div class="c">Every prediction lands on this scale, from unripe to ripe.</div></div>') if side else "<div></div>"
    st_html = "".join(f"<div><b>{v}</b><span>{k}</span></div>" for k, v in strip)
    md(f'<div class="hero"><div style="padding-bottom:30px">{pill}<div class="t">{title}</div><div class="d">{desc}</div></div>{sd}<div class="strip">{st_html}</div></div>')


def level(c):
    return ("high", "High confidence") if c >= .85 else (("mid", "Medium confidence") if c >= .6 else ("low", "Low confidence · check the image"))


def result_html(res):
    info, c = CLASS_INFO[res["class"]], res["confidence"]
    pct = c * 100
    whole = int(pct)
    dec = f"{pct - whole:.2f}"[1:]
    pr = res["probabilities"]
    pos = min(97, max(3, (pr["mengkal"] * .5 + pr["matang"]) * 100))
    lc, lt = level(c)
    return H(f"""<div class="res"><div class="res-row"><div>
    <div class="res-sub">Predicted ripeness</div><div class="res-name" style="color:{info['color']}">{info['label']}</div>
    <div class="res-desc">{info['description']}</div><div class="chip {lc}">{lt}</div></div>
    <div class="ring"><svg viewBox="0 0 130 130"><circle class="rb" cx="65" cy="65" r="54"/><circle class="rf" cx="65" cy="65" r="54" style="--off:{339.3*(1-c):.1f}"/></svg>
    <div class="rn"><span class="count" style="--target:{whole}"></span><span class="dc">{dec}</span><small>%</small></div></div></div>
    {gauge(pos)}</div>""")


def bars_html(res):
    rows = ""
    for i, n in enumerate(CLASS_NAMES):
        p = res["probabilities"][n] * 100
        rows += (f'<div class="br{" top" if n == res["class"] else ""}" style="--d:{i*.14:.2f}s"><div class="bn">{CLASS_INFO[n]["label"]}</div>'
                 f'<div class="btk"><div class="bf" style="--w:{p:.2f}%;background:{CLASS_INFO[n]["color"]}"></div></div><div class="bv">{p:.1f}%</div></div>')
    return H(f'<div class="bars"><div class="bt">Class probabilities</div>{rows}</div>')


# ============================================================
# STATE + BOOT
# ============================================================
st.session_state.setdefault("history", [])
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("booted", False)

if not st.session_state.booted:
    bundle = run_boot()
    st.session_state.booted = True
else:
    bundle = load_model_bundle()
ready = bundle["ok"]

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    md('<div class="brand"><span class="mark"></span>PalmVision</div>')
    md('<div class="side-cap">Oil palm ripeness intelligence</div>')
    st.write("")
    page = st.radio("Navigation", ["Dashboard", "Analysis History", "Model Information"], label_visibility="collapsed")
    st.divider()
    md('<div class="side-cap">Model</div>')
    md(sidebar_status(bundle))
    st.write("")
    if st.button("↻  Reload model", key="reload"):
        load_model_bundle.clear()
        st.session_state.booted = False
        st.session_state.last_result = None
        st.rerun()
    st.divider()
    md('<div class="side-cap">Version 3.0 · EfficientNetB3 · 300 × 300</div>')

# ============================================================
# DASHBOARD
# ============================================================
if page == "Dashboard":
    lt = f'{bundle["load_time"]:.2f} s' if bundle["load_time"] is not None else "—"
    hero("Intelligence in every harvest.",
         "Upload a photo of an oil palm fruit and get an instant ripeness classification: unripe, underripe or ripe.",
         [("Status", "Ready" if ready else "Offline"), ("Architecture", "EfficientNetB3"), ("Input size", "300 × 300"), ("Model load time", lt)], ok=ready)

    if not ready:
        md(f'<div class="alert"><span class="dot bad" style="margin-top:6px"></span><div><b>Model is not available</b>'
           f'<div>{hl.escape(bundle["error"] or "Unknown error")}<br>Place the file in the <b>models/</b> folder, then click Reload model in the sidebar.</div></div></div>')

    left, right = st.columns(2, gap="large")
    image = image_bytes = image_hash = uploaded = None

    with left:
        with st.container(key="in_card"):
            md('<div class="ct">Image</div><div class="cs">Upload an oil palm fruit photo (JPG or PNG).</div>')
            uploaded = st.file_uploader("Upload fruit image", type=["jpg", "jpeg", "png"], label_visibility="collapsed", key="palm_up")
            preview = st.empty()
            if uploaded is not None:
                image_bytes = uploaded.getvalue()
                image_hash = hashlib.sha256(image_bytes).hexdigest()
                try:
                    image = open_image(image_bytes)
                    preview.markdown(stage(to_b64(image_bytes), uploaded.name), unsafe_allow_html=True)
                except Exception:
                    st.error("File gambar tidak dapat dibaca.")
                    image = None
            else:
                preview.markdown(H('<div class="empty"><i>📷</i><b>Ready for your image</b>Drop a photo above to begin.</div>'), unsafe_allow_html=True)
            st.write("")
            go = st.button("Analyze image" if ready else "Model unavailable", disabled=(image is None or not ready), key="go")

    with right:
        with st.container(key="out_card"):
            md('<div class="ct">Result</div><div class="cs">Classification from the EfficientNetB3 model.</div>')
            proc = st.empty()

            if go and image is not None and ready:
                b64, fn = to_b64(image_bytes), uploaded.name

                def show(msg, s):
                    preview.markdown(stage(b64, msg, scan=True), unsafe_allow_html=True)
                    proc.markdown(H(f'<div class="steps-wrap">{steps(PROC, s)}</div>'), unsafe_allow_html=True)

                try:
                    show("Reading image…", ["active", "pending", "pending", "pending"]); time.sleep(.5)
                    show("Building tensor…", ["done", "active", "pending", "pending"]); time.sleep(.5)
                    show("Running inference…", ["done", "done", "active", "pending"])
                    res = predict_image(bundle["model"], image); time.sleep(.7)
                    show("Reading probabilities…", ["done", "done", "done", "active"]); time.sleep(.5)
                    show("Analysis complete", ["done"] * 4); time.sleep(.4)
                    proc.empty()
                    preview.markdown(stage(b64, "Analysis complete · " + fn), unsafe_allow_html=True)
                    st.session_state.last_result = {"hash": image_hash, "filename": fn, "result": res}
                    st.session_state.history.insert(0, {"timestamp": datetime.now().strftime("%d/%m/%Y %H:%M:%S"), "filename": fn,
                                                        "class": res["class"], "confidence": res["confidence"], "elapsed": res["elapsed"]})
                except Exception as e:
                    proc.empty()
                    preview.markdown(stage(b64, "Analysis failed · " + fn), unsafe_allow_html=True)
                    st.error(f"Classification failed: {e}")

            saved = st.session_state.last_result
            if saved and image_hash and saved["hash"] == image_hash:
                md(result_html(saved["result"]))
                md(bars_html(saved["result"]))
                md(f'<div class="note">Inference time {saved["result"]["elapsed"]:.3f} s. Confidence is a model score, not a guarantee of correctness.</div>')
            elif not (go and image is not None):
                md('<div class="empty"><i>✳</i><b>Awaiting analysis</b>Your prediction will appear here.</div>')

    st.write("")
    md('<div class="sec">Ripeness categories</div><div class="sec-s">The three classes the model can predict.</div>')
    for i, (col, n) in enumerate(zip(st.columns(3), ["mentah", "mengkal", "matang"])):
        with col:
            inf = CLASS_INFO[n]
            md(f'<div class="leg" style="--d:{i*.12:.2f}s"><div class="sw" style="background:{inf["color"]}"></div><div><b>{inf["label"]}</b><span>{inf["description"]}</span></div></div>')

    recent = st.session_state.history[:5]
    if recent:
        st.write("")
        md('<div class="sec">Recent in this session</div><div class="sec-s">Your last five analyses.</div>')
        rb = "".join(f'<tr style="--d:{i*.05:.2f}s"><td>{x["timestamp"]}</td><td>{hl.escape(x["filename"])}</td><td><span class="bd" style="background:{CLASS_INFO[x["class"]]["color"]}">{CLASS_INFO[x["class"]]["label"]}</span></td><td>{x["confidence"]*100:.2f}%</td></tr>' for i, x in enumerate(recent))
        md(f'<div class="tw"><table class="tb"><thead><tr><th>Time</th><th>Image</th><th>Prediction</th><th>Confidence</th></tr></thead><tbody>{rb}</tbody></table></div>')

# ============================================================
# HISTORY
# ============================================================
elif page == "Analysis History":
    h = st.session_state.history
    avg = f"{sum(x['confidence'] for x in h) / len(h) * 100:.1f}%" if h else "—"
    hero("Every analysis, one workspace.", "Review the classifications made during this session and export them as CSV.",
         [("Analyses", str(len(h))), ("Avg. confidence", avg)] + [(CLASS_INFO[n]["label"], str(sum(1 for x in h if x["class"] == n))) for n in ["mentah", "mengkal", "matang"]], side=False)
    if h:
        body = "".join(
            f'<tr style="--d:{min(i, 12)*.05:.2f}s"><td>{x["timestamp"]}</td><td>{hl.escape(x["filename"])}</td>'
            f'<td><span class="bd" style="background:{CLASS_INFO[x["class"]]["color"]}">{CLASS_INFO[x["class"]]["label"]}</span></td>'
            f'<td>{x["confidence"]*100:.2f}%</td><td>{x["elapsed"]:.3f} s</td></tr>' for i, x in enumerate(h))
        md('<div class="sec">Recent analyses</div><div class="sec-s">Newest first.</div>')
        md(f'<div class="tw"><table class="tb"><thead><tr><th>Time</th><th>Image</th><th>Prediction</th><th>Confidence</th><th>Inference</th></tr></thead><tbody>{body}</tbody></table></div>')
        st.write("")
        c1, c2, _ = st.columns([1, 1, 2])
        with c1:
            st.download_button("↓  Export CSV", pd.DataFrame(h).to_csv(index=False).encode("utf-8"), "palmvision_analysis_history.csv", "text/csv")
        with c2:
            if st.button("Clear history"):
                st.session_state.history, st.session_state.last_result = [], None
                st.rerun()
    else:
        md('<div class="empty" style="background:#fff"><i>🗂️</i><b>No records yet</b>Analyze an image on the Dashboard and it will appear here.</div>')

# ============================================================
# MODEL INFORMATION
# ============================================================
else:
    hero("Behind the intelligence.", "How PalmVision turns a photo into a ripeness class, and the live state of the model file.",
         [("Status", "Ready" if ready else "Offline"), ("Parameters", f'{bundle["params"]/1e6:.1f} M' if bundle["params"] else "—"),
          ("Layers", str(bundle["layers"] or "—")), ("Warm-up", f'{bundle["warmup_time"]:.2f} s' if bundle["warmup_time"] else "—")], ok=ready, side=False)
    md('<div class="sec">Pipeline</div><div class="sec-s">From upload to prediction.</div>')
    md('<div class="flow"><div style="--d:0s">Photo<span>JPG or PNG</span></div><i></i><div style="--d:.12s">Resize<span>300 × 300, RGB</span></div><i></i>'
       '<div style="--d:.24s">EfficientNetB3<span>Feature extraction</span></div><i></i><div style="--d:.36s">Softmax<span>3 ripeness classes</span></div></div>')
    v = lambda x, f="{}": f.format(x) if x is not None else "—"
    specs = [("Architecture", "EfficientNetB3"), ("Framework", f"TensorFlow {tf.__version__} / Keras"), ("Input format", "RGB"), ("Input resolution used", "300 × 300 pixels"), ("Layers", v(bundle["layers"])), ("Warm-up inference", v(bundle["warmup_time"], "{:.2f} s")), ("Model file", bundle["filename"]), ("File size", v(bundle["size_mb"], "{:.1f} MB")),
             ("Loaded at", v(bundle["loaded_at"])), ("Load time", v(bundle["load_time"], "{:.2f} s")), ("Parameters", v(bundle["params"], "{:,}")),
             ("Model input shape", v(bundle["input_shape"])), ("Model output shape", v(bundle["output_shape"])),
             ("Output classes", "Matang, Mengkal, Mentah"), ("Class count verified", "Yes" if bundle["classes_match"] else ("No" if bundle["classes_match"] is False else "—"))]
    body = "".join(f'<tr style="--d:{i*.04:.2f}s"><td><b>{k}</b></td><td>{hl.escape(str(x))}</td></tr>' for i, (k, x) in enumerate(specs))
    md('<div class="sec">Technical specifications</div><div class="sec-s">Read live from the loaded model.</div>')
    md(f'<div class="tw"><table class="tb"><thead><tr><th>Specification</th><th>Value</th></tr></thead><tbody>{body}</tbody></table></div>')
    st.write("")
    st.info("PalmVision AI is an academic experimental system. Its predictions are model estimates and should not be treated as definitive agricultural assessments.")
    st.warning("Validation accuracy and test accuracy are different evaluation metrics. The confidence score shown here does not represent real-world accuracy.")

md('<div class="foot">PalmVision · Intelligence in every harvest · EfficientNetB3</div>')