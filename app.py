"""
Gut Microbiome Classifier - Crohn's disease vs healthy (16S rRNA, GMrepo v3 PRJNA938107)
Mini Project Data Mining - Kelompok 8 - S1 Bioinformatika, Universitas Brawijaya

REVISI UX (UI, model, dan pipeline prediksi tidak diubah).
Alur: Loading Screen -> Beranda -> Cek Sampel -> Hasil Prediksi -> Tentang Project
  - Hasil Prediksi fokus pada ringkasan klasifikasi, detail sampel, dan kesimpulan.\n  - Importance genus dan simulasi what-if ada di halaman Eksplorasi Genus.
  - Evaluasi RF vs SVM, confusion matrix, metodologi, referensi ada di Tentang Project.

Model: HANYA Random Forest akhir dari notebook (bundle joblib: "model_rf", "feature_columns").
Semua angka pada aplikasi berasal dari model / notebook, tidak ada data buatan:
  - importance & kontribusi genus  : dibaca langsung dari model.estimators_
  - rata-rata Crohn vs Healthy     : notebook bagian 9 (15 genus teratas)
  - metrik CV / test set / CM      : notebook bagian 7-8
Jalankan:  streamlit run app.py
"""
import base64
import html as _html
import inspect
import math
import re
from contextlib import contextmanager
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# ======================================================================
# KONFIGURASI & DATA DARI NOTEBOOK
# ======================================================================
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()
MODEL_FILE = BASE_DIR / "gut_microbiome_models.joblib"

NON_FEATURE_COLS = ["Label", "label", "sample_id"]          # sama seperti app.py awal
ID_CANDIDATES = ["accession_id", "sample_id", "run_id", "sample", "id", "Sample_ID"]
LABEL_CANDIDATES = ["Label", "label"]
CONF_HIGH, CONF_MID = 0.80, 0.60
IMP_STEP = 15                       # jumlah genus awal & penambahan tiap "Tampilkan lebih banyak"

# Nama genus: hasil query NCBI Taxonomy pada notebook (15 TaxID teratas menurut importance RF)
TAXON_NAMES = {
    1407607: "Fusicatenibacter", 207244: "Anaerostipes", 1263: "Ruminococcus", 1501226: "Romboutsia",
    216851: "Faecalibacterium", 189330: "Dorea", 292632: "Subdoligranulum", 1301: "Streptococcus",
    404402: "Howardella", 1485: "Clostridium", 580024: "Enterorhabdus", 375288: "Parabacteroides",
    1654: "Actinomyces", 102106: "Collinsella", 239759: "Alistipes",
}
# Rata-rata relative abundance (%) pada 120 sampel: (Crohn's, Healthy) - notebook bagian 9
MEAN_AB = {
    1407607: (1.005974, 2.087464), 207244: (1.302448, 2.337778), 1263: (1.314278, 2.693443),
    1501226: (0.598034, 1.342696), 216851: (5.973468, 6.061487), 189330: (1.569806, 2.451487),
    292632: (2.414275, 3.089111), 1301: (5.510276, 2.440643), 404402: (0.126535, 0.0),
    1485: (0.711930, 1.798983), 580024: (0.078237, 0.295624), 375288: (1.304023, 1.276614),
    1654: (0.208529, 0.043864), 102106: (1.712683, 2.503733), 239759: (1.663759, 2.188851),
}
# What-if: 4 genus. Arah dari MEAN_AB (diverifikasi di atas):
#   Fusicatenibacter 1,01 vs 2,09 dan Anaerostipes 1,30 vs 2,34 -> lebih RENDAH di Crohn's
#   Streptococcus    5,51 vs 2,44 dan Actinomyces    0,21 vs 0,04 -> lebih TINGGI di Crohn's
WHATIF_GENERA = [1407607, 207244, 1301, 1654]
WI_SCENARIOS = {"low": [1407607, 207244], "strep": [1301]}   # tombol skenario

# Evaluasi dari notebook (Random Forest) - bagian 7 (test set 24 sampel) dan bagian 8 (5-fold CV, data latih)
RF_TEST = {"F1 macro": 0.850, "Recall macro": 0.800, "Precision macro": 0.952, "Bal. accuracy": 0.800, "ROC-AUC": 0.989, "Accuracy": 0.917}
RF_CV = {"Accuracy": (0.927, 0.054), "Balanced accuracy": (0.864, 0.128), "Precision macro": (0.881, 0.110),
         "Recall macro": (0.864, 0.128), "F1 macro": (0.867, 0.118), "ROC-AUC": (0.959, 0.024)}
SVM_CV = {"Accuracy": (0.865, 0.053), "Balanced accuracy": (0.685, 0.092), "Precision macro": (0.882, 0.112),
          "Recall macro": (0.685, 0.092), "F1 macro": (0.721, 0.105), "ROC-AUC": (0.836, 0.135)}
RF_CM = [[19, 0], [2, 3]]       # baris: asli [Crohn, Healthy]; kolom: prediksi [Crohn, Healthy]

C = {"teal950": "#0b2e33", "teal800": "#14474d", "teal600": "#23777b", "teal400": "#4fb0ae", "sage": "#8fbf9f",
     "coral": "#e0684b", "slate": "#4d6166", "ink": "#17262a", "grey": "#b8c4c6"}

# Alur baru: Loading Screen -> Beranda -> Cek Sampel -> Hasil Prediksi -> Tentang Project
PAGES = [("beranda", "Beranda"), ("cek", "Cek Sampel"), ("hasil", "Hasil Prediksi"), ("genus", "Eksplorasi Genus"), ("tentang", "Tentang Project")]

st.set_page_config(page_title="Gut Microbiome Classifier", page_icon="🧬", layout="wide", initial_sidebar_state="collapsed")


def _stretch(fn):
    return {"width": "stretch"} if "width" in inspect.signature(fn).parameters else {"use_container_width": True}


S_BTN, S_DF, S_ALT = _stretch(st.button), _stretch(st.dataframe), _stretch(st.altair_chart)

# ======================================================================
# CSS (desain lama dipertahankan; ditambah gaya loading bakteri & validasi)
# ======================================================================
BG = {
    "ringkasan": "radial-gradient(circle at 18% 12%,#cfeadb 0,transparent 42%),radial-gradient(circle at 88% 28%,#f9ddd1 0,transparent 36%),radial-gradient(circle at 50% 110%,#bfe0dd 0,transparent 48%),#f4f7f2",
    "data": "radial-gradient(rgba(20,71,77,.17) 1px,transparent 1.3px) 0 0/22px 22px,linear-gradient(180deg,#e5f1e8,#f2f7f4)",
    "prediksi": "repeating-linear-gradient(45deg,rgba(20,71,77,.045) 0 1px,transparent 1px 16px),linear-gradient(160deg,#e6f1ef 0%,#f7f6f1 52%,#fbe8df 100%)",
    "genus": "radial-gradient(ellipse at 80% 0%,rgba(224,104,75,.18),transparent 55%),#f6f3ec",
    "metodologi": "repeating-linear-gradient(180deg,transparent 0 31px,rgba(20,71,77,.085) 31px 32px),linear-gradient(180deg,#eef5ef,#f5f4ee)",
    "kesimpulan": "radial-gradient(circle at 82% 8%,#d7f0e8 0,transparent 40%),radial-gradient(circle at 8% 92%,#fbe2d6 0,transparent 42%),#f5f7f0",
}
PAGE_BG = {"beranda": "ringkasan", "cek": "data", "hasil": "prediksi", "genus": "genus", "tentang": "metodologi"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;700;800&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');
:root{--teal-950:#0b2e33;--teal-800:#14474d;--teal-600:#23777b;--teal-400:#4fb0ae;--teal-100:#d8ecea;--sage-300:#bcdcc6;--sage-100:#e5f1e8;
--bio:#2f9e6e;--coral:#e0684b;--coral-soft:#f8d9cd;--ink:#17262a;--slate:#4d6166;--line:rgba(20,71,77,.14);
--grad-accent:linear-gradient(135deg,#2f9e6e 0%,#23777b 60%,#14474d 100%);--grad-warm:linear-gradient(135deg,#f29a72 0%,#e0684b 100%);
--glass:rgba(255,255,255,.62);--glass-line:rgba(255,255,255,.78);--shadow:0 18px 40px -26px rgba(11,46,51,.45);
--font-d:'Plus Jakarta Sans',system-ui,sans-serif;--font-b:'Inter',system-ui,sans-serif;--font-m:'JetBrains Mono',ui-monospace,monospace}
html,body,.stApp,[class*="css"]{font-family:var(--font-b);color:var(--ink)}
#MainMenu,footer,[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="collapsedControl"]{display:none!important}
header[data-testid="stHeader"]{background:transparent;height:0}
.block-container{max-width:1200px;padding:0 24px 80px!important;position:relative;z-index:1}
h1,h2,h3,h4{font-family:var(--font-d);color:var(--ink);letter-spacing:-.01em}
p,li{color:#2b3e43}
.muted{color:var(--slate);font-size:13.5px}
.mono,code{font-family:var(--font-m);font-size:.9em}
.bgfx{position:fixed;inset:0;z-index:0;pointer-events:none;overflow:hidden}
.blob{position:absolute;border-radius:50%;filter:blur(70px);opacity:.5}
.b1{width:460px;height:460px;left:-120px;top:-100px;background:#7cc9a4}
.b2{width:420px;height:420px;right:-100px;top:10%;background:#f3a385}
.b3{width:380px;height:380px;left:30%;bottom:-160px;background:#6bb9b6}
.wave{position:absolute;left:-50%;width:200%;height:46%;background-repeat:repeat-x;background-size:520px 100%;animation:drift 26s linear infinite}
.w1{bottom:-4%;background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 520 200'><path d='M0 100 C 130 40, 260 160, 390 90 S 520 60, 520 100' fill='none' stroke='%2314474d' stroke-opacity='.16' stroke-width='2'/><path d='M0 130 C 130 70, 260 190, 390 120 S 520 90, 520 130' fill='none' stroke='%2314474d' stroke-opacity='.10' stroke-width='2'/></svg>")}
.w2{bottom:6%;animation-duration:38s;animation-direction:reverse;background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 520 200'><path d='M0 60 C 120 110, 240 10, 390 70 S 520 110, 520 60' fill='none' stroke='%23e0684b' stroke-opacity='.22' stroke-width='2'/></svg>")}
@keyframes drift{to{transform:translateX(260px)}}
@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes spin{to{transform:rotate(360deg)}}
.block-container>div{animation:rise .5s cubic-bezier(.2,.7,.2,1)}

/* top bar */
.st-key-topbar{position:sticky;top:0;z-index:60;margin:0 -24px 22px;padding:10px 24px;background:rgba(247,246,241,.82);backdrop-filter:blur(14px) saturate(1.2);border-bottom:1px solid var(--line)}
.st-key-topbar [data-testid="stHorizontalBlock"]{align-items:center;gap:.5rem}
.brand{display:flex;align-items:center;gap:10px}
.brand strong{display:block;font-family:var(--font-d);font-size:15px}
.brand small{display:block;color:var(--slate);font-size:12px}
.mark{width:34px;height:34px;border-radius:11px;background:var(--grad-accent);position:relative;flex:none;box-shadow:0 6px 16px -6px rgba(20,71,77,.6)}
.mark:after{content:"";position:absolute;inset:9px;border-radius:50%;border:2px solid #fff;border-right-color:transparent;animation:spin 6s linear infinite}
.st-key-navrow{background:rgba(20,71,77,.07);border-radius:999px;padding:4px}
.st-key-navrow [data-testid="stHorizontalBlock"]{gap:2px}
.st-key-navrow button{border:0!important;border-radius:999px!important;padding:6px 8px!important;font-weight:600;font-size:14px;min-height:0;box-shadow:none}
.st-key-navrow [data-testid="stBaseButton-secondary"]{background:transparent!important;color:var(--slate)!important}
.st-key-navrow [data-testid="stBaseButton-secondary"]:hover{color:var(--teal-800)!important}
.st-key-navrow [data-testid="stBaseButton-primary"]{background:#fff!important;color:var(--teal-800)!important;box-shadow:0 4px 14px -8px rgba(11,46,51,.6)!important}

/* buttons */
.stButton button,.stDownloadButton button{border-radius:12px;font-weight:600;font-size:14px;padding:.55rem 1.1rem;transition:transform .2s,box-shadow .2s,filter .2s;border:0}
.stButton [data-testid="stBaseButton-primary"],.stDownloadButton [data-testid="stBaseButton-primary"]{background:var(--grad-accent);color:#fff;box-shadow:0 10px 22px -14px rgba(20,71,77,.9)}
.stButton [data-testid="stBaseButton-secondary"],.stDownloadButton [data-testid="stBaseButton-secondary"]{background:rgba(255,255,255,.75);color:var(--teal-800);box-shadow:inset 0 0 0 1px var(--line)}
.stButton button:hover,.stDownloadButton button:hover{transform:translateY(-1px);filter:brightness(1.04)}
[class*="st-key-warmbtn"] [data-testid="stBaseButton-primary"]{background:var(--grad-warm)!important;box-shadow:0 10px 22px -14px rgba(224,104,75,.9)!important}

/* surfaces */
div[class*="st-key-glass_"],.glass{background:var(--glass);backdrop-filter:blur(14px) saturate(1.15);border:1px solid var(--glass-line);box-shadow:var(--shadow);border-radius:20px}
div[class*="st-key-glass_"]{padding:22px 24px}
.glass.card{padding:22px;position:relative}
.glass.card h3,div[class*="st-key-glass_"] h3{font-size:17px;margin:0 0 .4em}
.sec-title{font-family:var(--font-d);font-size:22px;font-weight:800;letter-spacing:-.03em;margin:34px 0 14px}
.eyebrow{display:inline-block;font-size:11.5px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--teal-800);margin-bottom:14px;padding:6px 12px;border-radius:999px;background:rgba(255,255,255,.85);border:1px solid rgba(79,176,174,.6);box-shadow:0 0 0 4px rgba(79,176,174,.12),0 0 18px rgba(79,176,174,.28)}
.hero{padding:40px 40px 30px}
.hero h1{font-size:clamp(30px,4.4vw,54px);max-width:20ch;margin:0 0 14px;font-weight:800;letter-spacing:-.035em;line-height:1.1}
.hero h1 em{font-style:normal;color:transparent;background-image:linear-gradient(90deg,rgba(255,49,49,1),rgba(255,145,77,1));-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;display:inline-block;font-weight:800}
.hero .sub{font-size:17px;color:#2b3e43;max-width:64ch;margin:0 0 22px}
.lead{font-size:17px;color:#2b3e43;max-width:72ch}
.dropcap::first-letter{float:left;font-family:var(--font-d);font-weight:800;font-size:3.7em;line-height:.9;margin:.06em .14em 0 0;padding:.12em .16em .04em;border-radius:14px;background:var(--grad-accent);color:#fff}
.fine{margin-top:22px;padding:12px 16px;border-radius:12px;background:rgba(255,255,255,.6);font-size:13px;color:var(--slate);border:1px dashed rgba(20,71,77,.25)}
.fine strong{color:var(--teal-800)}
.statrow{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:18px}
.stat{padding:16px 18px;border-radius:16px;background:rgba(255,255,255,.7);border:1px solid var(--line)}
.stat b{display:block;font-family:var(--font-d);font-size:28px;color:var(--teal-800);line-height:1.1}
.stat small{color:var(--slate);font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:.05em}
.intro{padding:30px 34px;margin-top:20px}
.intro-h{font-family:var(--font-d);font-size:clamp(22px,2.6vw,30px);font-weight:800;letter-spacing:-.03em;margin:4px 0 10px}
.intro3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:18px}
.intro3>div{padding:18px;border-radius:18px;background:rgba(255,255,255,.62);border:1px solid var(--line)}
.intro3 b{display:block;font-family:var(--font-d);font-size:15px;margin-bottom:6px}
.intro3 p{font-size:13.5px;color:var(--slate);margin:0}
.pipeline{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.step{padding:18px 18px 20px;border-radius:20px;transition:transform .3s,box-shadow .3s}
.step:hover{transform:translateY(-4px);box-shadow:0 26px 40px -24px rgba(11,46,51,.55)}
.step .n{display:inline-block;font-family:var(--font-m);font-size:12px;color:var(--coral);font-weight:600;padding:3px 10px;border-radius:999px;border:1px solid rgba(224,104,75,.45);background:#fff}
.step h4{font-size:16px;margin:8px 0 4px}.step p{font-size:13.5px;color:var(--slate);margin:0}
.links{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
.linkcard{display:flex;flex-direction:column;gap:6px;padding:16px;border-radius:16px;text-decoration:none!important;color:var(--ink)!important;min-height:132px;transition:transform .25s,box-shadow .25s}
.linkcard:hover{transform:translateY(-3px);box-shadow:0 20px 30px -22px rgba(11,46,51,.6)}
.linkcard small{font-family:var(--font-m);font-size:11px;color:var(--slate);word-break:break-all}
.linkcard b{font-family:var(--font-d);font-size:14.5px;line-height:1.3}
.linkcard .go{margin-top:auto;font-size:13px;font-weight:700;color:var(--coral)}
.stepper{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 18px;padding:0}
.stepper li{list-style:none;display:flex;align-items:center;gap:8px;padding:7px 12px 7px 7px;border-radius:999px;background:rgba(255,255,255,.6);font-size:13px;color:var(--slate);border:1px solid var(--line)}
.stepper li b{width:24px;height:24px;border-radius:50%;display:grid;place-items:center;background:var(--sage-100);color:var(--teal-800);font-size:12px}
.stepper li.on{background:#fff;color:var(--teal-950);font-weight:600;box-shadow:0 8px 18px -12px rgba(11,46,51,.7)}
.stepper li.on b{background:var(--grad-accent);color:#fff}.stepper li.done b{background:var(--teal-400);color:#fff}
.vrow{display:flex;gap:8px;font-size:13px;align-items:flex-start;padding:7px 9px;border-radius:10px;background:rgba(255,255,255,.7);margin-bottom:6px}
.vrow i{font-style:normal;font-size:11px;font-weight:700;padding:2px 7px;border-radius:6px;flex:none;color:#fff}
.vrow.ok i{background:var(--bio)}.vrow.warn i{background:#d19a2b}.vrow.err i{background:#c8443a}
.vsum{font-size:13.5px;font-weight:600;color:var(--teal-800);margin-bottom:8px}
.crit{display:flex;gap:.8rem;align-items:flex-start;padding:.65rem 0;border-bottom:1px solid var(--line)}
.crit:last-child{border-bottom:none}
.crit .n{flex:0 0 28px;height:28px;border-radius:8px;background:var(--sage-100);color:var(--teal-800);font-family:var(--font-m);font-size:12px;display:flex;align-items:center;justify-content:center}
.crit b{font-weight:600}.crit span{display:block;color:var(--slate);font-size:13px;margin-top:1px}
.chip{font-size:11px;font-weight:700;padding:2px 8px;border-radius:999px;background:var(--sage-100);color:var(--teal-800)}
.chip.cd{background:var(--coral-soft);color:#9c3b22}.chip.h{background:#dff3e8;color:#1e6e4b}
.tag{display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:700;padding:4px 10px;border-radius:999px;background:var(--sage-100);color:var(--teal-800);border:1px solid rgba(20,71,77,.1)}
.tag.warm{background:var(--coral-soft);color:#9c3b22;border-color:rgba(224,104,75,.25)}
.badge{display:inline-block;padding:7px 14px;border-radius:999px;font-family:var(--font-d);font-weight:800;font-size:15px;color:#fff;background:var(--grad-accent)}
.badge.cd{background:var(--grad-warm)}
.banner{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:16px 20px;margin-bottom:18px}
.banner strong{font-family:var(--font-d);font-size:17px}
.panel1{padding:26px 28px;display:grid;grid-template-columns:1fr 1fr;gap:28px;align-items:center;margin-bottom:18px}
.verdict-k{font-size:12px;letter-spacing:.12em;text-transform:uppercase;font-weight:700;color:var(--slate)}
.verdict{font-family:var(--font-d);font-weight:800;font-size:clamp(28px,3.6vw,44px);line-height:1.05;margin:8px 0 10px}
.verdict.cd{color:var(--coral)}.verdict.h{color:var(--teal-800)}
.meter{margin-bottom:14px}.meter .row{display:flex;justify-content:space-between;font-size:13px;margin-bottom:6px;font-weight:600}
.meter .track{height:12px;border-radius:999px;background:rgba(20,71,77,.09);overflow:hidden;position:relative}
.meter .fill{height:100%;border-radius:999px;background:var(--grad-accent)}.meter .fill.cd{background:var(--grad-warm)}
.meter .mid{position:absolute;left:50%;top:0;bottom:0;width:2px;background:rgba(255,255,255,.9)}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:14px}
.kpi{padding:11px 12px;border-radius:14px;background:rgba(255,255,255,.75);border:1px solid var(--line)}
.kpi small{display:block;font-size:11.5px;color:var(--slate);font-weight:600}.kpi b{font-family:var(--font-m);font-size:18px;color:var(--teal-950)}
.kpi.hi{background:var(--grad-accent);border-color:transparent}.kpi.hi small,.kpi.hi b{color:#fff}
.cm{display:grid;grid-template-columns:auto 1fr 1fr;gap:6px;align-items:center;font-size:12.5px;margin-top:8px}
.cm .h{font-weight:600;color:var(--slate);text-align:center;font-size:11.5px}
.cm .cell{padding:14px 6px;border-radius:12px;text-align:center;font-family:var(--font-m);font-size:19px;font-weight:600}
.cm .cell small{display:block;font-family:var(--font-b);font-size:10.5px;font-weight:600;opacity:.8}
.decision{padding:14px 16px;border-radius:14px;background:rgba(255,255,255,.7);border:1px solid var(--line);font-size:14px;margin-top:14px}
.votes{display:flex;height:14px;border-radius:999px;overflow:hidden;margin:10px 0 4px}
.votes i{display:block}
.detail{margin-top:10px;padding:16px 18px;border-radius:16px;background:linear-gradient(180deg,#fff,#f6fbf8);border:1px solid var(--line)}
.detail dl{display:grid;grid-template-columns:auto 1fr;gap:6px 14px;margin:0;font-size:13.5px}
.detail dt{color:var(--slate)}.detail dd{margin:0;font-family:var(--font-m);font-size:12.5px;text-align:right}
.wres{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:16px}
.mini{padding:16px 18px;border-radius:16px}
.mini small{font-size:12px;color:var(--slate);font-weight:600}.mini b{display:block;font-family:var(--font-d);font-size:20px;margin:4px 0 2px}
.mini .big{font-family:var(--font-m);font-size:30px;font-weight:600;color:var(--teal-950)}
.warnline{color:#9c3b22;font-weight:600;font-size:13px}
.disclaimer{padding:24px 26px;border-radius:20px;border:1.5px solid rgba(224,104,75,.55);background:rgba(255,246,241,.85);margin-top:24px}
.disclaimer h3{color:#9c3b22}.disclaimer ul{margin:8px 0 0;padding-left:20px}.disclaimer li{margin-bottom:6px}
.interp{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.interp>div{padding:22px 24px;border-radius:20px}
.interp .num{display:inline-grid;place-items:center;width:30px;height:30px;border-radius:50%;background:linear-gradient(135deg,#4FE0D0,#23777b);color:#fff;font-family:var(--font-d);font-weight:700;font-size:13px}
.interp h4{font-size:17px;margin:12px 0 6px}.interp p{font-size:14px;margin:0}
.interp-h{font-family:var(--font-d);font-size:clamp(26px,3.4vw,40px);font-weight:800;letter-spacing:-.03em;line-height:1.15;max-width:28ch;margin:0 0 14px}
.list-card{padding:20px 26px;border-radius:20px}.list-card ul{margin:0;padding-left:20px;display:grid;gap:8px;font-size:14.5px}
.upstate{margin-top:14px;padding:12px 14px;border-radius:12px;background:rgba(20,71,77,.05);font-size:13.5px;color:var(--slate)}.upstate strong{color:var(--teal-800)}
.srcbadge{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:4px 0 14px;padding:10px 14px;border-radius:12px;background:rgba(224,104,75,.08);font-size:13.5px;color:var(--slate)}.srcbadge strong{color:var(--teal-800)}
.selcount{font-size:13px;color:var(--slate);margin:6px 0 8px}.selcount b{color:var(--teal-800)}
.warnbox{border-left:4px solid var(--coral)}
.emptybox{padding:26px;text-align:center;border-radius:18px;border:2px dashed rgba(20,71,77,.28);background:rgba(255,255,255,.5)}
.emptybox b{font-family:var(--font-d);font-size:17px}

/* widgets */
[data-testid="stFileUploader"] section{border:2px dashed rgba(20,71,77,.28);border-radius:16px;background:rgba(255,255,255,.55);padding:20px}
[data-testid="stFileUploader"] section:hover{border-color:var(--coral);background:rgba(248,217,205,.4)}
[data-testid="stExpander"]{background:var(--glass);border:1px solid var(--glass-line)!important;border-radius:18px;box-shadow:var(--shadow)}
[data-testid="stExpander"] summary{font-family:var(--font-d);font-weight:700}
[data-testid="stTextInput"] input,[data-baseweb="select"]>div{border-radius:10px}
div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden}
[data-testid="stSlider"] [role="slider"]{background:var(--teal-600)}
[data-testid="stButtonGroup"] button{border-radius:9px}
@media (max-width:1000px){.intro3,.interp,.pipeline,.pipeline.p4,.links,.statrow,.panel1,.wres{grid-template-columns:1fr 1fr}}
@media (max-width:720px){.intro3,.interp,.pipeline,.pipeline.p4,.links,.statrow,.panel1,.wres{grid-template-columns:1fr}.hero{padding:26px 22px}.bacsplash h1{font-size:1.7rem}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}

/* ---- revisi UX: loading bakteri, validasi, legenda, what-if ---- */
@keyframes bacfloat{0%,100%{transform:translateY(0) rotate(-4deg)}50%{transform:translateY(-12px) rotate(5deg)}}
@keyframes bacpulse{0%,100%{transform:scale(.9);opacity:.35}50%{transform:scale(1.12);opacity:.75}}
@keyframes bacorbit{to{transform:rotate(360deg)}}
@keyframes bacslide{0%{transform:translateX(-100%)}100%{transform:translateX(260%)}}
.bacsplash{height:78vh;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;position:relative;z-index:2}
.bacstage{position:relative;width:210px;height:210px;margin-bottom:22px;display:grid;place-items:center}
.bacstage .ring{position:absolute;inset:8px;border-radius:50%;background:radial-gradient(circle,rgba(79,176,174,.38),transparent 68%);animation:bacpulse 2.4s ease-in-out infinite}
.bacstage .orbit{position:absolute;inset:0;border-radius:50%;border:2px dashed rgba(35,119,123,.28);animation:bacorbit 14s linear infinite}
.bacstage .orbit i{position:absolute;top:-6px;left:50%;width:12px;height:12px;margin-left:-6px;border-radius:50%;background:var(--coral)}
.bacstage .orbit i+i{top:auto;bottom:-5px;left:30%;width:9px;height:9px;background:var(--teal-400)}
.bacstage img{width:176px;height:176px;position:relative;animation:bacfloat 3.2s ease-in-out infinite}
.bacsplash .kick{font-family:var(--font-m);font-size:12px;letter-spacing:.3em;color:var(--teal-600)}
.bacsplash h1{font-family:var(--font-d);font-size:2.3rem;font-weight:800;letter-spacing:-.02em;color:var(--ink);margin:.5rem 0 .2rem}
.bacsplash p{color:var(--slate);font-size:.95rem;margin:0}
.bactrack{width:260px;height:5px;background:rgba(20,71,77,.12);border-radius:5px;margin:1.8rem 0 .8rem;overflow:hidden;position:relative}
.bactrack:after{content:"";position:absolute;inset:0;width:40%;background:linear-gradient(90deg,#2f9e6e,#23777b);border-radius:5px;animation:bacslide 1.3s ease-in-out infinite}
.bacsplash .msg{font-family:var(--font-m);font-size:12px;color:var(--slate)}
.bacload{display:flex;align-items:center;gap:16px;padding:12px 20px;margin:10px 0;border-radius:18px;background:var(--glass);border:1px solid var(--glass-line);box-shadow:var(--shadow)}
.bacload img{width:56px;height:56px;flex:none;animation:bacfloat 2.4s ease-in-out infinite}
.bacload b{font-family:var(--font-d);display:block;font-size:15px}
.bacload small{color:var(--slate);font-size:12.5px}
.vstatus{display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:14px 18px;border-radius:16px;margin-bottom:12px;border:1px solid var(--line);background:rgba(255,255,255,.7)}
.vstatus strong{font-family:var(--font-d);font-size:16px}
.vstatus.ok{border-left:5px solid var(--bio)}.vstatus.warn{border-left:5px solid #d19a2b}.vstatus.err{border-left:5px solid #c8443a}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--slate);margin:4px 0 10px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.legend i{width:11px;height:11px;border-radius:3px;display:inline-block;flex:none}
.autotext{padding:14px 18px;border-radius:14px;background:rgba(255,255,255,.75);border-left:4px solid var(--teal-600);font-size:14.5px;margin:6px 0 12px}
.concl{padding:30px 34px;margin-top:10px}
.concl ul{margin:10px 0 0;padding-left:20px;display:grid;gap:8px;font-size:15px}
.pipeline.p4{grid-template-columns:repeat(4,1fr)}
.flow{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.flow .step{position:relative}
.sec-sub{color:var(--slate);font-size:14px;margin:-6px 0 14px;max-width:80ch}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def clean(s):
    return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())


def embed_html(src, height):
    """Sematkan HTML (ilustrasi usus 3D). Memakai st.iframe bila ada (Streamlit baru), jika tidak components.html."""
    try:
        if hasattr(st, "iframe"):
            st.iframe(src, height=height)
            return
    except Exception:
        pass
    components.html(src, height=height)


def html(s):
    st.markdown(clean(s), unsafe_allow_html=True)


def esc(s):
    return _html.escape(str(s))


def fmt(x, d=1):
    return f"{x:,.{d}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def pct(x, d=1):
    return fmt(x * 100, d) + "%"


# ======================================================================
# ANIMASI BAKTERI (SVG + CSS, tanpa library tambahan)
# ======================================================================
BACTERIA_SVG = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 220 220'>
<defs><linearGradient id='g1' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#4fb0ae'/><stop offset='.55' stop-color='#23777b'/><stop offset='1' stop-color='#14474d'/></linearGradient>
<linearGradient id='g2' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#f29a72'/><stop offset='1' stop-color='#e0684b'/></linearGradient></defs>
<g transform='rotate(-28 110 110)'>
<path fill='none' stroke='#14474d' stroke-width='3' stroke-linecap='round' d='M46 104 C 34 92, 22 118, 8 104'><animate attributeName='d' dur='1.6s' repeatCount='indefinite' values='M46 104 C 34 92, 22 118, 8 104;M46 104 C 34 118, 22 92, 8 104;M46 104 C 34 92, 22 118, 8 104'/></path>
<path fill='none' stroke='#14474d' stroke-width='3' stroke-linecap='round' d='M46 118 C 34 130, 22 106, 8 118'><animate attributeName='d' dur='1.9s' repeatCount='indefinite' values='M46 118 C 34 130, 22 106, 8 118;M46 118 C 34 106, 22 130, 8 118;M46 118 C 34 130, 22 106, 8 118'/></path>
<g stroke='#14474d' stroke-width='2.4' stroke-linecap='round' opacity='.7'><path d='M70 82 v-10'/><path d='M96 80 v-12'/><path d='M124 80 v-12'/><path d='M150 82 v-10'/><path d='M70 140 v10'/><path d='M96 142 v12'/><path d='M124 142 v12'/><path d='M150 140 v10'/></g>
<rect x='44' y='82' width='132' height='58' rx='29' fill='url(#g1)' stroke='#ffffff' stroke-width='3' stroke-opacity='.85'/>
<rect x='56' y='88' width='104' height='14' rx='7' fill='#ffffff' opacity='.22'/>
<path d='M72 111 C 84 99, 92 123, 104 111 S 124 99, 136 111 S 150 121, 158 111' fill='none' stroke='#d8ecea' stroke-width='3' stroke-linecap='round' opacity='.9'/>
<circle cx='70' cy='124' r='3.2' fill='#d8ecea' opacity='.8'/><circle cx='128' cy='126' r='3.6' fill='#d8ecea' opacity='.8'/><circle cx='150' cy='98' r='2.8' fill='#d8ecea' opacity='.8'/>
</g>
<circle cx='182' cy='46' r='10' fill='url(#g2)'><animate attributeName='cy' dur='2.8s' repeatCount='indefinite' values='46;38;46'/></circle>
<circle cx='36' cy='176' r='7.5' fill='#4fb0ae'><animate attributeName='cy' dur='3.4s' repeatCount='indefinite' values='176;184;176'/></circle>
<circle cx='190' cy='170' r='5' fill='#8fbf9f'><animate attributeName='cy' dur='2.2s' repeatCount='indefinite' values='170;162;170'/></circle>
</svg>"""
BAC_SRC = "data:image/svg+xml;base64," + base64.b64encode(BACTERIA_SVG.encode("utf-8")).decode("ascii")


def loader_html(msg, sub="", compact=False):
    if compact:
        return clean(f'<div class="bacload" role="status" aria-live="polite"><img src="{BAC_SRC}" alt=""><div><b>{esc(msg)}</b><small>{esc(sub)}</small></div></div>')
    return clean(f"""<div class="bacsplash" role="status" aria-live="polite">
<div class="bacstage"><span class="ring"></span><span class="orbit"><i></i><i></i></span><img src="{BAC_SRC}" alt="Animasi bakteri"></div>
<div class="kick">DATA MINING · BIOINFORMATIKA</div><h1>Gut Microbiome Classifier</h1><p>{esc(sub)}</p>
<div class="bactrack"></div><div class="msg">{esc(msg)}</div></div>""")


@contextmanager
def busy(msg, sub="", compact=True):
    """Animasi bakteri hanya selama blok di dalamnya benar-benar berjalan (tanpa delay buatan)."""
    ph = st.empty()
    ph.markdown(loader_html(msg, sub, compact), unsafe_allow_html=True)
    try:
        yield
    finally:
        ph.empty()


# ======================================================================
# MODEL (impor identik dengan app.py awal)
# ======================================================================
@st.cache_resource(show_spinner=False)
def load_model():
    bundle = joblib.load(MODEL_FILE)
    model = bundle["model_rf"]
    feature_columns = bundle["feature_columns"]
    return model, feature_columns


def is_crohn(label):
    return "crohn" in str(label).lower()


def crohn_index(model):
    return next(i for i, c in enumerate(model.classes_) if is_crohn(c))


def norm_label(v):
    s = str(v).lower()
    if "crohn" in s:
        return "Crohn's Disease"
    if "health" in s:
        return "Healthy"
    return None


def tax_label(tid):
    t = int(tid)
    return TAXON_NAMES.get(t) or ("TaxID -1 (kode khusus GMrepo)" if t == -1 else f"TaxID {t}")


def short_label(tid):
    t = int(tid)
    return f"{TAXON_NAMES[t]} ({t})" if t in TAXON_NAMES else f"TaxID {t}"


@st.cache_resource(show_spinner=False)
def tree_cache(_model, ci):
    """Struktur pohon + peluang Crohn per node, untuk dekomposisi kontribusi per sampel."""
    out = []
    for est in _model.estimators_:
        t = est.tree_
        v = t.value[:, 0, :]
        p = (v / v.sum(axis=1, keepdims=True))[:, ci]
        out.append((t.children_left, t.children_right, t.feature, t.threshold, p))
    return out


def local_contrib(model, vec):
    """Kontribusi tiap fitur terhadap peluang Crohn's (rata-rata 300 pohon). bias + sum(kontribusi) = predict_proba."""
    ci = crohn_index(model)
    x = np.asarray(vec, dtype=np.float32).astype(np.float64)
    contrib = np.zeros(len(x))
    bias = 0.0
    trees = tree_cache(model, ci)
    for cl, cr, ft, th, p in trees:
        node = 0
        bias += p[0]
        while cl[node] != -1:
            f = ft[node]
            nxt = cl[node] if x[f] <= th[node] else cr[node]
            contrib[f] += p[nxt] - p[node]
            node = nxt
    n = len(trees)
    return contrib / n, bias / n


def tree_votes(model, vec):
    ci = crohn_index(model)
    x = np.asarray(vec, dtype=np.float32).reshape(1, -1)
    p = np.array([est.predict_proba(x)[0, ci] for est in model.estimators_])
    return int((p > 0.5).sum()), int((p < 0.5).sum()), len(p)


def predict_one(model, features, vec):
    """Prediksi satu vektor dengan model RF yang sama dengan inferensi utama."""
    ci = crohn_index(model)
    x = pd.DataFrame([vec], columns=features)
    return float(model.predict_proba(x)[0, ci]), model.predict(x)[0]


# ======================================================================
# PEMBACAAN & PENYEJAJARAN INPUT (logika preprocessing sama dengan app.py awal;
# hanya ditambah penghitung untuk laporan validasi)
# ======================================================================
def read_csv_safely(file):
    try:
        df = pd.read_csv(file)
        if df.shape[1] == 1:
            file.seek(0)
            df = pd.read_csv(file, sep=None, engine="python")
        return df, None
    except Exception as e:
        return None, f"File tidak dapat dibaca sebagai CSV ({e.__class__.__name__})."


def prepare_input(df, feature_columns):
    rep = {"errors": [], "warnings": [], "infos": [], "rows": [], "n_nan": 0, "n_neg": 0, "n_nonnum": 0}
    X_input = df.copy()
    labels = None
    for c in LABEL_CANDIDATES:
        if c in X_input.columns:
            labels = X_input[c].astype(str).copy()
            break
    id_col = next((c for c in ID_CANDIDATES if c in X_input.columns), None)
    ids = X_input[id_col].astype(str).tolist() if id_col else [f"Sample {i+1}" for i in range(len(X_input))]
    if labels is not None:
        rep["infos"].append("Kolom Label ditemukan. Tidak dipakai sebagai fitur, hanya untuk membandingkan hasil.")
    if id_col:
        rep["infos"].append(f"Kolom {id_col} dipakai sebagai ID sampel.")

    X_input = X_input.drop(columns=NON_FEATURE_COLS, errors="ignore")
    X_input.columns = X_input.columns.astype(str)

    feature_columns_str = [str(col) for col in feature_columns]
    present = set(X_input.columns)
    missing_features = [c for c in feature_columns_str if c not in present]
    extra = [c for c in X_input.columns if c not in set(feature_columns_str) and c != id_col]
    n_match = len(feature_columns_str) - len(missing_features)
    coverage = n_match / len(feature_columns_str)
    n_feat_cols = X_input.shape[1] - (1 if (id_col and id_col in X_input.columns) else 0)
    rep.update(n_rows=len(X_input), n_cols=X_input.shape[1], n_feat_cols=n_feat_cols, n_match=n_match,
               n_missing=len(missing_features), n_extra=len(extra), coverage=coverage, n_total=len(feature_columns_str))

    if len(X_input) == 0:
        rep["errors"].append("File tidak berisi baris sampel.")
        return None, ids, labels, rep
    if coverage < 0.10:
        looks_taxid = np.mean([bool(re.fullmatch(r"-?\d+", c)) for c in X_input.columns]) if len(X_input.columns) else 0
        hint = ("Kolom file tampak berupa nama, sedangkan model memakai NCBI TaxID sebagai nama kolom (mis. 68, 75, 1263)."
                if looks_taxid < 0.5 else "Periksa apakah baris = sampel dan kolom = TaxID genus.")
        rep["errors"].append(f"Hanya {n_match} dari {len(feature_columns_str)} fitur model yang cocok dengan kolom file. {hint}")
        return None, ids, labels, rep

    for col in missing_features:
        X_input[col] = 0
    X_input = X_input[feature_columns_str]
    X_input.columns = feature_columns
    coerced = X_input.apply(pd.to_numeric, errors="coerce")
    rep["n_nonnum"] = int((coerced.isna() & X_input.notna()).sum().sum())
    try:
        X_input = X_input.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError):
        rep["errors"].append(f"CSV mengandung {rep['n_nonnum']} nilai abundance non-numerik. Periksa kembali berkas yang diunggah.")
        return None, ids, labels, rep

    n_nan = int(X_input.isna().sum().sum())
    rep["n_nan"] = n_nan
    if n_nan:
        X_input = X_input.fillna(0)
        rep["warnings"].append(f"{n_nan} nilai kosong (NaN) dianggap 0, sama seperti saat pelatihan.")
    n_neg = int((X_input < 0).sum().sum())
    rep["n_neg"] = n_neg
    if n_neg:
        rep["errors"].append(f"Ditemukan {n_neg} nilai negatif. Relative abundance harus bernilai 0 atau lebih.")
        return None, ids, labels, rep

    if (X_input.max(axis=1) < 1.5).all():
        rep["warnings"].append("Semua nilai kurang dari 1,5. Model dilatih pada skala persen (0-100). Jika data berupa proporsi 0-1, "
                               "kalikan 100 sebelum diunggah. Aplikasi tidak mengubah skala otomatis.")
    if coverage < 0.70:
        rep["warnings"].append(f"Cakupan fitur hanya {coverage:.0%}. TaxID yang tidak ada diisi 0 sehingga hasil kurang andal.")
    if extra:
        rep["infos"].append(f"{len(extra)} kolom di luar fitur model diabaikan.")
    if len(set(ids)) < len(ids):
        rep["warnings"].append("Ada ID sampel ganda; ditambah akhiran agar unik.")
        seen = {}
        new = []
        for i in ids:
            seen[i] = seen.get(i, 0) + 1
            new.append(i if seen[i] == 1 else f"{i} ({seen[i]})")
        ids = new
    tot = X_input.sum(axis=1)
    for i, t in zip(ids, tot):
        if t > 100.5:
            rep["rows"].append(("warn", f"{i}: total {fmt(t,1)}% melebihi 100%."))
        elif t < 20:
            rep["rows"].append(("warn", f"{i}: total {fmt(t,1)}% sangat rendah, tidak biasa."))
    return X_input, ids, labels, rep


def template_csv(features):
    cols = ["Sample_ID"] + [str(c) for c in features]
    return pd.DataFrame([["Sampel_001"] + [0.0] * len(features)], columns=cols).to_csv(index=False).encode("utf-8")


def run_classification(model, X_input, ids):
    predictions = model.predict(X_input)
    probabilities = model.predict_proba(X_input)
    probability_df = pd.DataFrame(probabilities, columns=model.classes_)
    probability_df.insert(0, "Sample", ids)
    results = pd.DataFrame({"Sample": ids, "Prediction": predictions,
                            "Confidence (%)": (probabilities.max(axis=1) * 100).round(2)})
    return results, probability_df


def conf_level(p):
    return "Tinggi" if p >= CONF_HIGH else ("Sedang" if p >= CONF_MID else "Rendah / ambigu")


# ======================================================================
# STATE
# ======================================================================
def go(page):
    st.session_state.page = page


def init_state():
    for k, v in {"page": "beranda", "up_ver": 0, "wi_ver": 0, "pending": None, "results": None, "active": None,
                 "vrep": None, "vname": None, "vprev": None, "last_sig": None, "batch_sel_last": ()}.items():
        st.session_state.setdefault(k, v)


def clear_all():
    """Hapus berkas, hasil prediksi, dan simulasi (tombol 'Hapus file & mulai ulang')."""
    for k in ("pending", "results", "active", "vrep", "vname", "vprev", "last_sig"):
        st.session_state[k] = None
    st.session_state.batch_sel_last = ()
    st.session_state.up_ver += 1
    st.session_state.wi_ver += 1


def set_active(i):
    st.session_state.active = int(i)
    st.session_state.wi_ver += 1


def build_meta(model, X, ids, src, labels):
    res, prob = run_classification(model, X, ids)
    crohn_name = model.classes_[crohn_index(model)]
    others = [c for c in model.classes_ if c != crohn_name]
    p = prob[crohn_name].to_numpy()
    ph = prob[others[0]].to_numpy() if len(others) == 1 else 1 - p
    return pd.DataFrame({"ID": ids, "Sumber": src, "Label": labels, "Prediksi": res["Prediction"].to_numpy(),
                         "P(Crohn)": p, "P(Healthy)": ph, "Keyakinan": np.maximum(p, 1 - p)})


def ingest_upload(up, features):
    """Baca + validasi berkas. TIDAK menjalankan prediksi. Berkas valid menjadi 'pending' dan hasil lama dihapus."""
    sig = st.session_state.last_sig
    df, err = read_csv_safely(up)
    if err:
        rep, X, ids, labels = {"errors": [err], "warnings": [], "infos": [], "rows": []}, None, None, None
        st.session_state.vprev = None
    else:
        X, ids, labels, rep = prepare_input(df, features)
        st.session_state.vprev = df.head(5)
    st.session_state.vrep, st.session_state.vname = rep, up.name
    if X is None:
        st.session_state.pending = None
        if st.session_state.results is not None:
            rep["infos"].append(f"Berkas ini tidak dipakai. Hasil prediksi sebelumnya ({st.session_state.results['fname']}) masih tersimpan.")
        return False
    X = X.reset_index(drop=True)
    labs = [norm_label(v) for v in labels] if labels is not None else [None] * len(X)
    st.session_state.pending = {"X": X, "ids": ids, "labels": labs, "fname": up.name, "sig": sig}
    st.session_state.results = None          # hasil file lama tidak boleh dipakai untuk file baru
    st.session_state.active = None
    st.session_state.batch_sel_last = ()
    st.session_state.wi_ver += 1
    return True


def run_prediction(model, pend):
    """Inferensi Random Forest (pipeline sama dengan app.py awal) dan simpan hasil."""
    meta = build_meta(model, pend["X"], pend["ids"], pend["fname"], pend["labels"])
    st.session_state.results = {"X": pend["X"], "meta": meta, "fname": pend["fname"], "sig": pend["sig"]}
    st.session_state.active = 0
    st.session_state.batch_sel_last = ()
    st.session_state.wi_ver += 1


# ======================================================================
# KOMPONEN UI
# ======================================================================
def glass(key):
    return st.container(key=f"glass_{key}")


def bgfx(page):
    extra = ""
    if page == "beranda":
        extra = '<i class="blob b1"></i><i class="blob b2"></i><i class="blob b3"></i>'
    elif page == "hasil":
        extra = '<div class="wave w1"></div><div class="wave w2"></div>'
    st.markdown(f"<style>.stApp{{background:{BG[PAGE_BG[page]]}!important}}</style><div class='bgfx'>{extra}</div>", unsafe_allow_html=True)


def topbar():
    with st.container(key="topbar"):
        c1, c2 = st.columns([2.6, 6.4], vertical_alignment="center")
        c1.markdown('<div class="brand"><span class="mark"></span><div><strong>Gut Microbiome Classifier</strong>'
                    "<small>Crohn's disease vs healthy</small></div></div>", unsafe_allow_html=True)
        with c2:
            with st.container(key="navrow"):
                cols = st.columns(len(PAGES))
                for col, (k, label) in zip(cols, PAGES):
                    col.button(label, key=f"nav_{k}", on_click=go, args=(k,),
                               type="primary" if st.session_state.page == k else "secondary", **S_BTN)


def stepper(on, items=None):
    items = items or ["Upload CSV", "Pemeriksaan data", "Prediksi Random Forest", "Hasil prediksi"]
    li = "".join(f'<li class="{"done" if i + 1 < on else ("on" if i + 1 == on else "")}"><b>{i+1}</b>{esc(t)}</li>' for i, t in enumerate(items))
    html(f'<ol class="stepper">{li}</ol>')


def kpi(k, v, hi=False):
    return f'<div class="kpi {"hi" if hi else ""}"><small>{k}</small><b>{v}</b></div>'


def style(ch):
    ch = ch.configure(background="transparent").configure_view(strokeWidth=0)
    ch = ch.configure_axis(labelColor=C["slate"], titleColor=C["slate"], gridColor="rgba(20,71,77,.10)", domainColor="rgba(20,71,77,.2)",
                           tickColor="rgba(20,71,77,.2)", labelFont="Inter", titleFont="Inter", titleFontWeight=500)
    return ch.configure_legend(labelColor=C["slate"], titleColor=C["slate"], labelFont="Inter", orient="bottom", title=None)


@st.cache_data(show_spinner=False)
def _chart_png(spec_json):
    import vl_convert as vlc          # opsional: pip install vl-convert-python
    return vlc.vegalite_to_png(spec_json, scale=2)


def chart_download(chart, fname, key, data=None):
    """Unduh grafik: PNG bila vl-convert-python terpasang; jika tidak, unduh data grafik (CSV)."""
    try:
        png = _chart_png(chart.to_json())
        st.download_button("Unduh grafik (PNG)", png, f"{fname}.png", "image/png", key=key)
    except Exception:
        if data is not None:
            st.download_button("Unduh data grafik (CSV)", data.to_csv(index=False).encode("utf-8-sig"), f"{fname}.csv", "text/csv", key=key)


def near_equal(c, h):
    return abs(c - h) / max(c, h, 1e-9) < 0.10


DIR_UP, DIR_DOWN, DIR_SAME, DIR_NA = "Lebih tinggi di Crohn's", "Lebih rendah di Crohn's", "Hampir sama", "Belum diketahui"


def dir_label(tid):
    """Arah dari PERBANDINGAN RATA-RATA ABUNDANCE dataset (bukan dari importance)."""
    t = int(tid)
    if t not in MEAN_AB:
        return DIR_NA
    c, h = MEAN_AB[t]
    if near_equal(c, h):
        return DIR_SAME
    return DIR_UP if c > h else DIR_DOWN


CRITERIA = [
    ("Format berkas", "CSV (koma). Maksimal 20 MB. Baris pertama adalah nama kolom."),
    ("Satu baris = satu sampel", "Setiap baris berisi profil kelimpahan satu sampel feses."),
    ("Nama kolom = NCBI TaxID genus", "Kolom fitur bernama angka TaxID, misalnya 68, 75, 1263, 216851, dan -1. Bukan nama genus."),
    ("Nilai = relative abundance dalam persen", "Skala 0-100 seperti data pelatihan (GMrepo). Nilai proporsi 0-1 harus dikalikan 100 dahulu."),
    ("TaxID yang tidak ada", "Boleh tidak lengkap; kolom hilang diisi 0. Cakupan di bawah 70% diberi peringatan, di bawah 10% ditolak."),
    ("Kolom tambahan (opsional)", "Kolom ID (mis. accession_id, sample_id) menjadi nama sampel. Kolom Label tidak dipakai sebagai fitur."),
    ("Tanpa teks atau nilai negatif", "Sel fitur harus numerik dan tidak negatif. Sel kosong dianggap 0."),
]


GUT_HTML = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;height:100%;background:transparent;font-family:Inter,system-ui,sans-serif;overflow:hidden}
#box{position:absolute;inset:0;cursor:grab;touch-action:none;outline:none}#box:active{cursor:grabbing}
canvas{display:block;width:100%;height:100%}
#b{position:absolute;right:8px;top:6px;z-index:2;border:0;border-radius:10px;padding:7px 13px;font:600 13px Inter,sans-serif;color:#14474d;background:rgba(255,255,255,.8);box-shadow:inset 0 0 0 1px rgba(20,71,77,.14);cursor:pointer}
.fb{height:100%;display:grid;place-items:center;color:#14474d;font-size:14px;text-align:center;padding:20px}
</style></head><body><button id="b">Jeda gerak</button><div id="box" tabindex="0" role="img" aria-label="Model usus 3D"></div>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.min.js"></script>
<script>
(()=>{const box=document.getElementById('box');const T=window.THREE;
const fb=()=>{box.innerHTML='<div class="fb">Tampilan 3D belum bisa dimuat di sini. Coba muat ulang halaman.</div>'};
if(!T){fb();return}let renderer;try{renderer=new T.WebGLRenderer({antialias:true,alpha:true})}catch(e){fb();return}
renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2));renderer.setClearColor(0x000000,0);box.appendChild(renderer.domElement);const dom=renderer.domElement;
const scene=new T.Scene();const camera=new T.PerspectiveCamera(34,1,.1,200);
scene.add(new T.HemisphereLight(0xe9fff9,0x1b4a52,.75));const key=new T.DirectionalLight(0xffffff,.95);key.position.set(6,9,10);scene.add(key);
const rim=new T.DirectionalLight(0x9fe8dc,.55);rim.position.set(-9,-4,-6);scene.add(rim);
const raw=[[-8.2,1.4,.6],[-5.4,3.1,-1.2],[-2.6,-1.4,1.6],[.2,1.9,-.6],[2.9,-2.1,1],[5.6,1.4,-1.6],[7.8,-.6,.4],[6.2,-3,2.4],[3.1,-2.6,-.4],[.1,-.4,-2.4],[-3,2.6,-1.6],[-6,-.8,1.2]];
const mean=raw.reduce((a,p)=>[a[0]+p[0]/raw.length,a[1]+p[1]/raw.length,a[2]+p[2]/raw.length],[0,0,0]);
const curve=new T.CatmullRomCurve3(raw.map(p=>new T.Vector3(p[0]-mean[0],p[1]-mean[1],p[2]-mean[2])));
const RINGS=220,SIDES=20,RADIUS=1;const geo=new T.TubeGeometry(curve,RINGS,RADIUS,SIDES,false);const pos=geo.attributes.position;const base=Float32Array.from(pos.array);
const centers=[];for(let k=0;k<=RINGS;k++)centers.push(curve.getPointAt(k/RINGS));const offs=new Float32Array(base.length);
for(let k=0;k<=RINGS;k++){const c=centers[k];for(let j=0;j<=SIDES;j++){const i=3*(k*(SIDES+1)+j);offs[i]=base[i]-c.x;offs[i+1]=base[i+1]-c.y;offs[i+2]=base[i+2]-c.z}}
const mat=new T.MeshPhysicalMaterial({color:0x5CC0B1,roughness:.42,metalness:0,clearcoat:.55,clearcoatRoughness:.28,transparent:true,opacity:.84,side:T.DoubleSide});
const group=new T.Group();scene.add(group);group.add(new T.Mesh(geo,mat));
const capGeo=new T.SphereGeometry(RADIUS,24,16);[centers[0],centers[RINGS]].forEach(c=>{const cap=new T.Mesh(capGeo,mat);cap.position.copy(c);group.add(cap)});
const bacGeo=new T.SphereGeometry(.2,12,10);const bacCols=[0xE0557A,0xFFFFFF,0x0B2E33,0xE0557A,0xFFB38A,0x0B2E33];const bacs=[];
for(let i=0;i<26;i++){const m=new T.Mesh(bacGeo,new T.MeshStandardMaterial({color:bacCols[i%bacCols.length],roughness:.5}));if(i%3!==0)m.scale.set(1.9,1,1);group.add(m);
const off=new T.Vector3(Math.random()-.5,Math.random()-.5,Math.random()-.5).normalize().multiplyScalar(.25+Math.random()*.45);bacs.push({m,t:Math.random(),speed:.00018+Math.random()*.00016,off})}
function fit(){const w=box.clientWidth||800,h=box.clientHeight||380;renderer.setSize(w,h,false);camera.aspect=w/h;camera.position.z=camera.aspect<1.4?27:20;camera.updateProjectionMatrix()}
fit();if(window.ResizeObserver)new ResizeObserver(fit).observe(box);else addEventListener('resize',fit);
let rotY=.6,rotX=.22,vel=0,dragging=false,lastX=0,lastY=0,paused=matchMedia('(prefers-reduced-motion: reduce)').matches,time=0,last=performance.now();
const btn=document.getElementById('b');const sync=()=>{btn.textContent=paused?'Lanjutkan gerak':'Jeda gerak'};sync();btn.onclick=()=>{paused=!paused;sync()};
dom.addEventListener('pointerdown',e=>{dragging=true;lastX=e.clientX;lastY=e.clientY;vel=0;dom.setPointerCapture(e.pointerId)});
dom.addEventListener('pointermove',e=>{if(!dragging)return;const dx=(e.clientX-lastX)*.0085,dy=(e.clientY-lastY)*.007;rotY+=dx;vel=dx;rotX=Math.max(-1.15,Math.min(1.15,rotX+dy));lastX=e.clientX;lastY=e.clientY});
const end=()=>{dragging=false};dom.addEventListener('pointerup',end);dom.addEventListener('pointercancel',end);
box.addEventListener('keydown',e=>{if(e.key==='ArrowLeft'){rotY-=.18;e.preventDefault()}if(e.key==='ArrowRight'){rotY+=.18;e.preventDefault()}if(e.key==='ArrowUp'){rotX=Math.max(-1.15,rotX-.12);e.preventDefault()}if(e.key==='ArrowDown'){rotX=Math.min(1.15,rotX+.12);e.preventDefault()}});
const tmp=new T.Vector3();function wave(t){for(let k=0;k<=RINGS;k++){const s=1+.085*Math.sin(k*.11-t*1.5)+.035*Math.sin(k*.27-t*2.6);const c=centers[k];
for(let j=0;j<=SIDES;j++){const i=3*(k*(SIDES+1)+j);pos.array[i]=c.x+offs[i]*s;pos.array[i+1]=c.y+offs[i+1]*s;pos.array[i+2]=c.z+offs[i+2]*s}}pos.needsUpdate=true;geo.computeVertexNormals()}
function frame(now){const dt=Math.min(64,now-last);last=now;if(!dragging){rotY+=vel;vel*=.93;if(!paused)rotY+=.0025}
if(!paused){time+=dt*.001;wave(time);for(const b of bacs){b.t=(b.t+b.speed*dt)%1;tmp.copy(curve.getPointAt(b.t)).add(b.off);b.m.position.copy(tmp)}}
group.rotation.set(rotX,rotY,0);renderer.render(scene,camera);requestAnimationFrame(frame)}
for(const b of bacs)b.m.position.copy(curve.getPointAt(b.t)).add(b.off);wave(0);requestAnimationFrame(frame)})();
</script></body></html>"""

# ======================================================================
# LOADING SCREEN (terhubung ke inisialisasi nyata: muat model + cache pohon)
# ======================================================================
def splash_screen():
    ph = st.empty()
    ph.markdown(loader_html("Memuat model Random Forest…", "Menyiapkan analisis mikrobioma..."), unsafe_allow_html=True)
    try:
        model, _features = load_model()
    except FileNotFoundError:
        ph.empty()
        st.error(f"Berkas model **{MODEL_FILE.name}** tidak ditemukan. Letakkan di folder yang sama dengan app.py.")
        st.stop()
    except Exception as e:
        ph.empty()
        st.error(f"Model gagal dimuat: {e}")
        st.stop()
    ph.markdown(loader_html("Menyiapkan penjelasan genus…", "Menyiapkan analisis mikrobioma..."), unsafe_allow_html=True)
    tree_cache(model, crohn_index(model))
    ph.empty()
    st.session_state.booted = True
    st.rerun()


# ======================================================================
# HALAMAN: BERANDA
# ======================================================================
def page_home(model, features):
    # 1. Hero
    html("""<div class="glass hero">
<p class="eyebrow">Riset data mining · gut microbiome</p>
<h1>Gut Microbiome Classifier: membaca pola mikrobioma pada <em>Crohn's disease</em></h1>
<p class="sub">Aplikasi eksplorasi mikrobioma usus untuk mempelajari pola kelimpahan bakteri yang berkaitan dengan Crohn's Disease dan kondisi Healthy menggunakan machine learning.</p>
<div class="statrow">
<div class="stat"><b>120</b><small>Sampel dataset</small></div><div class="stat"><b>96 : 24</b><small>Crohn's : Healthy</small></div>
<div class="stat"><b>262</b><small>Fitur genus (TaxID)</small></div><div class="stat"><b>0,959</b><small>ROC-AUC (5-fold CV)</small></div></div>
<p class="fine"><strong>Catatan:</strong> semua angka pada aplikasi ini berasal dari model dan notebook proyek (data nyata GMrepo v3).
Ini alat eksplorasi akademik, bukan alat diagnosis klinis.</p></div>""")

    # 2 & 3. Apa itu Crohn's / Gut microbiome
    html('<h2 class="sec-title">Mengenal dua istilah kunci</h2>')
    html("""<div class="interp">
<div class="glass"><span class="num">1</span><h4>Apa itu Crohn's Disease?</h4>
<p>Crohn's Disease adalah penyakit peradangan kronis pada saluran pencernaan dan termasuk <em>inflammatory bowel disease</em> (IBD).
Peradangannya dapat memengaruhi berbagai bagian saluran pencernaan, bukan hanya satu tempat. Penyebabnya kompleks dan melibatkan banyak faktor, jadi tidak bisa dijelaskan oleh satu hal saja.</p></div>
<div class="glass"><span class="num">2</span><h4>Apa itu Gut Microbiome?</h4>
<p>Gut microbiome adalah komunitas mikroorganisme yang hidup di saluran pencernaan, terutama usus, termasuk berbagai jenis bakteri.
Komposisi dan kelimpahan relatifnya bisa berbeda antarindividu dan antarkondisi kesehatan. Pada penelitian ini, kelimpahan relatif <b>genus</b> bakteri dipakai sebagai input machine learning.</p></div></div>""")
    with glass("gut"):
        html('<p class="eyebrow">Ilustrasi</p><h3 style="font-size:20px;font-weight:800;margin:0">Usus dari dekat, bisa diputar</h3>')
        embed_html(GUT_HTML, 380)
        st.caption("Seret untuk memutar 360°. Titik-titik melambangkan bakteri. Ilustrasi, bukan anatomi nyata. Memerlukan koneksi internet.")

    # 4. Cara kerja
    html('<h2 class="sec-title">Bagaimana aplikasi ini bekerja?</h2>')
    steps = [("01", "Unggah data", "Anda mengunggah data kelimpahan relatif genus bakteri dalam format CSV."),
             ("02", "Pemeriksaan data", "Aplikasi memeriksa struktur dan kelengkapan data sebelum apa pun dihitung."),
             ("03", "Random Forest belajar pola", "Random Forest (300 pohon) membandingkan profil mikrobioma yang dimasukkan dengan pola yang dipelajarinya."),
             ("04", "Hasil dan interpretasi", "Aplikasi menampilkan hasil klasifikasi, probabilitas model, dan interpretasi genus yang berpengaruh.")]
    html('<div class="pipeline p4">' + "".join(f'<div class="glass step"><span class="n">{n}</span><h4>{t}</h4><p>{d}</p></div>' for n, t, d in steps) + "</div>")

    # 5. Tujuan + interpretasi
    html("""<div class="glass intro"><p class="eyebrow">Tujuan aplikasi</p>
<h2 class="intro-h">Apa yang bisa dilakukan aplikasi ini?</h2>
<p class="lead">Aplikasi ini dapat memprediksi status sampel sebagai <b>Healthy</b> atau <b>terindikasi pola Crohn's Disease</b> berdasarkan kelimpahan relatif genus gut microbiome menggunakan model Random Forest.</p>
<p class="muted" style="margin-top:10px">Kata “terindikasi” berarti model menemukan pola yang mirip dengan pola Crohn's Disease pada data latihnya. Itu indikasi dari pola yang dipelajari model, bukan diagnosis medis.</p>
<p class="fine"><strong>Disclaimer:</strong> Aplikasi ini merupakan alat eksplorasi akademik dan tidak digunakan untuk diagnosis atau pengambilan keputusan medis.</p></div>""")
    st.write("")
    c = st.columns([1.4, 4])
    with c[0]:
        with st.container(key="warmbtn_home"):
            st.button("Cek Sampel Sekarang →", key="cta_home", on_click=go, args=("cek",), type="primary", **S_BTN)


# ======================================================================
# HALAMAN: CEK SAMPEL
# ======================================================================
def vstatus_kind(rep):
    if rep["errors"]:
        return "err"
    if rep["warnings"] or rep["rows"] or rep.get("n_missing", 0) > 0 or rep.get("n_nonnum", 0):
        return "warn"
    return "ok"


def validation_html(rep, fname):
    """Kartu ringkasan + daftar temuan validasi (bahasa awam). Tidak menampilkan 'berhasil' bila ada galat."""
    kind = vstatus_kind(rep)
    head = {"ok": ("Siap diproses", "File berhasil dibaca dan lolos pemeriksaan."),
            "warn": ("Dapat diproses dengan catatan", "File dapat diproses, tetapi baca peringatan di bawah sebelum menjalankan prediksi."),
            "err": ("Perlu diperbaiki", "File belum dapat diproses. Perbaiki masalah di bawah, lalu unggah ulang.")}[kind]
    out = f'<div class="vstatus {kind}"><strong>{head[0]}</strong><span class="muted">{esc(fname)} · {head[1]}</span></div>'
    if "n_rows" in rep:
        total = rep.get("n_total", rep["n_match"] + rep["n_missing"])
        cards = [("Sampel", fmt(rep["n_rows"], 0)), ("Kolom fitur terdeteksi", fmt(rep["n_feat_cols"], 0)),
                 ("Fitur cocok model", f'{rep["n_match"]}/{total}'), ("Kecocokan fitur", pct(rep["coverage"])),
                 ("Fitur tidak ditemukan", fmt(rep["n_missing"], 0)), ("Kolom tambahan diabaikan", fmt(rep["n_extra"], 0)),
                 ("Nilai kosong (NaN)", fmt(rep["n_nan"], 0)), ("Negatif / non-numerik", f'{rep["n_neg"]} / {rep["n_nonnum"]}')]
        out += '<div class="statrow">' + "".join(f'<div class="stat"><b style="font-size:22px">{v}</b><small>{k}</small></div>' for k, v in cards) + "</div>"
    lines = []
    if "n_rows" in rep and not rep["errors"]:
        total = rep.get("n_total", rep["n_match"] + rep["n_missing"])
        lines += [("ok", "File berhasil dibaca."), ("ok", f'{rep["n_rows"]} sampel ditemukan.'),
                  ("ok" if rep["n_missing"] == 0 else "warn", f'{rep["n_match"]} dari {total} fitur model cocok dengan file yang diunggah.')]
        if rep["n_missing"]:
            lines.append(("warn", "Sebagian fitur tidak ditemukan dan akan diisi 0 sesuai mekanisme preprocessing aplikasi. Hasil perlu diinterpretasikan dengan hati-hati."))
    lines = [("err", m) for m in rep["errors"]] + lines + [("warn", m) for m in rep["warnings"]] + \
            [("warn", m) for _, m in rep["rows"][:30]] + [("ok", m) for m in rep["infos"]]
    lab = {"ok": "OK", "warn": "Peringatan", "err": "Galat"}
    out += '<div style="margin-top:14px">' + "".join(f'<div class="vrow {t}"><i>{lab[t]}</i><span>{esc(m)}</span></div>' for t, m in lines) + "</div>"
    if len(rep["rows"]) > 30:
        out += f'<div class="muted">… dan {len(rep["rows"]) - 30} peringatan total sampel lainnya.</div>'
    return out


def page_check(model, features):
    pend, res = st.session_state.pending, st.session_state.results
    done = bool(res and pend and res["sig"] == pend["sig"])
    on = 4 if done else (3 if pend else (2 if st.session_state.vrep else 1))
    stepper(on)
    with glass("intro"):
        html("<h3>Cek sampel Anda</h3>")
        html('<p class="lead" style="font-size:15.5px">Pada tahap ini, Anda dapat mengunggah profil kelimpahan relatif genus bakteri dalam format CSV. '
             "Aplikasi akan memeriksa data terlebih dahulu sebelum menjalankan Random Forest.</p>")
        html('<p class="muted"><b>Upload CSV</b> → <b>Pemeriksaan Data</b> → <b>Prediksi Random Forest</b> → <b>Hasil Prediksi</b></p>')
    st.write("")
    left, right = st.columns([1, 1.5], gap="medium")

    with left:
        with glass("criteria"):
            html("<h3>Persyaratan file CSV</h3>")
            html("".join(f'<div class="crit"><div class="n">{i+1:02d}</div><div><b>{t}</b><span>{d}</span></div></div>' for i, (t, d) in enumerate(CRITERIA)))
            st.write("")
            st.download_button("Download Template CSV", template_csv(features), "template_input_microbiome.csv", "text/csv", key="dl_tpl", **S_BTN)
            st.caption("Template berisi kolom Sample_ID dan seluruh TaxID yang dikenali model, dalam urutan fitur model.")
            with st.expander(f"Daftar {len(features)} TaxID yang dikenali model"):
                q = st.text_input("Cari TaxID atau genus", key="feat_q", placeholder="mis. 216851 atau Faecalibacterium")
                t = pd.DataFrame({"TaxID": [str(f) for f in features], "Genus (bila diketahui)": [TAXON_NAMES.get(int(f), "-") for f in features]})
                if q:
                    t = t[t.apply(lambda r: q.lower() in f"{r['TaxID']} {r['Genus (bila diketahui)']}".lower(), axis=1)]
                st.dataframe(t, hide_index=True, height=220, **S_DF)

    with right:
        with glass("upload"):
            html("<h3>1. Unggah file CSV</h3>")
            up = st.file_uploader("Seret file CSV ke sini atau pilih dari perangkat", type=["csv"], key=f"uploader_{st.session_state.up_ver}")
            if up is not None:
                sig = (up.name, up.size, st.session_state.up_ver)
                if st.session_state.last_sig != sig:
                    st.session_state.last_sig = sig
                    with busy("Membaca dan memeriksa berkas CSV…", "Memeriksa kolom, nilai, dan kecocokan fitur"):
                        ok = ingest_upload(up, features)
                    if ok:
                        pend = st.session_state.pending
                        res = st.session_state.results
                    else:
                        pend = None
            if pend is not None:
                html(f'<div class="upstate"><strong>{esc(pend["fname"])}</strong>: {len(pend["X"])} sampel siap diperiksa. '
                     "Berkas tetap tersimpan saat Anda berpindah halaman.</div>")
                st.write("")
                st.button("Hapus file & mulai ulang", key="btn_clear", on_click=clear_all, **S_BTN)
            elif res is not None:
                html(f'<div class="upstate">Hasil prediksi dari <strong>{esc(res["fname"])}</strong> masih tersimpan. Unggah file baru untuk menggantinya.</div>')

        rep = st.session_state.vrep
        with glass("check"):
            html("<h3>2. Pemeriksaan data</h3>")
            if rep is None:
                html('<div class="emptybox"><b>Belum ada file diunggah.</b><p class="muted" style="margin:.4rem 0 0">Hasil pemeriksaan akan tampil di sini. Prediksi tidak dijalankan otomatis.</p></div>')
            else:
                html(validation_html(rep, st.session_state.vname))
                prev = st.session_state.vprev
                if prev is not None:
                    with st.expander("Preview data (5 baris pertama)"):
                        st.dataframe(prev, hide_index=True, height=215, **S_DF)

        with glass("run"):
            html("<h3>3. Jalankan prediksi</h3>")
            if pend is None:
                html('<p class="muted">Tombol prediksi aktif setelah ada file yang lolos pemeriksaan.</p>')
                st.button("Jalankan Prediksi Random Forest", key="btn_run_off", type="primary", disabled=True, **S_BTN)
            else:
                if not done:
                    if vstatus_kind(rep) == "warn":
                        html('<p class="warnline">Ada catatan pada data Anda (lihat pemeriksaan di atas). Prediksi tetap dapat dijalankan, tetapi hasil perlu dibaca hati-hati.</p>')
                    with st.container(key="warmbtn_run"):
                        clicked = st.button("Jalankan Prediksi Random Forest", key="btn_run", type="primary", **S_BTN)
                    if clicked:
                        with busy("Model sedang menganalisis profil mikrobioma…", "Random Forest menghitung klasifikasi dan probabilitas"):
                            try:
                                run_prediction(model, pend)
                            except Exception as e:
                                st.session_state.results = None
                                st.error(f"Prediksi gagal dijalankan: {e.__class__.__name__}. Periksa kembali file Anda.")
                        res = st.session_state.results
                        done = bool(res and res["sig"] == pend["sig"])
                if done:
                    html(f'<div class="vstatus ok"><strong>Prediksi berhasil</strong><span class="muted">{len(res["meta"])} sampel dari {esc(res["fname"])} sudah diklasifikasikan oleh Random Forest.</span></div>')
                    with st.container(key="warmbtn_go"):
                        st.button("Lihat Hasil Prediksi →", key="btn_see", on_click=go, args=("hasil",), type="primary", **S_BTN)


# ======================================================================
# HALAMAN: HASIL PREDIKSI
# ======================================================================
def cm_html(m):
    (a, b), (c_, d) = m
    tot = a + b + c_ + d

    def cell(v, ok):
        return f'<div class="cell" style="background:rgba({"47,158,110" if ok else "224,104,75"},{0.15 + 0.55 * v / tot:.2f})">{v}<small>{"benar" if ok else "salah"}</small></div>'
    return (f'<div class="cm"><span></span><span class="h">Prediksi CD</span><span class="h">Prediksi H</span>'
            f'<span class="h" style="text-align:right">Asli CD</span>{cell(a, True)}{cell(b, False)}'
            f'<span class="h" style="text-align:right">Asli H</span>{cell(c_, False)}{cell(d, True)}</div>')


def summary_text(sid, src, label, p, pred, votes):
    return "\n".join([
        "Ringkasan: Klasifikasi Crohn's Disease berdasarkan profil genus (Random Forest, 262 fitur NCBI TaxID)",
        f"Sampel: {sid} (sumber: {src}) · label asli: {label or 'Tanpa label'}",
        f"Prediksi: {pred} (peluang Crohn's {pct(p)}; suara pohon: {votes[0]} Crohn's / {votes[1]} Healthy dari {votes[2]})",
        f"Evaluasi 5-fold CV (data latih): balanced acc {fmt(RF_CV['Balanced accuracy'][0], 3)}, F1 macro {fmt(RF_CV['F1 macro'][0], 3)}, ROC-AUC {fmt(RF_CV['ROC-AUC'][0], 3)}.",
        f"Evaluasi test set (24 sampel): accuracy {fmt(RF_TEST['Accuracy'], 3)}, balanced acc {fmt(RF_TEST['Bal. accuracy'], 3)}, F1 macro {fmt(RF_TEST['F1 macro'], 3)}, ROC-AUC {fmt(RF_TEST['ROC-AUC'], 3)}.",
        "Catatan: alat eksplorasi akademik, bukan diagnosis klinis; tidak membuktikan kausalitas."])


def contrib_df(contrib, features, n):
    d = pd.DataFrame({"tid": [int(f) for f in features], "v": contrib})
    d = d.reindex(d["v"].abs().sort_values(ascending=False).index).head(n).copy()
    d["Genus"] = d["tid"].map(short_label)
    d["Arah"] = np.where(d["v"] >= 0, "Mendorong Crohn's", "Mendorong Healthy")
    return d


def contrib_chart(d):
    ch = alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("v:Q", title="Kontribusi pada peluang Crohn's"),
        y=alt.Y("Genus:N", sort=alt.SortField("v", order="descending"), title=None, axis=alt.Axis(labelLimit=240)),
        color=alt.Color("Arah:N", scale=alt.Scale(domain=["Mendorong Crohn's", "Mendorong Healthy"], range=[C["coral"], C["teal400"]])),
        tooltip=["Genus", "Arah", alt.Tooltip("v:Q", format="+.4f", title="Kontribusi")]).properties(height=max(200, 26 * len(d)))
    return style(ch)


def majority_sentence(n_c, n):
    n_h = n - n_c
    if n_c == n:
        return f"Seluruh sampel ({n}) diklasifikasikan oleh model sebagai Crohn's Disease."
    if n_h == n:
        return f"Seluruh sampel ({n}) diklasifikasikan oleh model sebagai Healthy."
    if n_c > n_h:
        return f"Dari total {n} sampel yang dianalisis, sebagian besar ({pct(n_c / n)}) diklasifikasikan oleh model sebagai Crohn's Disease."
    if n_h > n_c:
        return f"Dari total {n} sampel yang dianalisis, sebagian besar ({pct(n_h / n)}) diklasifikasikan oleh model sebagai Healthy."
    return f"Dari total {n} sampel yang dianalisis, jumlah sampel yang diklasifikasikan sebagai Crohn's Disease dan Healthy seimbang ({n_c} sampel masing-masing)."


def counts(meta):
    n = len(meta)
    n_c = int(meta["Prediksi"].map(is_crohn).sum())
    return n, n_c, n - n_c


def cb_step(d):
    n = len(st.session_state.results["meta"])
    a = st.session_state.active if st.session_state.active is not None else 0
    set_active(min(n - 1, max(0, a + d)))


def active_picker(meta, key):
    """Selectbox sampel aktif, tersinkron dengan st.session_state.active."""
    opts = {i: f"{meta.loc[i, 'ID']} · {meta.loc[i, 'Label'] or 'Tanpa label'}" for i in range(len(meta))}
    rev = {v: k for k, v in opts.items()}
    st.session_state[key] = opts[st.session_state.active]

    def _chg():
        set_active(rev[st.session_state[key]])
    st.selectbox("Pilih sampel", list(opts.values()), key=key, on_change=_chg, label_visibility="collapsed")


def page_result(model, features):
    res = st.session_state.results
    pend = st.session_state.pending
    stepper(4 if res else 3)
    if res is None:
        with glass("noresult"):
            html("<h3>Belum ada hasil prediksi</h3>")
            if pend is not None:
                html(f'<p class="muted"><strong>{esc(pend["fname"])}</strong> sudah diperiksa, tetapi prediksi belum dijalankan. Jalankan prediksi di halaman Cek Sampel.</p>')
            else:
                html('<p class="muted">Unggah file CSV di halaman Cek Sampel, lalu jalankan prediksi Random Forest. Hasil ringkasan, tabel per sampel, dan kesimpulan akan tampil di sini. '
                     "Untuk mencoba dengan data nyata, pakai <span class='mono'>microbiome_labeled.csv</span> hasil notebook (bagian 10).</p>")
            st.button("Ke Cek Sampel →", key="goto_cek_res", on_click=go, args=("cek",), type="primary")
        genus_section(model, features, None)
        return

    X, meta = res["X"], res["meta"]
    n, n_c, n_h = counts(meta)
    if st.session_state.active is None or st.session_state.active >= n:
        set_active(0)
    mean_conf = float(meta["Keyakinan"].mean())
    low = int((meta["Keyakinan"] < CONF_MID).sum())

    # ---- 1. Ringkasan hasil
    with glass("summary"):
        html("<h3>1. Ringkasan hasil</h3>")
        html(f'<div class="srcbadge"><span class="tag">File dianalisis</span> <strong>{esc(res["fname"])}</strong> <span class="muted">· dihitung dengan Random Forest</span></div>')
        html('<div class="kpis" style="grid-template-columns:repeat(auto-fit,minmax(150px,1fr))">' +
             kpi("Sampel dianalisis", n, True) + kpi("Prediksi Crohn's", f"{n_c} · {pct(n_c / n)}") + kpi("Prediksi Healthy", f"{n_h} · {pct(n_h / n)}") +
             kpi("Rata-rata keyakinan", pct(mean_conf)) + kpi("Keyakinan rendah (<60%)", low) + "</div>")
        html('<p class="muted" style="margin-top:12px">Keyakinan = probabilitas kelas tertinggi dari model. Ini ukuran keyakinan model, bukan ukuran risiko klinis.</p>')

    # ---- 2. Hasil per sampel
    lab_sub = meta[meta["Label"].notna()]
    ok_n = int((lab_sub["Label"].map(is_crohn) == lab_sub["Prediksi"].map(is_crohn)).sum()) if len(lab_sub) else 0
    with glass("table"):
        html("<h3>2. Hasil per sampel</h3>")
        tbl = pd.DataFrame({"Sample ID": meta["ID"], "Prediksi Random Forest": meta["Prediksi"],
                            "Probabilitas Crohn's (%)": (meta["P(Crohn)"] * 100).round(1),
                            "Probabilitas Healthy (%)": (meta["P(Healthy)"] * 100).round(1),
                            "Keyakinan model (%)": (meta["Keyakinan"] * 100).round(1)})
        if len(lab_sub):
            tbl.insert(1, "Label asli", meta["Label"].fillna("Tanpa label"))
        ev = st.dataframe(tbl, hide_index=True, on_select="rerun", selection_mode="single-row", key="batch_tbl", height=300, **S_DF)
        sel = tuple(ev.selection.rows)
        if sel != st.session_state.batch_sel_last:
            st.session_state.batch_sel_last = sel
            if sel:
                set_active(int(sel[0]))
        st.caption("Klik baris untuk melihat detail sampel tersebut di bagian 4. Tabel ini memuat seluruh sampel.")
        if len(lab_sub):
            html(f'<div class="muted" style="font-size:13.5px">Terhadap label asli ({len(lab_sub)} sampel berlabel): Random Forest cocok pada {ok_n} sampel ({pct(ok_n / len(lab_sub))}). '
                 "Jika sampel termasuk data latih model, kecocokan ini terlalu optimistis dan bukan ukuran performa; gunakan hasil test set sebagai acuan.</div>")
        out = pd.DataFrame({"sampel_id": meta["ID"], "sumber": meta["Sumber"], "label_asli": meta["Label"].fillna(""),
                            "prediksi_rf": meta["Prediksi"], "peluang_cd_rf": meta["P(Crohn)"].round(4),
                            "peluang_healthy_rf": meta["P(Healthy)"].round(4), "keyakinan": meta["Keyakinan"].round(4)})
        st.download_button("Unduh Hasil Prediksi (.CSV)", out.to_csv(index=False).encode("utf-8-sig"), f"hasil_prediksi_{n}_sampel.csv", "text/csv", key="dl_all")

    # ---- 3. Grafik distribusi
    with glass("dist"):
        html("<h3>3. Distribusi kelas prediksi</h3>")
        d = pd.DataFrame({"Kelas prediksi": ["Crohn's Disease", "Healthy"], "Jumlah sampel": [n_c, n_h]})
        ch = alt.Chart(d).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
            x=alt.X("Kelas prediksi:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Jumlah sampel:Q", title="Jumlah sampel", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("Kelas prediksi:N", legend=None, scale=alt.Scale(domain=["Crohn's Disease", "Healthy"], range=[C["coral"], C["teal400"]])),
            tooltip=["Kelas prediksi", "Jumlah sampel"]).properties(height=260)
        st.altair_chart(style(ch), **S_ALT)
        html(f'<div class="autotext">{esc(majority_sentence(n_c, n))}</div>')
        chart_download(style(ch), "distribusi_prediksi", "dl_dist", d)

    # ---- 4. Detail sampel
    st.write("")
    with glass("picker"):
        pc1, pc2 = st.columns([1.1, 2.6], vertical_alignment="center")
        act = st.session_state.active
        pc1.markdown(f'<h3 style="margin:0 0 2px">4. Detail sampel</h3><div class="muted">Sampel {act + 1} dari {n}</div>', unsafe_allow_html=True)
        with pc2:
            q1, q2, q3 = st.columns([1.2, 2.4, 1.2], vertical_alignment="center")
            q1.button("← Sebelumnya", key="b_prev", on_click=cb_step, args=(-1,), disabled=act == 0, **S_BTN)
            with q2:
                active_picker(meta, "pick_sel")
            q3.button("Berikutnya →", key="b_next", on_click=cb_step, args=(1,), disabled=act == n - 1, **S_BTN)
    st.write("")

    a = st.session_state.active
    vec = X.iloc[a].to_numpy(dtype=float)
    sid, src, label = meta.loc[a, "ID"], meta.loc[a, "Sumber"], meta.loc[a, "Label"]
    p, pred = predict_one(model, features, vec)
    crohn = is_crohn(pred)
    votes = tree_votes(model, vec)
    conf = max(p, 1 - p)
    cls_txt = "Crohn's" if crohn else "Healthy"
    match = ""
    if label:
        ok = is_crohn(label) == crohn
        match = f'<span class="tag {"" if ok else "warm"}" style="margin-left:6px">{"Cocok label" if ok else "Tidak cocok label"}</span>'
    html(f"""<div class="glass panel1"><div><div class="verdict-k">Prediksi kelas · {esc(sid)}</div>
<div class="verdict {'cd' if crohn else 'h'}">{esc(pred)}</div>
<div class="muted">Keyakinan {conf_level(conf).lower()}: Random Forest {pct(conf)} yakin pada kelas ini. {match}</div></div>
<div><div class="meter"><div class="row"><span>Random Forest: {cls_txt}</span><span class="mono">{pct(conf)} yakin</span></div>
<div class="track"><div class="fill {'cd' if crohn else ''}" style="width:{p*100:.1f}%"></div><span class="mid"></span></div>
<div class="muted" style="font-size:12px;margin-top:4px">Peluang Crohn's: {pct(p)} · Peluang Healthy: {pct(1 - p)} · batas keputusan 50%</div></div>
<div class="muted" style="font-size:12.5px">Probabilitas model adalah rata-rata suara 300 pohon. Ini bukan probabilitas klinis dan bukan ukuran risiko diagnosis.</div></div></div>""")
    vc, vh, vn = votes
    html(f"""<div class="glass card"><div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px">
<h3 style="margin:0;font-size:19px">Suara pohon Random Forest</h3><span class="tag">300 pohon · balanced</span></div>
<div class="votes"><i style="width:{vc/vn*100:.1f}%;background:var(--grad-warm)"></i><i style="width:{vh/vn*100:.1f}%;background:var(--teal-400)"></i></div>
<div class="muted">{vc} dari {vn} pohon memilih Crohn's, {vh} memilih Healthy. Semakin kompak suaranya, semakin tinggi keyakinan model pada sampel ini.</div></div>""")
    st.write("")
    with st.expander("Bandingkan sampel ini dengan rata-rata dua kelompok"):
        html('<p class="muted">10 genus dengan selisih rata-rata terbesar antara Crohn\'s dan healthy (dari 15 genus teratas menurut importance RF), dibanding sampel yang dipilih.</p>')
        top = sorted(MEAN_AB, key=lambda t: abs(MEAN_AB[t][0] - MEAN_AB[t][1]), reverse=True)[:10]
        pos = {int(f): i for i, f in enumerate(features)}
        rows = []
        for t in top:
            nm = TAXON_NAMES[t]
            rows += [{"Genus": nm, "Seri": "Sampel dipilih", "v": float(vec[pos[t]])},
                     {"Genus": nm, "Seri": "Rata-rata healthy", "v": MEAN_AB[t][1]},
                     {"Genus": nm, "Seri": "Rata-rata Crohn's", "v": MEAN_AB[t][0]}]
        order = ["Sampel dipilih", "Rata-rata healthy", "Rata-rata Crohn's"]
        dprof = pd.DataFrame(rows)
        ch = alt.Chart(dprof).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("Genus:N", sort=[TAXON_NAMES[t] for t in top], title=None),
            x=alt.X("v:Q", title="Kelimpahan relatif (%)"), yOffset=alt.YOffset("Seri:N", sort=order),
            color=alt.Color("Seri:N", sort=order, scale=alt.Scale(domain=order, range=[C["coral"], C["teal400"], C["teal800"]])),
            tooltip=["Genus", "Seri", alt.Tooltip("v:Q", format=".3f", title="%")]).properties(height=420)
        st.altair_chart(style(ch), **S_ALT)
        st.caption("Rata-rata kelompok dihitung dari 120 sampel pelatihan (notebook bagian 9).")
        chart_download(style(ch), "sampel_vs_rata_rata_kelompok", "dl_prof", dprof)
    with st.expander("Ringkasan teks sampel (bisa disalin)"):
        txt = summary_text(sid, src, label, p, pred, votes)
        st.code(txt, language=None)
        st.download_button("Unduh ringkasan (.txt)", txt.encode("utf-8"), "ringkasan_prediksi.txt", "text/plain", key="dl_sum")

    # ---- 5. Interpretasi awam
    html('<h2 class="sec-title">5. Apa arti hasil ini?</h2>')
    low_txt = f" Ada {low} sampel dengan keyakinan model di bawah 60%, jadi klasifikasinya paling tidak pasti." if low else ""
    html(f"""<div class="glass list-card"><p style="font-size:15.5px;margin:0">Model Random Forest mengklasifikasikan <b>{pct(n_c / n, 0)}</b> sampel pada file ini sebagai <b>Crohn's Disease</b>
dan <b>{pct(n_h / n, 0)}</b> sebagai <b>Healthy</b>. Hasil tersebut menunjukkan pola klasifikasi model terhadap profil mikrobioma yang diunggah, bukan diagnosis kondisi kesehatan sampel.{low_txt}</p></div>""")

    # Genus importance dan simulasi what-if dipindahkan ke menu Eksplorasi Genus.

    # ---- 6. Kesimpulan (paling bawah)
    html('<h2 class="sec-title">Kesimpulan Analisis</h2>')
    lab_txt = (f"<li>Dari {len(lab_sub)} sampel berlabel, prediksi cocok pada {ok_n} sampel ({pct(ok_n / len(lab_sub))}). Angka ini bukan ukuran performa jika sampel termasuk data latih.</li>"
               if len(lab_sub) else "")
    html(f"""<div class="glass concl"><p class="eyebrow">Ringkasan akhir</p>
<ul><li>Sampel yang dianalisis: <b>{n}</b> (file {esc(res["fname"])}).</li>
<li>Diprediksi Crohn's Disease: <b>{n_c}</b> sampel ({pct(n_c / n)}).</li>
<li>Diprediksi Healthy: <b>{n_h}</b> sampel ({pct(n_h / n)}).</li>
<li>Gambaran umum: {esc(majority_sentence(n_c, n))} Rata-rata keyakinan model {pct(mean_conf)}.</li>{lab_txt}</ul>
<p class="fine"><strong>Disclaimer:</strong> hasil ini merupakan output model akademik berdasarkan pola kelimpahan genus yang dipelajari Random Forest. Ini bukan diagnosis dan tidak boleh dipakai untuk keputusan medis.</p></div>""")
    st.write("")
    c = st.columns([1.3, 1.5, 4])
    c[0].button("Unggah file lain", key="end_new", on_click=go, args=("cek",), **S_BTN)
    c[1].button("Pelajari model & project", key="end_about", on_click=go, args=("tentang",), **S_BTN)


# ======================================================================
# GENUS & WHAT-IF (di dalam halaman Hasil Prediksi; Bagian A juga dipakai di Tentang Project)
# ======================================================================
def cb_more(key, total):
    st.session_state[key] = min(total, st.session_state[key] + IMP_STEP)


def cb_less(key):
    st.session_state[key] = IMP_STEP


def importance_sentence(order):
    """Satu kalimat tafsir otomatis: genus berperingkat tertinggi yang arah abundance-nya jelas."""
    for t in order:
        dl = dir_label(t)
        if dl in (DIR_UP, DIR_DOWN):
            nm = TAXON_NAMES[int(t)]
            how = "lebih rendah" if dl == DIR_DOWN else "lebih tinggi"
            return (f"{nm} merupakan salah satu fitur yang paling penting bagi model dan memiliki rata-rata kelimpahan {how} "
                    f"pada kelompok Crohn's dibanding Healthy. Ini pola yang dipakai model, bukan bukti bahwa genus tersebut penyebab penyakit.")
    return "Arah perbedaan kelimpahan belum tersedia untuk genus teratas, sehingga hanya peringkat importance yang bisa ditafsirkan."


def genus_importance(model, features, kp):
    imp = pd.Series(model.feature_importances_, index=[int(f) for f in features])
    order = imp.sort_values(ascending=False)
    key = f"{kp}_n"
    st.session_state.setdefault(key, IMP_STEP)
    n = min(st.session_state[key], len(order))
    d = pd.DataFrame({"tid": order.index[:n], "v": order.values[:n]})
    d["Arah"] = d["tid"].map(dir_label)
    d["Genus"] = d["tid"].map(short_label)
    html(f'<div class="autotext">{esc(importance_sentence(list(order.index)))}</div>')
    ch = alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("v:Q", title="Importance Random Forest (penurunan Gini, dinormalisasi)"),
        y=alt.Y("Genus:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
        color=alt.Color("Arah:N", legend=None, scale=alt.Scale(domain=[DIR_UP, DIR_DOWN, DIR_SAME, DIR_NA], range=[C["coral"], C["teal400"], C["grey"], C["grey"]])),
        tooltip=["Genus", "Arah", alt.Tooltip("v:Q", format=".4f", title="Importance")]).properties(height=max(220, 26 * len(d)))
    st.altair_chart(style(ch), **S_ALT)
    html(f"""<div class="legend"><span><i style="background:{C['coral']}"></i>Merah = rata-rata kelimpahan lebih tinggi pada Crohn's</span>
<span><i style="background:{C['teal400']}"></i>Teal = rata-rata kelimpahan lebih rendah pada Crohn's</span>
<span><i style="background:{C['grey']}"></i>Abu-abu = arah belum diketahui atau belum cukup informasi</span></div>""")
    b1, b2, b3 = st.columns([1.3, 1.3, 3])
    b1.button("Tampilkan lebih banyak", key=f"{kp}_more", on_click=cb_more, args=(key, len(order)), disabled=n >= len(order), **S_BTN)
    if n > IMP_STEP:
        b2.button("Tampilkan lebih sedikit", key=f"{kp}_less", on_click=cb_less, args=(key,), **S_BTN)
    b3.caption(f"Menampilkan {n} dari {len(order)} genus. Arah hanya diketahui untuk 15 genus teratas (rata-rata kelompok dari notebook). "
               "Importance menunjukkan kontribusi fitur pada pemisahan kelas oleh model, bukan hubungan sebab-akibat atau bukti biomarker klinis.")
    chart_download(style(ch), f"importance_genus_top{n}", f"{kp}_dl", d[["Genus", "Arah", "v"]].rename(columns={"v": "Importance"}))

    # detail genus: 3 informasi utama
    shown = [int(t) for t in d["tid"]]
    pk = f"{kp}_pick"
    if st.session_state.get(pk) not in shown:
        st.session_state.pop(pk, None)
    t = int(st.selectbox("Lihat detail genus", shown, format_func=short_label, key=pk))
    mc = MEAN_AB.get(t)
    rank = int((imp > imp[t]).sum()) + 1
    ab = f"{fmt(mc[0], 2)}% vs {fmt(mc[1], 2)}%" if mc else "tidak tersedia"
    html(f'<div class="detail"><h4 style="margin:0 0 8px">{esc(tax_label(t))}</h4><div class="kpis">'
         + kpi("Rata-rata kelimpahan Crohn's vs Healthy", ab) + kpi("Arah perbedaan kelimpahan", dir_label(t))
         + kpi("Importance Random Forest", f"#{rank} · {fmt(float(imp[t]), 4)}") +
         '</div><div class="muted" style="font-size:12px;margin-top:8px">Korelasi tidak sama dengan sebab. Angka ini hanya menjelaskan model.</div></div>')


def wi_max(t, base):
    """Batas atas slider per genus: dari rata-rata kelompok notebook dan nilai sampel (bukan 0-25% seragam)."""
    mc, mh = MEAN_AB[t]
    m = math.ceil(max(5 * max(mc, mh), 1.5 * base, 1.0) * 2) / 2
    return float(max(min(100.0, m), base))


def cb_wi_reset():
    st.session_state.wi_ver += 1


def cb_scenario(kind):
    """Naikkan genus skenario sebesar selisih rata-rata Crohn's vs Healthy (notebook). Slider berubah sungguhan."""
    res, a, ver = st.session_state.results, st.session_state.active, st.session_state.wi_ver
    if res is None or a is None:
        return
    pos = {int(c): i for i, c in enumerate(res["X"].columns)}
    vec0 = res["X"].iloc[a].to_numpy(dtype=float)
    for t in WI_SCENARIOS[kind]:
        if t not in pos:
            continue
        base = float(vec0[pos[t]])
        k = f"wi_{t}_{ver}"
        cur = float(st.session_state.get(k, min(base, wi_max(t, base))))
        mc, mh = MEAN_AB[t]
        st.session_state[k] = float(min(wi_max(t, base), cur + abs(mc - mh)))


def whatif_section(model, features, res):
    if res is None or st.session_state.active is None:
        html('<div class="emptybox"><b>What-if membutuhkan sampel sebagai baseline.</b>'
             '<p class="muted" style="margin:.4rem 0 0">Unggah CSV dan jalankan prediksi dulu; nilai genus sampel Anda dipakai sebagai titik awal simulasi.</p></div>')
        st.write("")
        st.button("Buka Cek Sampel →", key="wi_goto_cek", on_click=go, args=("cek",), type="primary")
        return
    meta = res["meta"]
    a, ver = st.session_state.active, st.session_state.wi_ver
    pos = {int(f): i for i, f in enumerate(features)}
    gen = [t for t in WHATIF_GENERA if t in pos and t in MEAN_AB and t in TAXON_NAMES]
    vec0 = res["X"].iloc[a].to_numpy(dtype=float)
    html(f'<div class="srcbadge"><span class="tag">Sampel baseline</span> <strong>{esc(meta.loc[a, "ID"])}</strong> '
         '<span class="muted">· ganti sampel di bagian “Detail sampel” di atas</span></div>')

    vec = vec0.copy()
    cols = st.columns(2)
    for k, t in enumerate(gen):
        base = float(vec0[pos[t]])
        mx = wi_max(t, base)
        mc, mh = MEAN_AB[t]
        skey = f"wi_{t}_{ver}"
        st.session_state.setdefault(skey, min(base, mx))
        with cols[k % 2]:
            v = st.slider(f"{TAXON_NAMES[t]} (%)", 0.0, mx, step=0.05, format="%.2f", key=skey,
                          help=f"Rata-rata Crohn's {fmt(mc, 2)}% vs Healthy {fmt(mh, 2)}% (notebook). Arah: {dir_label(t).lower()}.")
            v = base if abs(v - base) < 1e-6 else float(v)
            vec[pos[t]] = v
            html(f'<div class="muted" style="margin:-8px 0 10px">Nilai asli <b>{fmt(base, 2)}%</b> → nilai diuji <b>{fmt(v, 2)}%</b> · {dir_label(t).lower()}</div>')

    with busy("Menjalankan ulang prediksi Random Forest…", "Menghitung peluang dan kontribusi genus", compact=True):
        pb, cb = predict_one(model, features, vec0)
        pw, cw = predict_one(model, features, vec)
        contrib, bias = local_contrib(model, vec)
    tot = float(vec.sum())
    html(f'<div class="muted">Total {len(features)} fitur pada simulasi: {fmt(tot, 1)}%.</div>')
    if tot > 100:
        html('<div class="warnline">Total melebihi 100%. Ini tidak realistis untuk data komposisional; kurangi genus lain.</div>')
    flip = cb != cw
    delta = (pw - pb) * 100
    html(f"""<div class="glass mini" style="margin-top:12px"><small>Peluang Crohn's Disease menurut model</small>
<div class="big">{pct(pb)} → {pct(pw)}</div>
<div class="muted" style="font-size:13px">{esc(cb)} → {esc(cw)} · selisih {fmt(delta, 1)} poin persentase</div>
<div style="margin-top:8px">{'<span class="tag warm">Kelas prediksi berubah</span>' if flip else '<span class="muted">Kelas prediksi tetap sama.</span>'}</div></div>""")
    st.write("")
    b1, b2, b3 = st.columns([1.2, 1.5, 1.2])
    b1.button("Kembalikan ke sampel asli", key="w_reset", on_click=cb_wi_reset, **S_BTN)
    b2.button("Naikkan bakteri yang biasanya rendah di Crohn's", key="w_sc1", on_click=cb_scenario, args=("low",), **S_BTN)
    b3.button("Naikkan Streptococcus", key="w_sc2", on_click=cb_scenario, args=("strep",), **S_BTN)
    st.caption("Tombol skenario menaikkan slider sebesar selisih rata-rata Crohn's vs Healthy dari notebook (Fusicatenibacter dan Anaerostipes; atau Streptococcus), lalu prediksi dihitung ulang oleh model.")

    html('<h4 style="margin:18px 0 4px">Apa yang mendorong hasil prediksi sampel ini?</h4>')
    html(f'<p class="muted">Dekomposisi jalur keputusan 300 pohon untuk nilai yang sedang diuji: peluang dasar {pct(bias)} digeser oleh kontribusi tiap genus '
         f'(total {pct(bias + float(contrib.sum()))}). Merah mendorong ke Crohn\'s, teal ke Healthy. Ini penjelasan perilaku model, bukan sebab biologis.</p>')
    dc = contrib_df(contrib, features, 10)
    chc = contrib_chart(dc)
    st.altair_chart(chc, **S_ALT)
    chart_download(chc, "kontribusi_genus_sampel", "dl_contrib", dc[["Genus", "Arah", "v"]].rename(columns={"v": "Kontribusi"}))
    html('<div class="fine">Simulasi ini menguji bagaimana perubahan input memengaruhi output model. Simulasi bukan prediksi kondisi pasien dan bukan bukti bahwa perubahan kelimpahan genus '
         "dapat memperbaiki atau menyebabkan penyakit. Total abundance yang melebihi 100% juga tidak realistis.</div>")


def genus_section(model, features, res):
    html('<h2 class="sec-title">6. Genus apa yang paling berpengaruh?</h2>')
    with glass("imp"):
        genus_importance(model, features, "gh")
    html('<h2 class="sec-title">7. Bagaimana kalau kadar genus berubah?</h2>')
    html('<p class="sec-sub">Eksperimen ringan: ubah kadar empat genus pada sampel terpilih dan lihat bagaimana keluaran Random Forest bergeser. Hasil asli sampel tidak berubah.</p>')
    with glass("whatif"):
        whatif_section(model, features, res)


# ======================================================================
# HALAMAN: EKSPLORASI GENUS
# ======================================================================
def page_genus(model, features):
    res = st.session_state.results
    html("""<div class="glass hero" style="padding:34px 40px 26px"><p class="eyebrow">Eksplorasi pola mikrobioma</p>
<h1 class="interp-h">Genus apa yang paling berpengaruh pada model?</h1>
<p class="lead">Halaman ini membantu memahami fitur genus yang paling banyak digunakan Random Forest dalam membedakan sampel Crohn's Disease dan Healthy, lalu mencoba melihat bagaimana perubahan nilai beberapa genus mengubah keluaran model.</p>
<div class="fine"><strong>Bahasa awam:</strong> model belajar dari pola gabungan banyak genus. Grafik di sini menunjukkan genus mana yang paling membantu model membuat pemisahan, bukan genus yang pasti menyebabkan penyakit atau bisa dipakai untuk diagnosis.</div></div>""")
    html('<h2 class="sec-title">1. Genus apa yang paling berpengaruh?</h2>')
    html('<p class="sec-sub">Peringkat importance menunjukkan seberapa berguna fitur bagi pemisahan kelas di pohon Random Forest. Warna memberi konteks perbedaan rata-rata kelimpahan pada dua kelompok dataset.</p>')
    with glass("imp"):
        genus_importance(model, features, "gh")
    html('<h2 class="sec-title">2. Bagaimana kalau kadar genus berubah?</h2>')
    html('<p class="sec-sub">Bagian ini adalah simulasi: ubah nilai empat genus pada satu sampel yang diunggah, lalu lihat apakah peluang dan kelas prediksi model ikut berubah. Nilai prediksi asli tidak ditimpa.</p>')
    with glass("whatif"):
        whatif_section(model, features, res)
    html("""<div class="disclaimer"><h3>Catatan penting</h3><ul>
<li>Importance dan kontribusi menjelaskan cara model bekerja pada data penelitian ini, bukan hubungan sebab-akibat.</li>
<li>Simulasi what-if bukan prediksi kondisi pasien dan bukan bukti bahwa mengubah kelimpahan bakteri dapat memperbaiki atau menyebabkan penyakit.</li>
<li>Data mikrobioma bersifat komposisional. Jika total kelimpahan pada simulasi melebihi 100%, skenario tersebut tidak realistis.</li>
<li>Aplikasi ini untuk pembelajaran dan eksplorasi akademik, bukan alat diagnosis klinis.</li></ul></div>""")


# ======================================================================
# HALAMAN: TENTANG PROJECT
# ======================================================================
def page_about(model, features):
    html("""<div class="glass hero" style="padding:34px 40px 26px"><p class="eyebrow">Tentang project</p>
<h1 class="interp-h">Bagaimana aplikasi ini dibuat dan mengapa Random Forest dipilih</h1>
<p class="lead">Halaman ini merangkum latar belakang, dataset, alur modeling, evaluasi, dan keterbatasan penelitian di balik Gut Microbiome Classifier.</p></div>""")

    # 1. Latar belakang
    html('<h2 class="sec-title">1. Latar belakang penelitian</h2>')
    html("""<div class="glass list-card"><ul>
<li>Komposisi bakteri usus bisa bergeser saat radang usus berkembang. Dalam penelitian ini, hubungan itu dipelajari pada kondisi Crohn's Disease dibanding Healthy.</li>
<li><b>Tujuan:</b> membangun model klasifikasi Crohn's Disease vs Healthy dari kelimpahan relatif genus bakteri.</li>
<li><b>Pertanyaan penelitian:</b> apakah kelimpahan relatif tingkat genus saja cukup untuk membedakan Crohn's Disease dari Healthy?</li>
<li><b>Mengapa machine learning:</b> setiap sampel punya 262 fitur genus. Pola gabungan sebanyak itu sulit dibaca manual, sedangkan Random Forest dapat mempelajari kombinasi genus secara otomatis.</li></ul></div>""")

    # 2. Dataset
    html('<h2 class="sec-title">2. Dataset</h2>')
    html("""<div class="glass list-card"><div class="statrow" style="margin:0 0 14px">
<div class="stat"><b>120</b><small>Sampel</small></div><div class="stat"><b>96 : 24</b><small>Crohn's : Healthy</small></div>
<div class="stat"><b>262</b><small>Fitur genus</small></div><div class="stat"><b>120/120</b><small>Run lolos QC</small></div></div>
<ul><li><b>Sumber:</b> GMrepo v3, proyek <b>PRJNA938107</b>, berbasis 16S rRNA gene amplicon dari sampel feses.</li>
<li><b>Bentuk data:</b> tabel abundance berformat long (sampel, NCBI TaxID, rank, relative abundance) yang memuat tingkat genus dan species. Hanya tingkat genus dipakai, lalu di-pivot menjadi matriks sampel × TaxID (262 fitur).</li>
<li><b>Preprocessing:</b> pemeriksaan ID unik, duplikasi, missing value, nilai non-finite (tidak ada), dan konsistensi label. Entri ganda (sampel, TaxID) dijumlahkan. Nilai tetap dalam persen tanpa transformasi tambahan.</li>
<li>Kolom TaxID -1 adalah kode khusus pada data GMrepo, bukan genus bernama.</li></ul></div>""")

    # 3. Alur modeling
    html('<h2 class="sec-title">3. Alur modeling</h2>')
    flow = [("Data abundance dan metadata", "Tabel long GMrepo v3 + label diagnosis."), ("Filtering tingkat genus", "Hanya baris rank genus yang dipakai."),
            ("Matriks sampel × genus", "Pivot menjadi 120 sampel × 262 TaxID."), ("Preprocessing dan label", "Cek kualitas data, penjumlahan entri ganda, penyandian label."),
            ("Train/test split", "80:20 bertingkat: 96 latih, 24 uji (random_state = 42)."), ("Stratified 5-fold CV", "Dijalankan pada 96 sampel latih."),
            ("Evaluasi Random Forest dan SVM", "Dibandingkan pada metrik yang adil untuk kelas tidak seimbang."), ("Pemilihan model final", "Random Forest unggul pada balanced accuracy, F1 macro, ROC-AUC."),
            ("Random Forest dipakai di aplikasi", "SVM tidak ikut memprediksi di aplikasi.")]
    html('<div class="flow">' + "".join(f'<div class="glass step"><span class="n">{i+1:02d}</span><h4>{t}</h4><p>{d}</p></div>' for i, (t, d) in enumerate(flow)) + "</div>")
    st.write("")
    items = [
        ("Random Forest (model akhir aplikasi)", "Ensemble 300 pohon keputusan, class_weight = balanced untuk kelas 96 : 24, random_state = 42. "
         "Model disimpan bersama daftar 262 nama fitur dalam satu berkas joblib dan dipanggil langsung oleh aplikasi untuk prediksi, peluang, dan penjelasan genus."),
        ("Model pembanding: SVM RBF (tidak dipakai di aplikasi)", "SVM RBF dengan StandardScaler di dalam Pipeline dan class_weight = balanced dilatih sebagai pembanding pada data yang sama. "
         "Hasilnya lebih rendah pada balanced accuracy, macro F1, dan ROC-AUC, sehingga Random Forest dipilih sebagai model akhir."),
        ("Validasi dan metrik evaluasi", "Stratified 5-fold cross-validation dijalankan pada data latih, lalu evaluasi akhir pada test set. Metrik: accuracy, balanced accuracy, "
         "precision/recall/F1 macro, ROC-AUC, dan confusion matrix. Macro F1 dan balanced accuracy menilai kedua kelas setara."),
        ("Membaca kontribusi genus", "Importance global adalah penurunan impurity Gini yang dirata-rata dari 300 pohon. Kontribusi per sampel dihitung dengan menelusuri jalur keputusan tiap pohon: "
         "perubahan peluang Crohn's di setiap percabangan dikaitkan dengan genus pemisahnya, lalu dirata-rata. Keduanya menjelaskan model pada dataset ini, bukan bukti bahwa genus menyebabkan Crohn's disease, "
         "dan bukan biomarker baru."),
    ]
    for i, (t, body) in enumerate(items):
        with st.expander(f"Metodologi {i+1}: {t}", expanded=(i == 0)):
            st.write(body)

    # 4. RF vs SVM
    html('<h2 class="sec-title">4. Perbandingan Random Forest dan SVM</h2>')
    html('<p class="sec-sub"><b>Evaluasi penelitian di notebook, bukan proses prediksi aplikasi.</b> Hasil cross-validation (rata-rata ± simpangan baku, 5-fold pada 96 sampel latih) ditampilkan terpisah dari hasil test set.</p>')
    rows = ""
    for k in RF_CV:
        (rm, rs), (sm_, ss) = RF_CV[k], SVM_CV[k]
        bold = "font-weight:700;"
        rows += (f'<tr><td style="padding:9px 12px;border-bottom:1px solid var(--line)">{k}</td>'
                 f'<td style="padding:9px 12px;border-bottom:1px solid var(--line);{bold if rm > sm_ else ""}">{fmt(rm, 3)} (±{fmt(rs, 3)})</td>'
                 f'<td style="padding:9px 12px;border-bottom:1px solid var(--line);color:var(--slate);{bold if sm_ > rm else ""}">{fmt(sm_, 3)} (±{fmt(ss, 3)})</td></tr>')
    html(f"""<div class="glass list-card" style="overflow-x:auto"><h3 style="margin:0 0 8px">Hasil 5-fold cross-validation</h3><table style="width:100%;border-collapse:collapse;font-size:14.5px"><thead>
<tr style="text-align:left;color:var(--teal-800)"><th style="padding:10px 12px;border-bottom:1px solid var(--line)">Metrik</th>
<th style="padding:10px 12px;border-bottom:1px solid var(--line)">Random Forest (model aplikasi)</th>
<th style="padding:10px 12px;border-bottom:1px solid var(--line)">SVM RBF (pembanding)</th></tr></thead><tbody>{rows}</tbody></table>
<p class="muted" style="margin:10px 0 0">Angka tebal = lebih tinggi. Hasil test set hanya tersedia untuk Random Forest (bagian 5); test set SVM tidak tersedia pada sumber aplikasi, sehingga perbandingan kedua model di sini memakai cross-validation.</p></div>""")
    st.write("")
    with glass("cmp"):
        names = list(RF_CV)
        dcmp = pd.DataFrame([{"Metrik": k, "Model": "Random Forest", "v": RF_CV[k][0]} for k in names] +
                            [{"Metrik": k, "Model": "SVM RBF", "v": SVM_CV[k][0]} for k in names])
        ch = alt.Chart(dcmp).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("Metrik:N", sort=names, title=None, axis=alt.Axis(labelAngle=-25)), xOffset="Model:N",
            y=alt.Y("v:Q", scale=alt.Scale(domain=[0, 1]), title="Skor (rata-rata CV)"),
            color=alt.Color("Model:N", scale=alt.Scale(domain=["Random Forest", "SVM RBF"], range=[C["teal800"], C["coral"]])),
            tooltip=["Metrik", "Model", alt.Tooltip("v:Q", format=".3f")]).properties(height=300)
        st.altair_chart(style(ch), **S_ALT)
        chart_download(style(ch), "perbandingan_rf_vs_svm_cv", "dl_cmp", dcmp)
        html("""<div class="decision"><strong>Mengapa Random Forest dipilih?</strong> Pada balanced accuracy (0,864 vs 0,685), F1 macro (0,867 vs 0,721), dan ROC-AUC (0,959 vs 0,836) Random Forest lebih tinggi.
Metrik ini menilai kedua kelas setara, sehingga kelas Crohn's yang besar tidak menutupi performa kelas healthy. Simpangan antar-lipatan cukup besar, jadi selisih ini perlu diuji lebih lanjut sebelum disebut pasti.</div>""")

    # 5. Evaluasi final RF
    html('<h2 class="sec-title">5. Evaluasi model final (Random Forest)</h2>')
    g1, g2 = st.columns(2, gap="medium")
    with g1:
        with glass("metrics"):
            html("<h3>Cross-validation vs test set</h3>")
            html('<p class="muted">CV: rata-rata 5-fold pada 96 sampel latih. Test set: 24 sampel yang tidak dilihat saat pelatihan. Balanced accuracy dan F1 macro lebih adil daripada akurasi.</p>')
            names = ["Accuracy", "Balanced accuracy", "Precision macro", "Recall macro", "F1 macro", "ROC-AUC"]
            test_map = {"Accuracy": RF_TEST["Accuracy"], "Balanced accuracy": RF_TEST["Bal. accuracy"], "Precision macro": RF_TEST["Precision macro"],
                        "Recall macro": RF_TEST["Recall macro"], "F1 macro": RF_TEST["F1 macro"], "ROC-AUC": RF_TEST["ROC-AUC"]}
            dm = pd.DataFrame([{"Metrik": n, "Evaluasi": "5-fold CV", "v": RF_CV[n][0]} for n in names] +
                              [{"Metrik": n, "Evaluasi": "Test set", "v": test_map[n]} for n in names])
            ch = alt.Chart(dm).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                x=alt.X("Metrik:N", sort=names, title=None, axis=alt.Axis(labelAngle=-25)), xOffset="Evaluasi:N",
                y=alt.Y("v:Q", scale=alt.Scale(domain=[0, 1]), title="Skor"),
                color=alt.Color("Evaluasi:N", scale=alt.Scale(domain=["5-fold CV", "Test set"], range=[C["teal800"], C["coral"]])),
                tooltip=["Metrik", "Evaluasi", alt.Tooltip("v:Q", format=".3f")]).properties(height=300)
            st.altair_chart(style(ch), **S_ALT)
            chart_download(style(ch), "metrik_random_forest", "dl_met", dm)
            html('<div class="kpis">' + kpi("F1 macro", fmt(RF_TEST["F1 macro"], 2)) + kpi("Recall macro", fmt(RF_TEST["Recall macro"], 2)) + kpi("Precision macro", fmt(RF_TEST["Precision macro"], 2)) +
                 kpi("Bal. acc", fmt(RF_TEST["Bal. accuracy"], 2), True) + kpi("ROC-AUC", fmt(RF_TEST["ROC-AUC"], 2)) + kpi("Akurasi", fmt(RF_TEST["Accuracy"], 2)) + "</div>")
            st.caption("Kartu di atas: hasil test set (24 sampel). Kurva ROC tidak ditampilkan karena datanya tidak tersedia di aplikasi; hanya nilai ROC-AUC dari notebook.")
    with g2:
        with glass("cm"):
            html("<h3>Confusion matrix (test set, data nyata)</h3>")
            html(f'<p class="muted">Baris = label asli, kolom = prediksi Random Forest. 19 Crohn\'s dan 5 Healthy.</p>{cm_html(RF_CM)}'
                 """<div class="decision"><strong>Kelas Healthy lebih sulit.</strong> Semua 19 sampel Crohn's benar, tetapi 2 dari 5 sampel Healthy diprediksi Crohn's (recall healthy 0,60).
<div class="muted" style="margin-top:6px;font-size:12.5px">Menebak selalu Crohn's sudah benar 79,2% (19/24) pada data uji, jadi akurasi saja menyesatkan.</div></div>""")
    html("""<div class="glass list-card" style="margin-top:14px"><h3 style="margin:0 0 8px">Arti metrik dengan bahasa awam &amp; keterbatasan</h3><ul>
<li><b>Balanced accuracy</b> dan <b>F1 macro</b>: rata-rata kinerja pada kedua kelas, sehingga kelas yang lebih kecil tidak terabaikan. <b>ROC-AUC</b>: seberapa baik skor model memisahkan sampel Crohn's dari Healthy.</li>
<li>Jumlah sampel kecil dan tidak seimbang (96 : 24), data dari satu kohort (PRJNA938107), dan 262 fitur relatif besar dibanding sampel sehingga ada risiko overfitting. Hanya 5 sampel healthy pada test set, jadi angkanya sensitif terhadap pembagian data.</li>
<li>Simpangan antar-lipatan cukup besar (hingga ±0,13 pada balanced accuracy). Data bersifat komposisional: kenaikan satu genus menggeser proporsi genus lain. Potensi ketergantungan antar-sampel dan faktor batch belum diperiksa.</li>
<li>Ini eksplorasi pola asosiasi, bukan alat diagnosis klinis, dan bukan bukti sebab-akibat.</li></ul></div>""")

    # 6. Feature importance
    html('<h2 class="sec-title">6. Feature importance dan interpretasi genus</h2>')
    html('<p class="sec-sub">Feature importance menunjukkan fitur yang berkontribusi pada proses pemisahan kelas dalam Random Forest. Ini bukan hubungan sebab-akibat dan bukan bukti biomarker klinis.</p>')
    with glass("imp_about"):
        genus_importance(model, features, "ga")
    higher_h = sum(1 for c, h in MEAN_AB.values() if not near_equal(c, h) and h > c)
    higher_c = sum(1 for c, h in MEAN_AB.values() if not near_equal(c, h) and c > h)
    similar = sum(1 for c, h in MEAN_AB.values() if near_equal(c, h))
    html(f"""<div class="interp" style="margin-top:14px">
<div class="glass"><span class="num">1</span><h4>Pola kelompok tertangkap</h4><p>ROC-AUC Random Forest 0,959 pada cross-validation dan 0,989 pada test set. Skor sampel Crohn's cenderung lebih tinggi daripada sampel healthy.</p></div>
<div class="glass"><span class="num">2</span><h4>Pengaruh genus berbeda arah</h4><p>Dari 15 genus teratas menurut importance, {higher_h} lebih tinggi pada healthy, {higher_c} lebih tinggi pada Crohn's, dan {similar} hampir sama. Ini genus yang berpengaruh pada keputusan model, bukan bukti bahwa bakteri tersebut menyebabkan penyakit.</p></div></div>""")

    # 7. Referensi & informasi project
    html('<h2 class="sec-title">7. Referensi dan informasi project</h2>')
    links = [("GMrepo v3", "gmrepo.humangut.info", "Basis data human gut microbiome.", "https://gmrepo.humangut.info/"),
             ("Dataset PRJNA938107", "gmrepo.humangut.info/data/project/PRJNA938107", "Kohort 16S: 96 Crohn's disease dan 24 healthy.", "https://gmrepo.humangut.info/data/project/PRJNA938107"),
             ("Markelova et al. (2023)", "doi.org/10.3390/ijms24097998", "Studi referensi di IJMS.", "https://doi.org/10.3390/ijms24097998"),
             ("Publikasi GMrepo v3", "doi.org/10.1093/nar/gkaf1190", "Nucleic Acids Research.", "https://doi.org/10.1093/nar/gkaf1190")]
    html('<div class="links">' + "".join(
        f'<a class="linkcard glass" href="{u}" target="_blank" rel="noopener noreferrer"><b>{t}</b><small>{s}</small><span class="muted">{d}</span><span class="go">Buka ↗</span></a>'
        for t, s, d, u in links) + "</div>")
    html("""<div class="glass list-card" style="margin-top:14px"><h3 style="margin:0 0 8px">Informasi mini project</h3><ul>
<li>Mini Project Data Mining, Kelompok 8, S1 Bioinformatika, Universitas Brawijaya.</li>
<li>Tujuan akademik: mengeksplorasi apakah profil kelimpahan genus gut microbiome dapat dipakai model machine learning untuk membedakan Crohn's Disease dari Healthy.</li>
<li>Model aplikasi: Random Forest (300 pohon). SVM RBF hanya dipakai sebagai pembanding di notebook.</li></ul></div>""")
    html("""<div class="disclaimer"><h3>Disclaimer</h3><p>Alat ini untuk riset dan belajar bioinformatika. Ia:</p><ul>
<li>bukan alat diagnosis klinis dan tidak boleh dipakai untuk keputusan medis;</li>
<li>tidak membuktikan hubungan sebab-akibat antara bakteri tertentu dan Crohn's disease;</li>
<li>tidak mengklaim penemuan biomarker baru; genus yang tampil penting hanya untuk model ini.</li></ul></div>""")
    st.write("")
    st.button("Cek Sampel Sekarang →", key="about_cta", on_click=go, args=("cek",), type="primary")


# ======================================================================
def main():
    init_state()
    if "booted" not in st.session_state:
        bgfx("beranda")
        splash_screen()
        return
    model, features = load_model()
    page = st.session_state.page
    if page not in PAGE_BG:
        page = st.session_state.page = "beranda"
    bgfx(page)
    topbar()
    {"beranda": page_home, "cek": page_check, "hasil": page_result, "genus": page_genus, "tentang": page_about}[page](model, features)


if __name__ == "__main__":
    main()
