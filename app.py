# -*- coding: utf-8 -*-
"""
Jaya Jaya Institut - Prototype Prediksi Risiko Dropout Mahasiswa
=================================================================

Aplikasi Streamlit untuk mengestimasi probabilitas dropout seorang mahasiswa
berdasarkan data demografi, sosial-ekonomi, pendaftaran, dan performa akademik
semester 1 & 2.

Jalankan secara lokal:
    streamlit run app.py

Model: Pipeline (ColumnTransformer + LogisticRegression) — form isian sama
persis dengan MODEL_FEATURES yang dilatih di notebook.ipynb.
"""
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

# ---------------------------------------------------------------------------
# Konfigurasi halaman
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Jaya Jaya Institut - Prediksi Risiko Dropout",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS kustom
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",
                     "Helvetica Neue", Arial, sans-serif;
    }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px; }
    .hero {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem 2.2rem; border-radius: 18px; color: white;
        margin-bottom: 1.6rem; box-shadow: 0 8px 24px rgba(30, 60, 114, 0.22);
    }
    .hero h1 { margin: 0 0 .35rem 0; font-size: 1.95rem; font-weight: 700; letter-spacing: -.02em; }
    .hero p  { margin: 0; font-size: 1rem; opacity: .92; line-height: 1.5; }
    .risk-box {
        border-radius: 16px; padding: 1.6rem 1.8rem; text-align: center;
        margin-bottom: 1rem; border: 2px solid transparent;
    }
    .risk-high   { background: #fff1f1; border-color: #f5a3a3; }
    .risk-medium { background: #fff9ec; border-color: #f2cc85; }
    .risk-low    { background: #f1fbf4; border-color: #a3e0b6; }
    .risk-badge  { font-size: 2.1rem; font-weight: 800; letter-spacing: -.02em; }
    .risk-high .risk-badge   { color: #b91c1c; }
    .risk-medium .risk-badge { color: #b45309; }
    .risk-low .risk-badge    { color: #15803d; }
    .risk-label  { font-size: .82rem; color: #4b5563; text-transform: uppercase;
                   letter-spacing: .08em; font-weight: 600; }
    .risk-prob   { font-size: 1.15rem; font-weight: 600; margin-top: .35rem; }
    section[data-testid="stSidebar"] { background: #f7f9fc; }
    .stTabs [data-baseweb="tab"] { border-radius: 9px 9px 0 0; padding: .55rem 1.05rem; font-weight: 600; }
    .stButton > button {
        width: 100%; border-radius: 10px; font-weight: 600; padding: .62rem 1rem;
        background: #1e3c72; color: white; border: none; transition: background .15s ease;
    }
    .stButton > button:hover { background: #2a5298; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    .divider { height: 1px; background: #e6e9ef; margin: .9rem 0; border: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Muat pipeline model
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "dropout_pipeline.joblib")


@st.cache_resource(show_spinner=False)
def load_artifact(path: str):
    return joblib.load(path)


try:
    artifact = load_artifact(MODEL_PATH)
    model = artifact["model"]              # Pipeline lengkap
    feature_columns = list(artifact["feature_columns"])
    model_name = artifact.get("model_name", "Model")
    metrics = artifact.get("metrics", {})
    threshold = float(artifact.get("threshold", 0.5))
    ARTIFACT_OK = True
except Exception as exc:  # pragma: no cover
    ARTIFACT_OK = False
    ARTIFACT_ERR = str(exc)
    model = None
    feature_columns = []
    model_name = "-"
    metrics = {}
    threshold = 0.5

# ---------------------------------------------------------------------------
# Kamus label kategorikal (kode angka -> label mudah dibaca)
# ---------------------------------------------------------------------------
COURSE_MAP = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (evening)",
}

APPLICATION_MODE_MAP = {
    1: "Fase 1 — kontingen umum",
    2: "Ordonansi 612/93",
    5: "Fase 1 — kontingen khusus (Azores)",
    7: "Pemegang kursus tinggi lain",
    10: "Ordonansi 854-B/99",
    15: "Mahasiswa internasional (bachelor)",
    16: "Fase 1 — kontingen khusus (Madeira)",
    17: "Fase 2 — kontingen umum",
    18: "Fase 3 — kontingen umum",
    26: "Ordonansi 533-A/99 b2",
    27: "Ordonansi 533-A/99 b3",
    39: "Usia di atas 23 tahun",
    42: "Transfer",
    43: "Ganti program studi",
    44: "Pemegang diploma spesialisasi teknologi",
    51: "Ganti institusi/program",
    53: "Pemegang diploma siklus pendek",
    57: "Ganti institusi/program (internasional)",
}

PREV_QUAL_MAP = {
    1: "Pendidikan menengah",
    2: "Sarjana muda",
    3: "Gelar",
    4: "Magister",
    5: "Doktor",
    6: "Frekuensi pendidikan tinggi",
    9: "Kelas 12 tidak tamat",
    10: "Kelas 11 tidak tamat",
    12: "Lainnya — kelas 11",
    14: "Kelas 10",
    15: "Kelas 10 tidak tamat",
    19: "Pendidikan dasar siklus 3",
    38: "Pendidikan dasar siklus 2",
    39: "Kursus spesialisasi teknologi",
    40: "Gelar (siklus 1)",
    42: "Kursus teknis tinggi profesional",
    43: "Magister (siklus 2)",
}

MARITAL_MAP = {
    1: "Single",
    2: "Menikah",
    3: "Duda/Janda",
    4: "Cerai",
    5: "Serikat faktual",
    6: "Cerai sah",
}

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🎓 Prediksi Risiko Dropout Mahasiswa</h1>
        <p>Jaya Jaya Institut — gunakan model machine learning untuk mengestimasi
        probabilitas <b>putus kuliah</b> seorang mahasiswa sehingga intervensi dapat
        dilakukan tepat waktu.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not ARTIFACT_OK:
    st.error(
        "Model tidak dapat dimuat. Pastikan `model/dropout_pipeline.joblib` ada. "
        f"Detail: {ARTIFACT_ERR if 'ARTIFACT_ERR' in dir() else 'tidak diketahui'}"
    )
    st.stop()

# ---------------------------------------------------------------------------
# Strip metrik model
# ---------------------------------------------------------------------------
st.markdown(
    f"<div style='background:#0e1117;border:1px solid #262730;border-radius:8px;"
    f"padding:10px 14px;margin-bottom:10px'>"
    f"<span style='color:#8a8d93;font-size:12px'>MODEL</span><br>"
    f"<span style='color:#fafafa;font-size:18px;font-weight:600'>{model_name}</span>"
    f"</div>",
    unsafe_allow_html=True,
)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Recall", f"{metrics.get('Recall', 0):.3f}")
m2.metric("Precision", f"{metrics.get('Precision', 0):.3f}")
m3.metric("ROC-AUC", f"{metrics.get('ROC-AUC', 0):.3f}")
m4.metric("PR-AUC", f"{metrics.get('PR-AUC', 0):.3f}")

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar — form input sesuai MODEL_FEATURES
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📝 Input Data Mahasiswa")
    st.caption("Isi data di bawah (sesuai fitur yang dilatih), lalu klik **Hitung Risiko**.")

    with st.expander("👤 Demografi & Pendaftaran", expanded=True):
        gender = st.selectbox("Jenis Kelamin", [0, 1],
                              format_func=lambda v: "Perempuan" if v == 0 else "Laki-laki")
        marital = st.selectbox("Status Pernikahan", list(MARITAL_MAP.keys()),
                               format_func=lambda v: MARITAL_MAP[v])
        age = st.number_input("Usia saat enrollment", 17, 70, 20, 1)
        course = st.selectbox("Program Studi", list(COURSE_MAP.keys()),
                              format_func=lambda v: COURSE_MAP[v])
        app_mode = st.selectbox("Mode Pendaftaran", list(APPLICATION_MODE_MAP.keys()),
                                format_func=lambda v: APPLICATION_MODE_MAP[v])
        daytime = st.selectbox("Waktu Kuliah", [1, 0],
                               format_func=lambda v: "Siang" if v == 1 else "Malam")
        prev_qual = st.selectbox("Kualifikasi Sebelumnya", list(PREV_QUAL_MAP.keys()),
                                 format_func=lambda v: PREV_QUAL_MAP[v])
        displaced = st.selectbox("Displaced (pindah domisili)", [0, 1],
                                 format_func=lambda v: "Tidak" if v == 0 else "Ya")

    with st.expander("💰 Sosial-Ekonomi", expanded=True):
        tuition = st.selectbox("Status Pembayaran SPP", [1, 0],
                               format_func=lambda v: "Lunas" if v == 1 else "Belum lunas")
        debtor = st.selectbox("Berhutang", [0, 1],
                              format_func=lambda v: "Tidak" if v == 0 else "Ya")
        scholarship = st.selectbox("Penerima Beasiswa", [0, 1],
                                   format_func=lambda v: "Tidak" if v == 0 else "Ya")
        admission_grade = st.number_input("Nilai masuk (Admission grade)", 0.0, 200.0, 120.0, 1.0)

    with st.expander("📚 Performa Semester 1", expanded=True):
        s1_enr = st.number_input("Kredit diambil (sem 1)", 0, 30, 6, 1)
        s1_appr = st.number_input("Kredit lulus (sem 1)", 0, 30, 5, 1)
        s1_eval = st.number_input("Jumlah evaluasi (sem 1)", 0, 60, 8, 1)
        s1_grade = st.number_input("Rata-rata nilai sem 1", 0.0, 20.0, 10.0, 0.5)

    with st.expander("📚 Performa Semester 2", expanded=True):
        s2_enr = st.number_input("Kredit diambil (sem 2)", 0, 30, 6, 1)
        s2_appr = st.number_input("Kredit lulus (sem 2)", 0, 30, 5, 1)
        s2_eval = st.number_input("Jumlah evaluasi (sem 2)", 0, 60, 8, 1)
        s2_grade = st.number_input("Rata-rata nilai sem 2", 0.0, 20.0, 10.0, 0.5)

    st.markdown("")
    hitung = st.button("🔮 Hitung Risiko Dropout", use_container_width=True)

# ---------------------------------------------------------------------------
# Susun baris fitur (nama & urutan persis seperti MODEL_FEATURES)
# ---------------------------------------------------------------------------
def build_input_row() -> pd.DataFrame:
    row = {
        "Gender": gender,
        "Marital_status": marital,
        "Course": course,
        "Application_mode": app_mode,
        "Daytime_evening_attendance": daytime,
        "Previous_qualification": prev_qual,
        "Debtor": debtor,
        "Tuition_fees_up_to_date": tuition,
        "Scholarship_holder": scholarship,
        "Displaced": displaced,
        "Age_at_enrollment": age,
        "Admission_grade": admission_grade,
        "Curricular_units_1st_sem_enrolled": s1_enr,
        "Curricular_units_1st_sem_approved": s1_appr,
        "Curricular_units_1st_sem_grade": s1_grade,
        "Curricular_units_1st_sem_evaluations": s1_eval,
        "Curricular_units_2nd_sem_enrolled": s2_enr,
        "Curricular_units_2nd_sem_approved": s2_appr,
        "Curricular_units_2nd_sem_grade": s2_grade,
        "Curricular_units_2nd_sem_evaluations": s2_eval,
    }
    df = pd.DataFrame([row])
    # urutan kolom = urutan yang dipakai saat training
    return df[feature_columns]


# Cek kesesuaian fitur dengan model.feature_names_in_
expected = list(getattr(model, "feature_names_in_", []))
if expected and set(expected) != set(feature_columns):
    st.warning(
        "⚠️ Ketidaksesuaian fitur antara form dan model. "
        f"Model mengharapkan {len(expected)} fitur, form menyediakan {len(feature_columns)}."
    )

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["🎯 Hasil Prediksi", "📊 Faktor Terpenting", "ℹ️ Tentang Model"])

with tab1:
    st.subheader("Hasil Prediksi Risiko Dropout")
    if hitung:
        input_df = build_input_row()
        proba = float(model.predict_proba(input_df)[:, 1][0])
        pred_label = "Dropout" if proba >= threshold else "Not Dropout"

        if proba >= 0.60:
            cls, badge, kat = "risk-high", "RISIKO TINGGI", "tinggi"
        elif proba >= 0.30:
            cls, badge, kat = "risk-medium", "RISIKO SEDANG", "sedang"
        else:
            cls, badge, kat = "risk-low", "RISIKO RENDAH", "rendah"

        st.markdown(
            f"""
            <div class="risk-box {cls}">
                <div class="risk-label">Kategori Risiko</div>
                <div class="risk-badge">{badge}</div>
                <div class="risk-prob">Probabilitas dropout: {proba:.1%}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        c1.metric("Prediksi model (threshold {:.2f})".format(threshold), pred_label)
        c2.metric("Probabilitas dropout", f"{proba:.1%}")

        st.markdown("#### 💡 Rekomendasi Intervensi")
        reko = []
        if tuition == 0:
            reko.append("💳 **Tunggakan SPP** — tawarkan skema keringanan/cicilan pembayaran.")
        if scholarship == 0:
            reko.append("🎓 **Belum penerima beasiswa** — pertimbangkan usulan beasiswa.")
        if s1_appr == 0 or (s1_enr > 0 and s1_appr / s1_enr < 0.5):
            reko.append("📚 **Rasio kelulusan semester 1 rendah** — ikutkan tutorial/remedial.")
        if s2_appr == 0 or (s2_enr > 0 and s2_appr / s2_enr < 0.5):
            reko.append("📚 **Rasio kelulusan semester 2 rendah** — bimbingan akademik intensif.")
        if debtor == 1:
            reko.append("💬 **Berhutang** — rujuk ke konseling keuangan.")
        if age >= 26:
            reko.append("🧑‍🏫 **Mahasiswa dewasa** — tawarkan jadwal fleksibel & mentoring.")
        if not reko:
            reko.append("✅ Risiko relatif rendah — pemantauan rutin saja.")
        for r in reko:
            st.markdown(f"- {r}")
    else:
        st.info("Isi form di sidebar lalu klik **🔮 Hitung Risiko Dropout**.")

with tab2:
    st.subheader("Faktor yang Paling Berkontribusi pada Prediksi")
    st.caption("Permutation importance pada pipeline (PR-AUC) — dihitung di notebook.")
    # Tampilkan fitur penting secara statis (dari hasil notebook)
    fitur_imp = [
        ("Curricular_units_2nd_sem_approved", 0.263),
        ("Curricular_units_1st_sem_approved", 0.084),
        ("Curricular_units_2nd_sem_enrolled", 0.051),
        ("Curricular_units_1st_sem_enrolled", 0.030),
        ("Tuition_fees_up_to_date", 0.021),
        ("Curricular_units_2nd_sem_grade", 0.013),
        ("Course", 0.008),
        ("Debtor", 0.003),
    ]
    imp_df = pd.DataFrame(fitur_imp, columns=["Fitur", "Importance"])
    imp_df["Importance_pct"] = imp_df["Importance"] * 100
    # Label ringkas agar tidak terpotong di sumbu Y
    label_peta = {
        "Curricular_units_2nd_sem_approved": "Kredit lulus sem 2",
        "Curricular_units_1st_sem_approved": "Kredit lulus sem 1",
        "Curricular_units_2nd_sem_enrolled": "Kredit ambil sem 2",
        "Curricular_units_1st_sem_enrolled": "Kredit ambil sem 1",
        "Tuition_fees_up_to_date": "Status SPP",
        "Curricular_units_2nd_sem_grade": "Nilai rata sem 2",
        "Course": "Program studi",
        "Debtor": "Status hutang",
    }
    imp_df["Label"] = imp_df["Fitur"].map(label_peta)

    chart = (
        alt.Chart(imp_df)
        .mark_bar(color="#e74c3c")
        .encode(
            x=alt.X("Importance_pct:Q", title="Importance (%)"),
            y=alt.Y(
                "Label:N",
                sort=alt.EncodingSortField(field="Importance", order="descending"),
                title=None,
            ),
            tooltip=[
                alt.Tooltip("Fitur:N", title="Fitur"),
                alt.Tooltip("Importance_pct", title="Importance (%)"),
            ],
        )
        .properties(height=360)
    )
    st.altair_chart(chart, use_container_width=True)
    st.caption(
        "Semakin tinggi importance, semakin besar kontribusi fitur terhadap performa model. "
        "Nilai diambil dari permutation importance (PR-AUC) pada pipeline di notebook."
    )

with tab3:
    st.subheader("Tentang Model")
    st.markdown(f"- **Model:** {model_name}")
    st.markdown(f"- **Jumlah fitur:** {len(feature_columns)}")
    st.markdown(f"- **Threshold keputusan:** {threshold:.2f}")
    st.markdown("**Metrik pada data uji (kelas Dropout):**")
    metrik_rows = "\n".join(f"| {k} | {v} |" for k, v in metrics.items())
    st.markdown(
        f"""
| Metrik | Nilai |
|---|---|
{metrik_rows}
"""
    )
    st.caption(
        "Model dilatih hanya pada mahasiswa berstatus Dropout & Graduate. "
        "Mahasiswa Enrolled diprediksi terpisah sebagai daftar prioritas."
    )
