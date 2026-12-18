# -*- coding: utf-8 -*-
"""
Jaya Jaya Institut — Prototype Prediksi Risiko Dropout Mahasiswa
=================================================================

Aplikasi Streamlit untuk memprediksi probabilitas dropout seorang mahasiswa
berdasarkan data demografi, sosial-ekonomi, dan performa akademik semester awal.

Jalankan secara lokal:
    streamlit run app.py
"""

import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Konfigurasi halaman
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Jaya Jaya Institut — Prediksi Risiko Dropout",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — tampilan bersih & profesional
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Font & spacing */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",
                     "Helvetica Neue", Arial, sans-serif;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1250px;
    }
    /* Hero header */
    .hero {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem 2.2rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 1.6rem;
        box-shadow: 0 8px 24px rgba(30, 60, 114, 0.22);
    }
    .hero h1 {
        margin: 0 0 .35rem 0;
        font-size: 1.95rem;
        font-weight: 700;
        letter-spacing: -.02em;
    }
    .hero p {
        margin: 0;
        font-size: 1rem;
        opacity: .92;
        line-height: 1.5;
    }
    /* Section card */
    .card {
        background: #ffffff;
        border: 1px solid #e6e9ef;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 10px rgba(16, 24, 40, .04);
    }
    .card-title {
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .09em;
        text-transform: uppercase;
        color: #6b7280;
        margin-bottom: .15rem;
    }
    .card-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #111827;
    }
    /* Risk badge */
    .risk-box {
        border-radius: 16px;
        padding: 1.6rem 1.8rem;
        text-align: center;
        margin-bottom: 1rem;
        border: 2px solid transparent;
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
    /* Sidebar */
    section[data-testid="stSidebar"] { background: #f7f9fc; }
    section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: .4rem; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px 9px 0 0;
        padding: .55rem 1.05rem;
        font-weight: 600;
    }
    /* Buttons */
    .stButton > button {
        width: 100%;
        border-radius: 10px;
        font-weight: 600;
        padding: .62rem 1rem;
        background: #1e3c72;
        color: white;
        border: none;
        transition: background .15s ease;
    }
    .stButton > button:hover { background: #2a5298; }
    .stDownloadButton > button { width: 100%; border-radius: 10px; font-weight: 600; }
    /* Hide default footer/menu */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    .divider { height: 1px; background: #e6e9ef; margin: .9rem 0; border: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Load model artifact
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "dropout_model.joblib")


@st.cache_resource(show_spinner=False)
def load_artifact(path: str):
    return joblib.load(path)


try:
    artifact = load_artifact(MODEL_PATH)
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]
    model_name = artifact.get("model_name", "Model")
    metrics = artifact.get("metrics", {})
    ARTIFACT_OK = True
except Exception as exc:  # pragma: no cover
    ARTIFACT_OK = False
    ARTIFACT_ERR = str(exc)
    model = None
    feature_columns = []
    model_name = "-"
    metrics = {}


# ---------------------------------------------------------------------------
# Helper: bangun baris fitur dari input form
# ---------------------------------------------------------------------------
def build_feature_row(p: dict) -> pd.DataFrame:
    """Ubah dictionary input user menjadi DataFrame 1 baris dengan kolom
    yang sama persis seperti saat training (termasuk feature engineering)."""

    row = {
        # --- Demografi ---
        "Marital_status": p["marital_status"],
        "Gender": p["gender"],
        "Age_at_enrollment": p["age"],
        "Displaced": p["displaced"],
        # --- Sosial-ekonomi ---
        "Debtor": p["debtor"],
        "Tuition_fees_up_to_date": p["tuition_uptodate"],
        "Scholarship_holder": p["scholarship"],
        # --- Administratif / akademik awal ---
        "Application_mode": p["application_mode"],
        "Application_order": p["application_order"],
        "Course": p["course"],
        "Daytime_evening_attendance": p["daytime"],
        "Previous_qualification": p["prev_qualification"],
        "Previous_qualification_grade": p["prev_qualification_grade"],
        "Admission_grade": p["admission_grade"],
        "Mothers_qualification": p["mothers_qualification"],
        "Fathers_qualification": p["fathers_qualification"],
        "Mothers_occupation": p["mothers_occupation"],
        "Fathers_occupation": p["fathers_occupation"],
        # --- Paket kredit semester 1 ---
        "Curricular_units_1st_sem_credited": p["cu1_credited"],
        "Curricular_units_1st_sem_enrolled": p["cu1_enrolled"],
        "Curricular_units_1st_sem_evaluations": p["cu1_evaluations"],
        "Curricular_units_1st_sem_approved": p["cu1_approved"],
        "Curricular_units_1st_sem_grade": p["cu1_grade"],
        "Curricular_units_1st_sem_without_evaluations": p["cu1_without_eval"],
        # --- Paket kredit semester 2 ---
        "Curricular_units_2nd_sem_credited": p["cu2_credited"],
        "Curricular_units_2nd_sem_enrolled": p["cu2_enrolled"],
        "Curricular_units_2nd_sem_evaluations": p["cu2_evaluations"],
        "Curricular_units_2nd_sem_approved": p["cu2_approved"],
        "Curricular_units_2nd_sem_grade": p["cu2_grade"],
        "Curricular_units_2nd_sem_without_evaluations": p["cu2_without_eval"],
        # --- Makroekonomi ---
        "Unemployment_rate": p["unemployment"],
        "Inflation_rate": p["inflation"],
        "GDP": p["gdp"],
    }

    # ------------------------------------------------------------------
    # Feature engineering — HARUS identik dengan notebook (Section 5.2)
    # ------------------------------------------------------------------
    for sem_num, sem_label in ((1, "1st"), (2, "2nd")):
        enrolled = row[f"Curricular_units_{sem_label}_sem_enrolled"]
        approved = row[f"Curricular_units_{sem_label}_sem_approved"]
        wo_eval = row[f"Curricular_units_{sem_label}_sem_without_evaluations"]

        ratio = (approved / enrolled) if enrolled > 0 else 0.0
        row[f"approved_ratio_{sem_label}_sem"] = float(np.clip(ratio, 0, 1))
        no_eval_ratio = (wo_eval / enrolled) if enrolled > 0 else 0.0
        row[f"no_eval_ratio_{sem_label}_sem"] = float(np.clip(no_eval_ratio, 0, 1))

    total_approved = (
        row["Curricular_units_1st_sem_approved"] + row["Curricular_units_2nd_sem_approved"]
    )
    total_enrolled = (
        row["Curricular_units_1st_sem_enrolled"] + row["Curricular_units_2nd_sem_enrolled"]
    )
    row["total_approved"] = total_approved
    row["total_enrolled"] = total_enrolled
    row["total_approved_ratio"] = (
        float(np.clip(total_approved / total_enrolled, 0, 1)) if total_enrolled > 0 else 0.0
    )
    row["avg_grade"] = (
        row["Curricular_units_1st_sem_grade"] + row["Curricular_units_2nd_sem_grade"]
    ) / 2
    row["zero_approved_sem1"] = int(row["Curricular_units_1st_sem_approved"] == 0)
    row["total_evaluations"] = (
        row["Curricular_units_1st_sem_evaluations"]
        + row["Curricular_units_2nd_sem_evaluations"]
    )

    df_row = pd.DataFrame([row])

    # Pastikan urutan kolom persis sama dengan saat training
    for col in feature_columns:
        if col not in df_row.columns:
            df_row[col] = 0
    df_row = df_row[feature_columns]

    return df_row


def risk_category(prob: float):
    """Kembalikan (kategori, css_class) berdasarkan probabilitas dropout."""
    if prob >= 0.60:
        return "RISIKO TINGGI", "risk-high"
    if prob >= 0.30:
        return "RISIKO SEDANG", "risk-medium"
    return "RISIKO RENDAH", "risk-low"


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🎓 Prediksi Risiko Dropout Mahasiswa</h1>
        <p>Jaya Jaya Institut — Gunakan model machine learning untuk mengidentifikasi
        mahasiswa berisiko <b>putus kuliah</b> lebih awal, sehingga intervensi dapat
        dilakukan tepat waktu.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not ARTIFACT_OK:
    st.error(
        "❌ Model tidak dapat dimuat. Pastikan file `model/dropout_model.joblib` tersedia. "
        f"Detail: {ARTIFACT_ERR if 'ARTIFACT_ERR' in dir() else 'tidak diketahui'}"
    )
    st.stop()

# ---------------------------------------------------------------------------
# Model info strip
# ---------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model", model_name.replace("GradientBoosting", "Gradient Boosting").replace("RandomForest", "Random Forest").replace("ExtraTrees", "Extra Trees"))
c2.metric("ROC-AUC", f"{metrics.get('ROC-AUC', 0):.3f}")
c3.metric("Recall (Dropout)", f"{metrics.get('Recall', 0):.3f}")
c4.metric("F1-Score", f"{metrics.get('F1-Score', 0):.3f}")

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar form
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📝 Input Data Mahasiswa")
    st.caption("Isi data mahasiswa di bawah, lalu klik **Hitung Risiko**.")

    with st.expander("🧑 Demografi", expanded=True):
        age = st.number_input("Usia saat enrollment", 17, 70, 20, 1)
        gender = st.selectbox(
            "Jenis Kelamin",
            options=[1, 0],
            format_func=lambda v: "Laki-laki" if v == 1 else "Perempuan",
        )
        marital_status = st.selectbox(
            "Status Pernikahan",
            options=[1, 2, 3, 4, 5, 6],
            format_func=lambda v: {
                1: "Single",
                2: "Menikah",
                3: "Cerai",
                4: "Legally separated",
                5: "Duda",
                6: "Cerai sah",
            }[v],
        )
        displaced = st.selectbox(
            "Displaced (pindah domisili)",
            options=[0, 1],
            format_func=lambda v: "Ya" if v == 1 else "Tidak",
        )

    with st.expander("💰 Sosial-Ekonomi", expanded=True):
        tuition_uptodate = st.selectbox(
            "Status Pembayaran SPP",
            options=[1, 0],
            format_func=lambda v: "Lunas" if v == 1 else "Belum lunas",
        )
        scholarship = st.selectbox(
            "Penerima Beasiswa",
            options=[0, 1],
            format_func=lambda v: "Ya" if v == 1 else "Tidak",
        )
        debtor = st.selectbox(
            "Memiliki Hutang",
            options=[0, 1],
            format_func=lambda v: "Ya" if v == 1 else "Tidak",
        )

    with st.expander("📚 Data Akademik", expanded=True):
        course = st.selectbox(
            "Program Studi",
            options=[
                171, 8014, 9003, 9070, 9085, 9119, 9130, 9147, 9238, 9254,
                9500, 9556, 9670, 9773, 9853, 9991, 33,
            ],
            format_func=lambda v: {
                171: "Biofuel Production Technologies (171)",
                8014: "Animation and Multimedia Design (8014)",
                9003: "Social Service - Evening (9003)",
                9070: "Agronomy (9070)",
                9085: "Communication Design (9085)",
                9119: "Veterinary Nursing (9119)",
                9130: "Informatics Engineering (9130)",
                9147: "Management - Evening (9147)",
                9238: "Social Service (9238)",
                9254: "Tourism (9254)",
                9500: "Nursing (9500)",
                9556: "Oral Hygiene (9556)",
                9670: "Advertising and Marketing Management (9670)",
                9773: "Journalism and Communication (9773)",
                9853: "Basic Education (9853)",
                9991: "Management - Daytime (9991)",
                33: "Technology and Information Management (33)",
            }[v],
        )
        application_mode = st.selectbox(
            "Mode Pendaftaran",
            options=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
            format_func=lambda v: {
                1: "Dekan keputusan (1)", 2: "Ordem dos Estudantes/Rector (2)",
                3: "Proses khusus (3)", 4: "Transfer (4)", 5: "Transfer (internasional) (5)",
                6: "Transfer (semua) (6)", 7: "Transfer (semua, no concurso) (7)",
                8: "Mestrado (8)", 9: "Mestrado (2) (9)", 10: "Mestrado (3) (10)",
                11: "Mestrado (4) (11)", 12: "Reingreso (12)", 13: "Ordem Estudantes (13)",
                14: "Ordem Estudantes (2) (14)", 15: "Ordem Estudantes (3) (15)",
                16: "Ordem Estudantes (4) (16)", 17: "Contingente nacional (17)",
                18: "Transfer (internasional) (18)",
            }[v],
        )
        application_order = st.selectbox(
            "Urutan Pilihan Pendaftaran",
            options=[0, 1, 2, 3, 4, 5, 6, 9],
        )
        daytime = st.selectbox(
            "Kelas Siang/Malam",
            options=[1, 0],
            format_func=lambda v: "Siang" if v == 1 else "Malam",
        )
        prev_qualification = st.selectbox(
            "Kualifikasi Sebelumnya",
            options=[1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            format_func=lambda v: {
                1: "Secondary education (1)", 2: "Higher education (2)",
                3: "Bachelor (3)", 4: "Master (4)", 5: "Doctorate (5)",
                6: "Frequency of higher education (6)", 9: "12th year (9)",
                10: "11th year (10)", 11: "7th year (11)", 12: "2nd cycle (12)",
                13: "Basic (13)", 14: "Technological specialization (14)",
                15: "10th year (15)", 16: "General commerce (16)",
                17: "Basic management (17)", 18: "Advanced management (18)",
                19: "Other (19)",
            }[v],
        )
        prev_qualification_grade = st.slider(
            "Nilai Kualifikasi Sebelumnya", 0.0, 200.0, 130.0, 0.5
        )
        admission_grade = st.slider("Nilai Masuk (Admission Grade)", 0.0, 200.0, 125.0, 0.5)

    with st.expander("👨‍👩‍👧 Pendidikan & Pekerjaan Orang Tua"):
        mothers_qualification = st.number_input(
            "Pendidikan Ibu (kode 1-29)", 1, 29, 19, 1
        )
        fathers_qualification = st.number_input(
            "Pendidikan Ayah (kode 1-34)", 1, 34, 12, 1
        )
        mothers_occupation = st.number_input(
            "Pekerjaan Ibu (kode 1-32)", 1, 32, 5, 1
        )
        fathers_occupation = st.number_input(
            "Pekerjaan Ayah (kode 1-46)", 1, 46, 9, 1
        )

    with st.expander("🎯 Kredit Semester 1", expanded=False):
        cu1_enrolled = st.number_input("Kredit diambil (Sem 1)", 0, 26, 6, 1)
        cu1_approved = st.number_input("Kredit lulus (Sem 1)", 0, 26, 4, 1)
        cu1_evaluations = st.number_input("Jumlah evaluasi (Sem 1)", 0, 45, 6, 1)
        cu1_credited = st.number_input("Kredit dikreditkan (Sem 1)", 0, 26, 0, 1)
        cu1_without_eval = st.number_input("Tanpa evaluasi (Sem 1)", 0, 15, 0, 1)
        cu1_grade = st.slider("Nilai rata-rata (Sem 1)", 0.0, 20.0, 10.0, 0.1)

    with st.expander("🎯 Kredit Semester 2", expanded=False):
        cu2_enrolled = st.number_input("Kredit diambil (Sem 2)", 0, 23, 6, 1)
        cu2_approved = st.number_input("Kredit lulus (Sem 2)", 0, 20, 4, 1)
        cu2_evaluations = st.number_input("Jumlah evaluasi (Sem 2)", 0, 45, 6, 1)
        cu2_credited = st.number_input("Kredit dikreditkan (Sem 2)", 0, 20, 0, 1)
        cu2_without_eval = st.number_input("Tanpa evaluasi (Sem 2)", 0, 12, 0, 1)
        cu2_grade = st.slider("Nilai rata-rata (Sem 2)", 0.0, 20.0, 10.0, 0.1)

    with st.expander("🌍 Kondisi Makroekonomi"):
        unemployment = st.number_input("Tingkat Pengangguran (%)", 0.0, 30.0, 10.8, 0.1)
        inflation = st.number_input("Inflasi (%)", -5.0, 10.0, 1.4, 0.1)
        gdp = st.number_input("GDP Growth (%)", -10.0, 10.0, 1.74, 0.01)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    hitung = st.button("🔍 Hitung Risiko Dropout", use_container_width=True)
    reset = st.button("↺ Reset", use_container_width=True)

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(
    ["🎯 Hasil Prediksi", "📊 Faktor Terpenting", "ℹ️ Tentang Model"]
)


# ---------------------------------------------------------------------------
# Tab 1 — Hasil Prediksi
# ---------------------------------------------------------------------------
with tab1:
    if hitung:
        params = dict(
            age=age, gender=gender, marital_status=marital_status, displaced=displaced,
            tuition_uptodate=tuition_uptodate, scholarship=scholarship, debtor=debtor,
            course=course, application_mode=application_mode,
            application_order=application_order, daytime=daytime,
            prev_qualification=prev_qualification,
            prev_qualification_grade=prev_qualification_grade,
            admission_grade=admission_grade,
            mothers_qualification=mothers_qualification,
            fathers_qualification=fathers_qualification,
            mothers_occupation=mothers_occupation,
            fathers_occupation=fathers_occupation,
            cu1_enrolled=cu1_enrolled, cu1_approved=cu1_approved,
            cu1_evaluations=cu1_evaluations, cu1_credited=cu1_credited,
            cu1_without_eval=cu1_without_eval, cu1_grade=cu1_grade,
            cu2_enrolled=cu2_enrolled, cu2_approved=cu2_approved,
            cu2_evaluations=cu2_evaluations, cu2_credited=cu2_credited,
            cu2_without_eval=cu2_without_eval, cu2_grade=cu2_grade,
            unemployment=unemployment, inflation=inflation, gdp=gdp,
        )

        X_input = build_feature_row(params)
        proba = float(model.predict_proba(X_input)[0, 1])
        category, css = risk_category(proba)

        st.markdown(
            f"""
            <div class="risk-box {css}">
                <div class="risk-label">Hasil Prediksi</div>
                <div class="risk-badge">{category}</div>
                <div class="risk-prob">Probabilitas Dropout: <b>{proba:.1%}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(min(max(proba, 0.0), 1.0))

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric(
                "Keputusan Binary",
                "DIPREDIKSI DROPOUT" if proba >= 0.5 else "DIPREDIKSI AMAN",
            )
        with col_b:
            st.metric(
                "Rasio Kredit Lulus (Total)",
                f"{float(X_input['total_approved_ratio'].iloc[0]):.1%}",
            )

        st.markdown("#### 💡 Rekomendasi Intervensi")
        recs = []
        if tuition_uptodate == 0:
            recs.append("🚨 **Status SPP belum lunas** — prioritas untuk program keringanan/cicilan pembayaran. Pada dataset ini, 86.6% mahasiswa dengan SPP menunggak berakhir dropout.")
        if scholarship == 0 and proba >= 0.5:
            recs.append("🎓 **Belum menerima beasiswa** — pertimbangkan evaluasi kelayakan beasiswa.")
        if debtor == 1:
            recs.append("💳 **Memiliki hutang** — tawarkan konseling keuangan / akses dukungan ekonomi.")
        if float(X_input["total_approved_ratio"].iloc[0]) < 0.5:
            recs.append("📚 **Rasio kelulusan kredit rendah (<50%)** — daftarkan ke program tutorial/remedial.")
        if age >= 26:
            recs.append("🧑‍🏫 **Usia dewasa (≥26)** — pertimbangkan jadwal kuliah fleksibel & mentoring khusus.")
        if not recs:
            recs.append("✅ Profil relatif aman. Tetap lakukan pemantauan rutin.")

        for r in recs:
            st.markdown(f"- {r}")

        st.caption(
            "⚠️ Prediksi didasarkan pada model statistik dan **bukan** keputusan absolut. "
            "Gunakan sebagai alat bantu prioritisasi, bukan satu-satunya dasar keputusan."
        )
    else:
        st.info(
            "👈 Isi data mahasiswa di sidebar, lalu klik **🔍 Hitung Risiko Dropout** untuk "
            "melihat hasil prediksi beserta rekomendasi intervensi."
        )

        # Tampilkan info ringkas tentang cara pakai
        st.markdown("#### Cara Menggunakan")
        st.markdown(
            """
            1. Buka panel **sidebar** di kiri.
            2. Isi data sesuai profil mahasiswa (usia, status SPP, performa kredit, dst.).
            3. Klik tombol **🔍 Hitung Risiko Dropout**.
            4. Baca hasil **probabilitas dropout**, kategori risiko, dan **rekomendasi intervensi**.

            **Tip:** fitur paling berpengaruh terhadap risiko dropout adalah
            *status pembayaran SPP*, *rasio kelulusan kredit*, *nilai semester*, dan *beasiswa*.
            """
        )


# ---------------------------------------------------------------------------
# Tab 2 — Faktor terpenting
# ---------------------------------------------------------------------------
with tab2:
    st.markdown("#### 🏆 Faktor Paling Berpengaruh Terhadap Dropout")
    try:
        importances = pd.Series(
            model.feature_importances_, index=feature_columns
        ).sort_values(ascending=False).head(15)

        pretty = {
            "total_approved_ratio": "Rasio Kredit Lulus (Total)",
            "approved_ratio_1st_sem": "Rasio Kredit Lulus Semester 1",
            "approved_ratio_2nd_sem": "Rasio Kredit Lulus Semester 2",
            "total_approved": "Total Kredit Lulus",
            "total_enrolled": "Total Kredit Diambil",
            "total_evaluations": "Total Evaluasi",
            "avg_grade": "Nilai Rata-rata Semester",
            "Curricular_units_1st_sem_grade": "Nilai Semester 1",
            "Curricular_units_2nd_sem_grade": "Nilai Semester 2",
            "Curricular_units_1st_sem_approved": "Kredit Lulus Sem 1",
            "Curricular_units_2nd_sem_approved": "Kredit Lulus Sem 2",
            "Cu1_approved_ratio": "Rasio Kredit Lulus Sem 1",
            "no_eval_ratio_1st_sem": "Rasio Tanpa Evaluasi Sem 1",
            "no_eval_ratio_2nd_sem": "Rasio Tanpa Evaluasi Sem 2",
            "Tuition_fees_up_to_date": "Status Lunas SPP",
            "Scholarship_holder": "Penerima Beasiswa",
            "Age_at_enrollment": "Usia Saat Enrollment",
            "Debtor": "Status Hutang",
            "zero_approved_sem1": "Nol Kredit Lulus Sem 1",
            "Admission_grade": "Nilai Masuk",
            "Previous_qualification_grade": "Nilai Kualifikasi Sebelumnya",
            "Gender": "Jenis Kelamin",
            "Course": "Program Studi",
            "Application_mode": "Mode Pendaftaran",
            "Unemployment_rate": "Tingkat Pengangguran",
            "Inflation_rate": "Inflasi",
            "GDP": "GDP Growth",
        }
        labels = [pretty.get(idx, idx) for idx in importances.index]

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 7))
        colors = plt.cm.viridis(np.linspace(0.35, 0.92, len(importances)))[::-1]
        ax.barh(labels[::-1], importances.values[::-1], color=colors[::-1])
        ax.set_title(f"Top 15 Feature Importance — {model_name}", fontweight="bold")
        ax.set_xlabel("Importance")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for i, v in enumerate(importances.values[::-1]):
            ax.text(v + importances.max() * 0.01, i, f"{v:.3f}", va="center", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    except AttributeError:
        st.warning("Model ini tidak menyediakan `feature_importances_`.")

    st.markdown("---")
    st.markdown(
        """
        #### 📌 Insight Kunci dari Analisis
        - **Rasio kelulusan kredit** adalah prediktor terkuat: mahasiswa dengan rasio ≤20%
          memiliki dropout rate **81.4%**, sementara ≥80% hanya **7.7%**.
        - **Tunggakan SPP** (Tuition belum lunas) → dropout rate **86.6%** (vs 24.7%).
        - **Penerima beasiswa** → dropout rate **12.2%** (vs 38.7%).
        - **Usia >25 tahun** saat enrollment → risiko lebih tinggi.
        """
    )


# ---------------------------------------------------------------------------
# Tab 3 — Tentang model
# ---------------------------------------------------------------------------
with tab3:
    st.markdown("#### 🤖 Detail Model")
    st.markdown(
        f"""
        | Aspek | Keterangan |
        |---|---|
        | **Algoritma** | {model_name} |
        | **Tipe masalah** | Klasifikasi biner (`Dropout` vs `Not Dropout`) |
        | **Fitur input** | {len(feature_columns)} fitur (termasuk hasil feature engineering) |
        | **Training data** | 4.424 mahasiswa Jaya Jaya Institut |
        | **Metric — ROC-AUC** | {metrics.get('ROC-AUC', 0):.4f} |
        | **Metric — Recall** | {metrics.get('Recall', 0):.4f} |
        | **Metric — F1-Score** | {metrics.get('F1-Score', 0):.4f} |
        | **Metric — Precision** | {metrics.get('Precision', 0):.4f} |
        | **Metric — Accuracy** | {metrics.get('Accuracy', 0):.4f} |
        """
    )

    st.markdown("#### 🧪 Fitur Hasil Feature Engineering")
    st.markdown(
        """
        Model tidak hanya memakai kolom mentah; kami juga menambahkan fitur turunan:
        - `approved_ratio_1st_sem`, `approved_ratio_2nd_sem` — rasio kredit lulus / kredit diambil.
        - `total_approved`, `total_enrolled`, `total_approved_ratio` — agregat lintas semester.
        - `avg_grade` — rata-rata nilai kedua semester.
        - `zero_approved_sem1` — indikator tidak lulus satupun kredit di semester 1.
        - `no_eval_ratio_1st_sem`, `no_eval_ratio_2nd_sem` — indikator *disengagement*.
        - `total_evaluations` — jumlah evaluasi total.
        """
    )

    st.markdown("#### ⚠️ Batasan & Catatan Etis")
    st.markdown(
        """
        - Model dilatih pada data **historis** dan perlu *retraining* berkala.
        - Korelasi ≠ kausalitas; hasil prediksi tidak membuktikan hubungan sebab-akibat.
        - Prediksi sebaiknya **tidak** dipakai untuk menolak mahasiswa, hanya untuk
          *prioritisasi intervensi* dan bantuan.
        - Perlu *fairness audit* (gender, usia) sebelum dipakai untuk keputusan sensitif.
        """
    )

    st.markdown("#### 📄 Cara Menjalankan Ulang")
    st.code(
        """# 1. Install dependensi
pip install -r requirements.txt

# 2. Jalankan aplikasi Streamlit
streamlit run app.py""",
        language="bash",
    )

st.markdown(
    """
    ---
    <div style="text-align:center;color:#6b7280;font-size:.82rem;padding-top:.6rem;">
        Jaya Jaya Institut · Data Science Project · Model prediksi dropout mahasiswa
    </div>
    """,
    unsafe_allow_html=True,
)
