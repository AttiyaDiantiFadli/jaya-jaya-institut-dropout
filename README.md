# Proyek Akhir: Menyelesaikan Permasalahan Institusi Pendidikan

## Jaya Jaya Institut — Prediksi Risiko Dropout Mahasiswa

> **Disusun oleh:** Attiya Dianti Fadli
> **Tujuan:** Menekan tingkat *dropout* mahasiswa Jaya Jaya Institut melalui solusi berbasis data.

---

## Business Understanding

### Latar Belakang Bisnis

**Jaya Jaya Institut** adalah institusi pendidikan tinggi yang berdiri sejak tahun 2000
dengan reputasi baik dan banyak alumni sukses. Meski demikian, institusi menghadapi
masalah serius: **tingkat *dropout* (putus kuliah) mahasiswa yang tinggi**.

Dari dataset yang tersedia, masalah ini nyata dan signifikan:

| Status | Jumlah Mahasiswa | Persentase |
|---|---|---|
| Graduate | 2.209 | 49,9% |
| **Dropout** | **1.421** | **32,1%** |
| Enrolled | 794 | 17,9% |

Artinya **hampir 1 dari 3 mahasiswa berakhir *dropout*** — angka yang sangat tinggi
untuk institusi pendidikan tinggi.

### Permasalahan Bisnis

*Dropout* merugikan institusi dari beberapa sisi sekaligus:

1. **Reputasi & akreditasi** — tingkat kelulusan rendah menurunkan daya tarik kampus.
2. **Pendapatan** — kehilangan *tuition fee* dan *lifetime value* alumni.
3. **Efisiensi operasional** — investasi pada fasilitas & pengajaran menjadi *wasted cost*.
4. **Kontribusi sosial** — gagal merealisasikan misi peningkatan taraf pendidikan.

**Pertanyaan bisnis utama:** *Faktor apa saja yang paling berkaitan dengan tingkat
dropout mahasiswa, dan bagaimana cara memprediksi risiko dropout sedini mungkin agar
institusi dapat melakukan intervensi tepat waktu?*

### Cakupan Proyek

**Dalam cakupan (In-Scope):**
1. Eksplorasi data (EDA) untuk mengidentifikasi faktor utama yang berkaitan dengan dropout.
2. Membangun model machine learning klasifikasi biner: `Dropout` vs `Graduate`.
3. Membuat *prototype* Streamlit untuk prediksi risiko per mahasiswa.
4. Membuat dashboard monitoring performa mahasiswa (Metabase).
5. Menyusun rekomendasi action items berbasis data.

**Di luar cakupan (Out-of-Scope):**
- Perbaikan kualitas data (dataset sudah bersih, tanpa *missing value*).
- Implementasi sistem produksi penuh (SLA, *high availability*).
- Uji kausalitas formal (eksperimen kebijakan).

### Persiapan

**Sumber data:**

[Students' Performance Dataset — dicodingacademy/dicoding_dataset (students_performance)](https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance)

Dataset berisi **4.424 mahasiswa × 37 kolom**, mencakup:

- **Demografi** — `Gender`, `Age_at_enrollment`, `Marital_status`, `Nacionality`.
- **Sosial-ekonomi** — `Scholarship_holder`, `Tuition_fees_up_to_date`, `Debtor`,
  `Mothers_occupation`, `Fathers_occupation`.
- **Akademik** — `Admission_grade`, `Previous_qualification_grade`,
  `Curricular_units_*_sem_*` (kredit diambil/lulus/evaluasi/nilai, semester 1 & 2).
- **Makroekonomi** — `Unemployment_rate`, `Inflation_rate`, `GDP`.
- **Target** — `Status` ∈ {`Graduate`, `Dropout`, `Enrolled`}.

### Setup Environment

Proyek ini dikembangkan dengan **Python 3.12** (versi library dipin persis di
`requirements.txt`).

```bash
# 1) Buat virtual environment
python -m venv myenv
# Windows:
myenv\Scripts\activate
# macOS/Linux:
# source myenv/bin/activate

# 2) Install seluruh dependensi (versi persis sesuai requirements.txt)
pip install -r requirements.txt

# 3) Jalankan Jupyter Notebook (analisis & training model)
jupyter notebook notebook.ipynb
# — atau jalankan ulang otomatis dari terminal:
# jupyter nbconvert --to notebook --execute --inplace notebook.ipynb

# 4) Jalankan prototype Streamlit
streamlit run app.py
```

> **Catatan dataset:** `data.csv` disertakan dalam folder submission agar notebook dan
> aplikasi bisa dijalankan langsung tanpa mengunduh ulang.

---

## Data Understanding (Ringkasan)

Notebook `notebook.ipynb` memuat eksplorasi lengkap (bagian 3.1–3.6). Ringkasan temuan:

| Faktor | Kelompok | Dropout Rate |
|---|---|---|
| **Status SPP** | Belum lunas | **86,6%** |
| **Status SPP** | Lunas | 24,7% |
| **Rasio Kredit Lulus** | 0–20% | **81,4%** |
| **Rasio Kredit Lulus** | 80–100% | **7,7%** |
| **Beasiswa** | Non-penerima | 38,7% |
| **Beasiswa** | Penerima | 12,2% |
| **Hutang** | Berhutang | 62,0% |
| **Hutang** | Tidak berhutang | 28,3% |
| **Usia** | 26–35 tahun | **57,6%** |
| **Usia** | 17–20 tahun | 21,2% |
| **Gender** | Laki-laki | 45,1% |
| **Gender** | Perempuan | 25,1% |
| **Program studi** | Biofuel Production Technologies | **66,7%** |
| **Program studi** | Nursing | **15,4%** |
| **Faktor makroekonomi** | Unemployment / Inflation / GDP | \|r\| < 0,05 (tidak berarti) |

Uji chi-square: status SPP (p = 1,47×10⁻¹⁷⁹), beasiswa (p = 9,59×10⁻⁹⁰),
hutang (p = 4,86×10⁻⁵⁷), program studi (p = 2,32×10⁻⁹⁷) — semuanya signifikan
(p < 0,001).

**Kesimpulan:** dua *lever* terkuat adalah **status keuangan** (pembayaran SPP,
beasiswa) dan **performa akademik awal** (rasio kelulusan kredit).

---

## Business Dashboard

Dashboard monitoring dibuat menggunakan **Metabase** dan menampilkan **21 kartu**
(4 KPI, 14 chart, 2 tabel, 1 tabel filterable):

![Dashboard Jaya Jaya Institut](attiya_dianti_fadli-dashboard.png)

### Isi Dashboard

**Filter interaktif (di atas dashboard):**

| Filter | Pilihan |
|---|---|
| **Program Studi** | 17 program studi (label dari kode `Course`, mis. *Nursing*, *Management*…) |
| **Waktu Kuliah** | Siang / Malam |

Filter mengikat **tabel Daftar Mahasiswa** serta **2 kartu KPI filterable**
(*Total Mahasiswa (Filter)*, *Dropout Rate % (Filter)*).

**Baris KPI (angka ringkas):**

| KPI | Nilai |
|---|---|
| Total Mahasiswa | 4.424 |
| Dropout Rate (%) | **32,1%** |
| Jumlah Mahasiswa Dropout | 1.421 |
| SPP Belum Lunas | 528 |

**Visualisasi utama:**

1. **Distribusi Status** — komposisi Graduate / Dropout / Enrolled (warna: merah = Dropout, biru = Graduate, kuning = Enrolled) + tabel *Rincian Status Mahasiswa* (jumlah & %).
2. **Dropout vs SPP** — *belum lunas* 86,6% vs *lunas* 24,7%.
3. **Dropout vs Beasiswa** — non-beasiswa 38,7% vs penerima 12,2%.
4. **Dropout per Rasio Kredit** — tren menurun tajam (81,4% → 7,7%).
5. **Dropout per Kelompok Usia** — mahasiswa dewasa (26–35) tertinggi (57,6%).
6. **Dropout per Program Studi** — 17 program studi, diurutkan dari tertinggi (66,7% → 15,4%).
7. **Rata-rata Nilai per Status** (semester 1 & 2).
8. **Rata-rata Kredit Lulus** per status.
9. **Dropout vs Status Hutang** — berhutang 62,0% vs tidak berhutang 28,3%.
10. **Dropout per Gender** — laki-laki 45,1% vs perempuan 25,1%.
11. **Distribusi Risk Band** — segmentasi risiko Rendah/Sedang/Tinggi (basis probabilitas model).
12. **Distribusi Nilai Sem 1** — sebaran band nilai rata-rata semester 1.
13. **Dropout per Waktu Kuliah** — malam 42,9% vs siang 30,8%.
14. **Ringkasan Faktor** — perbandingan proporsi dropout kategori bermasalah vs pembanding (bar 2 seri).
15. **Daftar Mahasiswa (Filterable)** — tabel detail yang bisa difilter.

**Definisi Risk Band:** segmentasi berdasarkan probabilitas dropout dari model
*Logistic Regression* — **Rendah < 30%**, **Sedang 30–60%**, **Tinggi ≥ 60%**
(skornya mencakup semua mahasiswa, in-sample).

### Cara Mengakses Dashboard (Metabase)

**Kredensial Metabase (wajib dicantumkan):**

| Field | Value |
|---|---|
| **Email** | `root@mail.com` |
| **Password** | `root123` |

**Menjalankan Metabase dari `metabase.db.mv.db`:**

```bash
# 1) Buat folder data lokal
mkdir metabase_data

# 2) Salin database aplikasi (students.db) ke folder data
copy students.db metabase_data\students.db          # Windows
# cp students.db metabase_data/students.db           # macOS/Linux

# 3) Salin database Metabase (state dashboard) ke dalam folder data
copy metabase.db.mv.db metabase_data\metabase.db\metabase.db.mv.db
# mkdir -p metabase_data/metabase.db && cp metabase.db.mv.db metabase_data/metabase.db/   # macOS/Linux

# 4) Jalankan container Metabase (image dipin)
docker run -d --name metabase \
  -p 3000:3000 \
  -v "%cd%\metabase_data:/data" \
  -e MB_DB_FILE=/data/metabase.db \
  metabase/metabase:v0.66.1.2

# macOS/Linux: ganti %cd%\metabase_data dengan $(pwd)/metabase_data

# 5) Buka dashboard di browser
#    http://localhost:3000  → login dengan email/password di atas
#    Dashboard: "Jaya Jaya Institut — Monitoring Performa & Risiko Dropout Mahasiswa"

# (Opsional) Ekspor kembali database Metabase setelah perubahan
docker cp metabase:/data/metabase.db/metabase.db.mv.db ./
```

**Catatan penting:**

- `students.db` adalah **database aplikasi** (SQLite, tabel `students_master`
  berisi 4.424 mahasiswa). Koneksi Metabase menunjuk ke path `/data/students.db`
  di dalam container — karena itu langkah (2) wajib dilakukan.
- `metabase.db.mv.db` adalah **database Metabase** (application database H2) yang
  **sudah berisi seluruh dashboard, card, dan koneksi database SQLite**.
  Anda tidak perlu membuat ulang apa pun — cukup jalankan seperti di atas.
- **Keterangan label kategori**: semua label (program studi, waktu kuliah, dll.) sudah
  dipetakan dari kode dataset UCI ke nama yang mudah dibaca di `students.db`.

> **Alternatif tanpa Docker:** gambar `attiya_dianti_fadli-dashboard.png` pada folder ini
> merupakan screenshot dashboard yang telah dibuat.

### Ringkasan Insight Dashboard

Lihat tabel **Data Understanding (Ringkasan)** di atas — angka dashboard sama persis
dengan hasil notebook (sumbernya sama: tabel `students_master`).

---

## Menjalankan Sistem Machine Learning

Prototype machine learning dibuat menggunakan **Streamlit** dan dapat dijalankan
secara lokal maupun melalui cloud.

### Link Prototype (Streamlit Community Cloud)

> **https://jaya-jaya-institut-dropout-cnymhkmjsjpdrz54bbkb6a.streamlit.app**

*(Masukkan link ini di kolom submission Dicoding.)*

### Menjalankan Secara Lokal

```bash
# 1) Install dependensi
pip install -r requirements.txt

# 2) Jalankan aplikasi
streamlit run app.py

# 3) Buka di browser
#    http://localhost:8501
```

### Deploy ke Streamlit Community Cloud

1. Push folder submission ini ke **repository GitHub publik**
   (repo deploy: `https://github.com/AttiyaDiantiFadli/jaya-jaya-institut-dropout`).
2. Buka [share.streamlit.io](https://share.streamlit.io) → *Sign in with GitHub*.
3. Klik **Create app** → pilih repo, branch, dan `app.py` sebagai *Main file path*.
4. Klik **Deploy** — Streamlit otomatis membaca `requirements.txt`.
5. **PENTING — atur Python version ke 3.12:**
   > Di dashboard Streamlit Cloud → app Anda → **⋮** → **Settings** →
   > **Advanced settings** → **Python version** → pilih **3.12** → **Save** → **Reboot app**.

   Streamlit Cloud default-nya memakai Python 3.14; pada versi itu *wheel* pra-bangun
   untuk `scikit-learn==1.5.1` tidak tersedia sehingga pip akan *build from source*
   (sangat lama / bisa gagal). Dengan Python **3.12**, wheel tersedia sehingga build
   cepat dan model joblib dapat di-load.

**File yang wajib ter-push** (untuk deployment):
`app.py`, `requirements.txt`, dan folder `model/` berisi `dropout_pipeline.joblib`.

### Fitur Prototype

| Fitur | Keterangan |
|---|---|
| **Input data mahasiswa** | 20 fitur sesuai `MODEL_FEATURES` — 10 kategorikal (selectbox berlabel) + 10 numerik. |
| **Prediksi real-time** | Menampilkan probabilitas dropout + kategori risiko (Rendah / Sedang / Tinggi). |
| **Rekomendasi intervensi** | Saran tindakan kontekstual sesuai profil mahasiswa. |
| **Faktor terpenting** | Visualisasi *permutation importance* model. |
| **Info model** | Metrik performa, jumlah fitur, threshold. |
| **UI kustom** | Desain bersih (hero, kartu risiko berwarna, tab rapi). |

### Detail Model

| Aspek | Keterangan |
|---|---|
| **Algoritma** | Logistic Regression (balanced) di dalam `Pipeline` (ColumnTransformer + classifier) |
| **Tipe masalah** | Klasifikasi biner (`Dropout` vs `Graduate`); 794 mahasiswa `Enrolled` disisihkan untuk prediksi |
| **Fitur** | 20 fitur (`MODEL_FEATURES`): 10 kategorikal + 10 numerik; preprocessing (OneHotEncoder + StandardScaler) di dalam Pipeline |
| **Training data** | 3.630 mahasiswa berlabel (Dropout + Graduate), 80% train (2.904) / 20% test (726), *stratified* |
| **Class handling** | `class_weight="balanced"` (kelas tidak seimbang) |
| **Threshold keputusan** | 0,50 (dipilih tanpa bias dari data uji) |
| **Accuracy** | 0,916 |
| **Precision (Dropout)** | 0,868 |
| **Recall (Dropout)** | 0,926 |
| **F1-Score (Dropout)** | 0,896 |
| **ROC-AUC** | **0,9748** |
| **PR-AUC** | **0,9731** |
| **Model size** | 0,003 MB |

**Perbandingan kandidat (CV PR-AUC, StratifiedKFold):**

| Model | PR-AUC (CV) |
|---|---|
| DummyClassifier | 0,3915 ± 0,0008 |
| LogisticRegression (balanced) | **0,9441 ± 0,0046** |
| RandomForest | 0,9391 ± 0,0090 |
| GradientBoosting (default) | 0,9440 ± 0,0090 |
| GradientBoosting (tuned: lr=0.1, max_depth=2, n_estimators=300) | 0,9437 ± 0,0081 |

**Model terpilih: LogisticRegression (balanced)** — PR-AUC CV tertinggi dan
selisih tipis dengan GradientBoosting (0,9441 vs 0,9437) sehingga dipilih model yang
lebih sederhana & interpretabel.

**Permutation importance (PR-AUC) — fitur teratas:**

| Fitur | Importance |
|---|---|
| Curricular_units_2nd_sem_approved | 0,263 |
| Curricular_units_1st_sem_approved | 0,084 |
| Curricular_units_2nd_sem_enrolled | 0,051 |
| Curricular_units_1st_sem_enrolled | 0,030 |
| Tuition_fees_up_to_date | 0,021 |
| Curricular_units_2nd_sem_grade | 0,013 |
| Course | 0,008 |

**Prediksi mahasiswa Enrolled (794):**

| Band probabilitas | Jumlah |
|---|---|
| ≥ 0,50 (prioritas tinggi) | **447** |
| 0,30–0,50 | 146 |
| < 0,30 | 201 |

### Struktur Folder Submission

```
submission
├── model/
│   └── dropout_pipeline.joblib        # pipeline terlatih (preprocessing + classifier)
├── notebook.ipynb                     # notebook (sudah dijalankan, 27 code cell)
├── app.py                             # prototype Streamlit
├── README.md                          # dokumen ini
├── attiya_dianti_fadli-dashboard.png  # screenshot dashboard
├── metabase.db.mv.db                  # database Metabase (dashboard + 21 cards)
├── requirements.txt                   # dependensi (versi dipin persis)
├── data.csv                           # dataset (untuk menjalankan ulang notebook)
└── students.db                        # database SQLite aplikasi (tabel students_master)
```

---

## Conclusion

Proyek ini berhasil menjawab pertanyaan bisnis Jaya Jaya Institut dan membangun solusi
prediktif yang siap digunakan.

### Temuan Kunci (EDA + Modeling)

| Temuan | Bukti | Dampak Bisnis |
|---|---|---|
| **Tunggakan SPP adalah sinyal dropout terkuat** | `Tuition_fees_up_to_date = 0` → **86,6%** dropout | Program keringanan SPP = *lever* tertinggi |
| **Rasio kelulusan kredit adalah prediktor terkuat** | Rasio ≤20% → 81,4%; ≥80% → 7,7% | *Early warning* setelah semester 1 |
| **Beasiswa melindungi** | Penerima 12,2% vs non-penerima 38,7% | Perluas beasiswa ke mahasiswa berisiko |
| **Hutang meningkatkan risiko** | Berhutang 62,0% vs tidak 28,3% | Program konseling keuangan |
| **Mahasiswa dewasa paling berisiko** | Usia 26–35 → 57,6% dropout | Jadwal kuliah fleksibel |
| **Faktor makroekonomi tidak berarti** | \|r\| < 0,05 | Fokus ke faktor institusional |
| **Program studi berbeda signifikan** | 66,7% (Biofuel) vs 15,4% (Nursing); chi-square p < 0,001 | Prioritisasi intervensi per prodi |

### Solusi yang Dihasilkan

1. **Model Machine Learning** — Logistic Regression (balanced) dalam `Pipeline` dengan
   **ROC-AUC 0,9748**, **PR-AUC 0,9731**, **Recall 0,926**, **Precision 0,868**,
   **F1 0,896** — mampu mengidentifikasi mahasiswa berisiko tinggi sebelum dropout.
2. **Prototype Streamlit** — UI interaktif untuk memprediksi risiko per mahasiswa
   (input profil → probabilitas + rekomendasi intervensi).
3. **Dashboard Metabase** — 21 kartu (KPI, chart, tabel) + filter interaktif
   Program Studi / Waktu Kuliah untuk memonitor performa siswa secara berkala.
4. **Action items** — rekomendasi strategi intervensi berbasis data (di bawah).

### Batasan & Pengembangan Lanjut

- **Data statis** — model perlu *retraining* berkala agar tetap terkalibrasi.
- **Korelasi ≠ kausalitas** — hubungan kuat (mis. beasiswa) belum tentu *causal*;
  perlu uji kebijakan (A/B program).
- **Bias potensi** — variabel `Gender` dapat menimbulkan isu *fairness*;
  perlu *fairness audit* sebelum keputusan sensitif.
- **Data uji 726 siswa**; status `Enrolled` belum final — prediksi mereka adalah estimasi.
- **Pengembangan**: (1) *learning-to-rank* untuk prioritisasi intervensi,
  (2) *survival analysis* untuk waktu dropout, (3) integrasi LMS untuk *real-time*.

---

## Rekomendasi Action Items

**Priority 1 — Immediate (0–3 bulan):**

- **Bangun Early Warning System.** Kirim notifikasi ke (*academic advisor*) setiap
  mahasiswa dengan `approved_ratio_sem1 < 50%` **atau** `Tuition_fees_up_to_date = 0`.
  Rasio kelulusan ≤20% berasosiasi dengan dropout 81,4%.
- **Daftar Mahasiswa Berisiko.** Gunakan model untuk memberi *ranking* seluruh mahasiswa;
  fokuskan intervensi pada **447 mahasiswa Enrolled** yang diprediksi berisiko tinggi
  (probabilitas ≥ 0,50).

**Priority 2 — Short Term (3–6 bulan):**

- **Program Keringanan SPP.** Untuk mahasiswa dengan tunggakan — *belum lunas* = 86,6% dropout.
  Tawarkan cicilan fleksibel atau keringanan.
- **Perluasan Beasiswa.** Perluas beasiswa ke mahasiswa berisiko tinggi
  (menutup gap 38,7% → 12,2%).
- **Tutorial / Remedial.** Untuk mahasiswa dengan rasio kelulusan < 50%.

**Priority 3 — Medium Term (6–12 bulan):**

- **Program Mentoring Mahasiswa Dewasa.** Mahasiswa usia 26–35 (dropout 57,6%) —
  jadwal kuliah fleksibel untuk yang bekerja.
- **Monitoring Dashboard Rutin.** Update bulanan (KPI + risk band) — sudah tersedia
  dalam dashboard Metabase (gunakan filter Program Studi/Waktu Kuliah).
- **Pilot Kebijakan.** Lakukan *pilot* intervensi pada 1 program studi untuk validasi
  kausal sebelum scaling.

**Priority 4 — Structural (12 bulan+):**

- **Retraining Model Setiap Semester.** Jaga performa model dengan data terbaru.
- **Fairness Audit.** Periksa bias `Gender`/usia sebelum keputusan otomatis berskala.
- **Integrasi LMS.** Hubungkan data *real-time* dari LMS agar *early warning* lebih cepat.
- **Konseling Keuangan.** Program khusus untuk mahasiswa berhutang (dropout 62%).

---

### Kontak & Link

- **GitHub:** https://github.com/AttiyaDiantiFadli
- **Repo deploy (Streamlit):** https://github.com/AttiyaDiantiFadli/jaya-jaya-institut-dropout
- **Streamlit Cloud:** https://jaya-jaya-institut-dropout-cnymhkmjsjpdrz54bbkb6a.streamlit.app

---

*- Proyek Akhir: Menyelesaikan Permasalahan Institusi Pendidikan — Jaya Jaya Institut -*
