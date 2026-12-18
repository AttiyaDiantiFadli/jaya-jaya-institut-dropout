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

Dari dataset yang tersedia, benar-benar terkonfirmasi bahwa masalah ini nyata dan signifikan:

| Status | Jumlah Mahasiswa | Persentase |
|---|---|---|
| Graduate | 2.209 | 49,9% |
| **Dropout** | **1.421** | **32,1%** |
| Enrolled | 794 | 17,9% |

Artinya, **hampir 1 dari 3 mahasiswa berakhir *dropout*** — angka yang sangat tinggi
untuk institusi pendidikan tinggi.

### Permasalahan Bisnis

*Dropout* merugikan institusi dari beberapa sisi sekaligus:

1. 🏆 **Reputasi & akreditasi** — tingkat kelulusan rendah menurunkan daya tarik kampus.
2. 💰 **Pendapatan** — kehilangan *tuition fee* dan *lifetime value* alumni.
3. 🏗️ **Efisiensi operasional** — investasi pada fasilitas & pengajaran menjadi *wasted cost*.
4. 🌍 **Kontribusi sosial** — gagal merealisasikan misi peningkatan taraf pendidikan.

**Pertanyaan bisnis utama:** *Faktor apa saja yang paling mempengaruhi tingkat dropout
mahasiswa, dan bagaimana cara memprediksi risiko dropout sedini mungkin agar institusi
dapat melakukan intervensi tepat waktu?*

### Cakupan Proyek

**Dalam cakupan (In-Scope):**
1. Eksplorasi data (EDA) untuk mengidentifikasi faktor utama penyebab dropout.
2. Membangun model machine learning klasifikasi biner: `Dropout` vs `Not Dropout`.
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

Proyek ini dikembangkan dengan Python 3.8. Langkah-langkah menjalankan seluruh proyek:

```bash
# 1) Buat virtual environment (opsional, disarankan)
python -m venv myenv
# Windows:
myenv\Scripts\activate
# macOS/Linux:
# source myenv/bin/activate

# 2) Install seluruh dependensi
pip install -r requirements.txt

# 3) Jalankan Jupyter Notebook (analisis & training model)
jupyter notebook notebook.ipynb

# 4) Jalankan prototype Streamlit
streamlit run app.py
```

> **Catatan dataset:** `data.csv` disertakan dalam folder submission agar notebook dan
> aplikasi bisa dijalankan langsung tanpa mengunduh ulang.

---

## Business Dashboard

Dashboard monitoring dibuat menggunakan **Metabase** dan menampilkan **16 visualisasi**:

![Dashboard Jaya Jaya Institut](AttiyaDiantiFadli-dashboard.png)

### Isi Dashboard

**Baris KPI (angka ringkas):**

| KPI | Nilai |
|---|---|
| Total Mahasiswa | 4.424 |
| Tingkat Dropout Keseluruhan | **32,1%** |
| Jumlah Mahasiswa Dropout | 1.421 |
| Mahasiswa SPP Belum Lunas | 528 |

**Visualisasi utama:**

1. 🍩 **Distribusi Status Mahasiswa** — komposisi Graduate / Dropout / Enrolled.
2. 💳 **Tingkat Dropout per Status Pembayaran SPP** — *belum lunas* 86,6% vs *lunas* 24,7%.
3. 🎓 **Tingkat Dropout per Penerima Beasiswa** — non-beasiswa 38,7% vs penerima 12,2%.
4. 📉 **Tingkat Dropout per Rasio Kelulusan Kredit** — tren menurun tajam (81,4% → 7,7%).
5. 👥 **Tingkat Dropout per Kelompok Usia** — mahasiswa dewasa (26–35) tertinggi (57,6%).
6. 🏛️ **Tingkat Dropout per Program Studi** — membandingkan 12 program studi tersering.
7. 📊 **Rata-rata Nilai Semester per Status** (semester 1 & 2).
8. 💳 **Tingkat Dropout per Status Hutang** — berhutang 62% vs tidak berhutang 28%.
9. ⚖️ **Tingkat Dropout per Gender** — laki-laki 45,1% vs perempuan 25,1%.
10. 🚦 **Distribusi Risk Band Mahasiswa** — segmentasi risiko Rendah/Sedang/Tinggi.
11. 📚 **Rata-rata Kredit Lulus per Status**.
12. 📈 **Distribusi Nilai Semester 1 per Status**.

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
copy students.db metabase_data\students.db   # Windows
# cp students.db metabase_data/students.db    # macOS/Linux

# 3) Jalankan container Metabase
#    MB_DB_FILE menunjuk file metabase.db.mv.db yang sudah berisi dashboard
docker run -d --name metabase \
  -p 3000:3000 \
  -v "%cd%\metabase_data:/data" \
  -e MB_DB_FILE=/data/metabase.db \
  metabase/metabase:latest

# 4) Salin file Metabase State (dashboard + card) ke dalam container
docker cp metabase.db.mv.db metabase:/data/metabase.db.mv.db

# 5) Restart container agar database terbaca
docker restart metabase

# 6) Buka dashboard di browser
#    http://localhost:3000  → login dengan email/password di atas
#    Dashboard: "Jaya Jaya Institut — Monitoring Performa & Risiko Dropout Mahasiswa"

# 7) Ekspor kembali database jika perlu
docker cp metabase:/data/metabase.db.mv.db ./
```

**Catatan penting:**

- `students.db` adalah **database aplikasi** (SQLite, tabel `students_master`
  berisi 4.424 mahasiswa). Koneksi Metabase menunjuk ke path `/data/students.db`
  di dalam container — karena itu langkah (2) wajib dilakukan.
- `metabase.db.mv.db` adalah **database Metabase** (application database H2) yang
  **sudah berisi seluruh dashboard, 16 card/question, dan koneksi database SQLite**.
  Anda tidak perlu membuat ulang apa pun — cukup jalankan seperti di atas.

> **Alternatif tanpa Docker:** gambar `AttiyaDiantiFadli-dashboard.png` pada folder ini
> merupakan screenshot dashboard yang telah dibuat.

### Ringkasan Insight Dashboard

| Faktor | Kelompok | Dropout Rate |
|---|---|---|
| 💳 **Status SPP** | Belum lunas | **86,6%** 🚨 |
| 💳 **Status SPP** | Lunas | 24,7% |
| 🎓 **Beasiswa** | Non-penerima | 38,7% |
| 🎓 **Beasiswa** | Penerima | 12,2% |
| 📉 **Rasio Kredit Lulus** | 0–20% | **81,4%** 🚨 |
| 📉 **Rasio Kredit Lulus** | 80–100% | **7,7%** ✅ |
| 👥 **Usia** | 17–20 tahun | 21,2% |
| 👥 **Usia** | 26–35 tahun | **57,6%** 🚨 |
| 💳 **Hutang** | Berhutang | 62,0% |
| ⚖️ **Gender** | Laki-laki | 45,1% |
| ⚖️ **Gender** | Perempuan | 25,1% |

**Kesimpulan:** dua *lever* intervensi terkuat adalah **status keuangan**
(pembayaran SPP, beasiswa) dan **performa akademik awal** (rasio kelulusan kredit).

---

## Menjalankan Sistem Machine Learning

Prototype machine learning dibuat menggunakan **Streamlit** dan dapat dijalankan
secara lokal maupun melalui cloud.

### 🔗 Link Prototype (Streamlit Community Cloud)

> **https://jayajayainstitut-dropout-cnymhkmjspdrz54bbkb6a.streamlit.app**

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
   (mis.: `https://github.com/AttiyaDiantiFadli/jaya-jaya-institut-dropout` — **repo deploy sudah tersedia**).
2. Buka [share.streamlit.io](https://share.streamlit.io) → *Sign in with GitHub*.
3. Klik **Create app** → pilih repo, branch, dan `app.py` sebagai *Main file path*.
4. Klik **Deploy** — Streamlit otomatis membaca `requirements.txt`.
5. ⚠️ **PENTING — atur Python version ke 3.12:**
   > Di dashboard Streamlit Cloud → app Anda → **⋮** → **Settings** →
   > **Advanced settings** → **Python version** → pilih **3.12** → **Save** → **Reboot app**.

   Streamlit Cloud default-nya memakai Python **3.14**, dan pada versi itu *wheel*
   pra-bangun untuk `scikit-learn==1.5.1` tidak tersedia — pip akan *build from source*
   (sangat lama / bisa gagal). Dengan Python **3.12**, wheel tersedia sehingga build
   berjalan cepat dan model joblib dapat di-load.

**File yang wajib ter-push** (untuk deployment):
`app.py`, `requirements.txt`, dan folder `model/` berisi `dropout_model.joblib`.


### Fitur Prototype

| Fitur | Keterangan |
|---|---|
| 🎯 **Input data mahasiswa** | 30+ parameter: demografi, sosial-ekonomi, performa akademik, kondisi makro. |
| 🔮 **Prediksi real-time** | Menampilkan probabilitas dropout + kategori risiko (Rendah / Sedang / Tinggi). |
| 💡 **Rekomendasi intervensi** | Saran tindakan kontekstual sesuai profil mahasiswa. |
| 📊 **Faktor terpenting** | Visualisasi *feature importance* model. |
| ℹ️ **Info model** | Metrik performa, fitur, dan catatan etis. |
| ✨ **UI kustom** | Desain bersih (hero, kartu risiko berwarna, tab rapi). |

### Detail Model

| Aspek | Keterangan |
|---|---|
| **Algoritma** | Gradient Boosting Classifier |
| **Tipe masalah** | Klasifikasi biner (`Dropout` vs `Not Dropout`) |
| **Fitur** | 43 fitur (termasuk *feature engineering*) |
| **Training data** | 4.424 mahasiswa (80% train / 20% test, *stratified*) |
| **Class handling** | `class_weight="balanced"` (kelas tidak seimbang) |
| **Accuracy** | 0,895 |
| **Precision (Dropout)** | 0,866 |
| **Recall (Dropout)** | 0,796 |
| **F1-Score (Dropout)** | 0,829 |
| **ROC-AUC** | **0,937** |
| **Model size** | 0,53 MB |

### Feature Engineering

Selain 37 kolom mentah, model juga memakai fitur turunan:

- `approved_ratio_1st_sem`, `approved_ratio_2nd_sem` — rasio kredit lulus / diambil.
- `total_approved`, `total_enrolled`, `total_approved_ratio` — agregat lintas semester.
- `avg_grade` — rata-rata nilai kedua semester.
- `zero_approved_sem1` — indikator tidak lulus satupun kredit di semester 1.
- `no_eval_ratio_1st_sem`, `no_eval_ratio_2nd_sem` — indikator *disengagement*.
- `total_evaluations` — jumlah evaluasi total.

> `app.py` mereplikasi logika *feature engineering* ini persis seperti notebook,
> sehingga prediksi konsisten.

### Struktur Folder Submission

```
submission
├── model/
│   └── dropout_model.joblib          # model terlatih (0,53 MB)
├── notebook.ipynb                     # notebook (sudah dijalankan, 22 code cell)
├── app.py                             # prototype Streamlit
├── requirements.txt                   # dependensi
├── data.csv                           # dataset (untuk menjalankan ulang)
├── README.md                          # dokumen ini
├── metabase.db.mv.db                  # database Metabase (dashboard + 16 cards)
├── students.db                        # database SQLite aplikasi (tabel students_master)
├── AttiyaDiantiFadli-dashboard.png    # screenshot dashboard
└── AttiyaDiantiFadli-video.md         # outline skrip video 5 menit (opsional)
```

---

## Conclusion

Proyek ini berhasil menjawab pertanyaan bisnis Jaya Jaya Institut dan membangun solusi
prediktif yang siap digunakan.

### Temuan Kunci (EDA + Modeling)

| Temuan | Bukti | Dampak Bisnis |
|---|---|---|
| 🔴 **Tunggakan SPP adalah signal dropout terkuat** | `Tuition_fees_up_to_date = 0` → **86,6%** dropout | Program keringanan SPP = *lever* tertinggi |
| 🎯 **Rasio kelulusan kredit adalah prediktor terkuat** | Rasio ≤20% → 81,4%; ≥80% → 7,7% | *Early warning* setelah semester 1 |
| ✅ **Beasiswa melindungi** | Penerima 12,2% vs non-penerima 38,7% | Perluas beasiswa ke mahasiswa berisiko |
| 🔴 **Hutang meningkatkan risiko** | Berhutang 62% vs tidak 28% | Program konseling keuangan |
| ⚠️ **Mahasiswa dewasa paling berisiko** | Usia 26–35 → 57,6% dropout | Jadwal kuliah fleksibel |
| 🚫 **Faktor makroekonomi tidak signifikan** | \|r\| < 0,05 | Fokus ke faktor institusional |

### Solusi yang Dihasilkan

1. **Model Machine Learning** — *Gradient Boosting* dengan **ROC-AUC 0,937**,
   **Recall 0,796**, **F1 0,829** — mampu mengidentifikasi mahasiswa berisiko tinggi
   sebelum benar-benar dropout.
2. **Prototype Streamlit** — UI interaktif untuk memprediksi risiko per mahasiswa
   (input profil → probabilitas + rekomendasi intervensi).
3. **Dashboard Metabase** — 16 visualisasi untuk memonitor performa siswa secara berkala.
4. **Action items** — rekomendasi strategi intervensi berbasis data (di bawah).

### Batasan & Pengembangan Lanjut

- **Data statis** — model perlu *retraining* berkala agar tetap terkalibrasi.
- **Korelasi ≠ kausalitas** — hubungan kuat (mis. beasiswa) belum tentu *causal*;
  perlu uji kebijakan (A/B program).
- **Bias potensi** — variabel `Gender` dapat menimbulkan isu *fairness*;
  perlu *fairness audit* sebelum keputusan sensitif.
- **Pengembangan**: (1) *learning-to-rank* untuk prioritisasi intervensi,
  (2) *survival analysis* untuk waktu dropout, (3) integrasi LMS untuk *real-time*.

---

### Rekomendasi Action Items

Berikut action items yang dapat dilakukan Jaya Jaya Institut untuk menekan angka dropout.

**🎯 Priority 1 — Immediate (0–3 bulan):**

- **Bangun Early Warning System.** Kirim notifikasi ke (*academic advisor*) setiap
  mahasiswa dengan `approved_ratio_sem1 < 50%` **atau** `Tuition_fees_up_to_date = 0`.
  Rasio kelulusan ≤20% berasosiasi dengan dropout 81,4%.
- **Daftar Mahasiswa Berisiko.** Gunakan model untuk memberi *ranking* seluruh mahasiswa;
  fokuskan intervensi pada **top 20% risiko** (biasanya mencakup sebagian besar dropout).

**💰 Priority 2 — Short Term (3–6 bulan):**

- **Program Keringanan SPP.** Untuk mahasiswa dengan tunggakan — target spesifik karena
  *belum lunas* = 86,6% dropout. Tawarkan cicilan fleksibel atau keringanan.
- **Perluasan Beasiswa.** Perluas beasiswa ke mahasiswa berisiko tinggi
  (menyatukan gap 38,7% → 12,2%).
- **Tutorial / Remedial.** Untuk mahasiswa dengan rasio kelulusan <50% — kelas tambahan
  dan mentoring akademik.

**🧑‍🏫 Priority 3 — Medium Term (6–12 bulan):**

- **Program Mentoring Mahasiswa Dewasa.** Mahasiswa usia 26–35 (dropout 57,6%) — jadwal
  kuliah fleksibel untuk yang bekerja, mentoring khusus.
- **Monitoring Dashboard Rutin.** Update bulanan (kpi + risk band) — sudah tersedia
  dalam dashboard Metabase.
- **Pilot Kebijakan.** Lakukan *pilot* intervensi pada 1 program studi untuk validasi
  kausal sebelum scaling.

**🏛️ Priority 4 — Structural (12 bulan+):**

- **Retraining Model Setiap Semester.** Jaga performa model dengan data terbaru.
- **Fairness Audit.** Periksa bias `Gender`/usia sebelum keputusan otomatis berskala.
- **Integrasi LMS.** Hubungkan data *real-time* dari LMS agar *early warning* lebih cepat.
- **Konseling Keuangan.** Program khusus untuk mahasiswa berhutang (dropout 62%).

---

## 📎 Catatan Tambahan

### Kriteria Pemenuhan Submission

- ✅ **Kriteria 1** — templat proyek & Markdown dilengkapi (file ini + notebook).
- ✅ **Kriteria 2** — proses data science lengkap: Business Understanding → Data
  Understanding → Data Preparation → Modeling → Evaluation → Deployment.
- ✅ **Kriteria 3** — dashboard Metabase (16 visualisasi) + `metabase.db.mv.db` +
  kredensial email/password + screenshot.
- ✅ **Kriteria 4** — prototype Streamlit siap pakai + `requirements.txt` + link cloud.
- ✅ **Kriteria 5** — rekomendasi action items (di atas).

### Saran Nilai Tambah yang Diterapkan

- ✅ **Text cell dokumentasi lengkap** pada notebook (setiap tahap dijelaskan + insight).
- ✅ **Visualisasi data efektif & berintegritas** (label jelas, tanpa distorsi sumbu,
  warna konsisten, insight tertulis).
- ✅ **UI prototipe Streamlit yang bagus** (hero, kartu risiko berwarna, CSS kustom).
- ⬜ **Video singkat 5 menit** — lihat `AttiyaDiantiFadli-video.md` untuk outline narasi.

### Kontak & Link

- **GitHub:** https://github.com/AttiyaDiantiFadli
- **Repo deploy (Streamlit):** https://github.com/AttiyaDiantiFadli/jaya-jaya-institut-dropout
- **Streamlit Cloud:** https://jayajayainstitut-dropout-cnymhkmjspdrz54bbkb6a.streamlit.app

---

*— Proyek Akhir: Menyelesaikan Permasalahan Institusi Pendidikan — Jaya Jaya Institut —*
