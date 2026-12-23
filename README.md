# 🔬 LLM Reasoning Distillation & SFT Experiment Viewer

Dashboard visualisasi dan audit eksperimen Tugas Akhir berbasis web menggunakan Streamlit. Aplikasi ini dirancang khusus untuk membedah, memfilter, dan menganalisis seluruh artefak output eksperimen transfer pengetahuan (_Reasoning Knowledge Distillation_) dari **Teacher Model (`DeepSeek-R1-Distill-Llama-8B`)** ke **Student Model (`Meta-Llama-3.1-8B-Instruct`)** secara terstruktur (_multi-stage pipeline_).

---

## 📌 Ringkasan Metodologi & Alur Riset

Dashboard ini memetakan tahapan riset ke dalam menu multi-halaman (_Multi-Page App_):

1. **Tahap 1 — Dataset Sintetis (`train_synthetic_math` & `val_synthetic_math`)**
   - Eksplorasi dataset hasil restrukturisasi `reference_solution` GSM8K & MATH-500 oleh DeepSeek-R1.
   - Pengecekan _Chain-of-Thought_ (CoT internal `<think>`) yang sengaja dipotong dari target SFT.
   - Rendering rumus matematika via KaTeX/LaTeX multiline (`$...$`, `$$...$$`, `\begin{aligned}`).
   - Audit filter kualitas: `parsing_qc` (kebenaran numerik & simbolik SymPy) dan `step_qc` ($\ge 2$ langkah penalaran).
2. **Tahap 4.1 — Teacher-Style Reference Generator (Domain Mathematics)**
   - Perbandingan berdampingan (_side-by-side_) antara solusi asli benchmark Article 1 dengan solusi baru bergaya penalaran DeepSeek-R1 (Raw Unicode, tanpa label `Step n:`).
   - Audit verifikasi jawaban dan kualitas reasoning.
3. **Tahap 4.2 — Evaluasi Komparatif (Base vs Fine-Tuned)**
   - **Ringkasan Agregat**: Perbandingan metrik _Composite Score_ (Cosine Similarity + Numeric Overlap), _Step Accuracy_, dan _Consistency_ (Std Dev).
   - **Uji Statistik**: Uji non-parametrik _Wilcoxon Signed-Rank_ dan _Paired t-test_ untuk menguji signifikansi perbaikan performa ($p < 0.05$).
   - **Analisis per Soal**: Tabel komparasi dengan penyorotan warna (_heatmap_) delta performa.
   - **Log Output Mentah & Truncation Audit**: Inspeksi 66 run inferensi, memfilter model yang selesai normal (`stop`) versus yang terpotong batas konteks (`length`).

---

## 📂 Struktur Proyek

```text
web_view/
│
├── venv/                             # Virtual Environment terisolasi (Python 3.13)
├── requirements.txt                  # Daftar dependensi Python
├── app.py                            # Beranda (Landing Page & Deskripsi Umum)
│
├── pages/                            # Navigasi halaman bertahap
│   ├── 1_Tahap_1_Dataset.py          # Viewer dataset sintetis SFT
│   ├── 4_1_Teacher_Reference.py      # Viewer perbandingan teacher-style reference
│   └── 4_2_Evaluasi.py               # Dashboard evaluasi komparatif & truncation audit
│
└── data/                             # Artefak output eksperimen (.json & .jsonl)
    ├── tahap_1/
    │   ├── train_synthetic_math.jsonl
    │   └── val_synthetic_math.jsonl
    ├── tahap_4_1/
    │   └── Output tahap 4-1.json     (teacher_style_references.json)
    └── tahap_4_2/
        ├── evaluation_aggregate_summary.json
        ├── evaluation_statistical_tests.json
        ├── evaluation_per_problem.json
        ├── evaluation_summary.json
        └── generation_log.json
```

---

## 🛠️ Prasyarat Sistem

- **Sistem Operasi**: Windows 10/11
- **Python**: Versi 3.10 ke atas (diuji pada Python 3.13.1)
- **Terminal**: Command Prompt (CMD), PowerShell, atau terminal VS Code

---

## 🚀 Panduan Menjalankan Proyek

### 1. Masuk ke Direktori Proyek

Buka terminal (CMD / PowerShell) dan arahkan ke folder proyek:

```cmd
cd "D:\1_TUGAS AKHIR\web_view"
```

### 2. Mengaktifkan Virtual Environment (`venv`)

- **Jika menggunakan Command Prompt (CMD):**

  ```cmd
  venv\Scripts\activate
  ```

- **Jika menggunakan PowerShell:**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
  _(Catatan: Jika muncul error permission/execution policy di PowerShell, jalankan perintah `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` sekali saja, lalu ulangi aktivasi)._

> **Tanda Sukses:** Prompt terminal kamu akan memiliki awalan `(venv)`, contoh:
> `(venv) D:\1_TUGAS AKHIR\web_view>`

### 3. Instalasi Dependensi (Jika Belum Terpasang)

Jika menjalankan di komputer baru atau _environment_ baru:

```cmd
pip install -r requirements.txt
```

Atau instal manual dependensi intinya:

```cmd
pip install streamlit pandas scipy sentence-transformers scikit-learn
```

### 4. Menjalankan Dashboard

Jalankan aplikasi utama melalui perintah:

```cmd
streamlit run app.py
```

Streamlit akan otomatis membuka browser lokal pada alamat default:

```text
http://localhost:8501
```

Gunakan panel navigasi di **sidebar kiri** untuk berpindah antar halaman eksperimen.

---

## 🛑 Menonaktifkan Environment

Setelah selesai menggunakan dashboard dan ingin keluar dari _virtual environment_, cukup ketik:

```cmd
deactivate
```
