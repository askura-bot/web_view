import streamlit as st

st.set_page_config(
    page_title="LLM Distillation Dashboard", page_icon="🔬", layout="wide"
)

st.title("🔬 SFT LLaMA 3.1 8B Distillation Dashboard")
st.markdown("""
Selamat datang di dashboard eksplorasi hasil eksperimen transfer pengetahuan (*reasoning distillation*):

- **Teacher Model**: `casperhansen/deepseek-r1-distill-llama-8b-awq`
- **Student Model**: `Meta-Llama-3.1-8B-Instruct`
- **Dataset Source**: GSM8K & MATH-500
- **Tujuan**: Menginspeksi data sintetis terstruktur (`Step n: ... Final Answer:`), metrik pelatihan SFT LoRA, serta evaluasi benchmark matematika.

---
### 📌 Alur Tahapan Riset
1. **Tahap 1**: Kurasi & Pembuatan Dataset Sintetis (Filter QC, KaTeX math viewer, train/val split).
2. **Tahap 2**: Supervised Fine-Tuning (SFT) LLaMA dengan Unsloth + QLoRA (Loss curves & log training).
3. **Tahap 3**: Evaluasi Performa 8 Domain Benchmark (Analisis perbandingan output).

👈 **Buka menu di sidebar kiri** dan klik **`1 Tahap 1 Dataset`** untuk mulai menginspeksi data.
""")