import json
import re
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Tahap 4-1 - Teacher Reference",
    page_icon="👨‍🏫",
    layout="wide",
)

# ==========================================
# 1. HELPER: STANDARISASI LATEX UNTUK KATEX
# ==========================================
def sanitize_latex(text: str) -> str:
    if not text:
        return ""
    text = str(text).replace(r"\/", "/")
    text = re.sub(r"\\\[\s*([\s\S]*?)\s*\\\]", r"\n$$\n\1\n$$\n", text)
    text = re.sub(r"\\\(\s*([\s\S]*?)\s*\\\)", r"$\1$", text)
    text = re.sub(r"\\begin\{align\*?\}", r"\\begin{aligned}", text)
    text = re.sub(r"\\end\{align\*?\}", r"\\end{aligned}", text)
    
    multiline_envs = ["aligned", "matrix", "pmatrix", "bmatrix", "vmatrix", "cases"]
    for env in multiline_envs:
        pattern = rf"(?<!\$\$)\\begin{{{env}}}([\s\S]*?)\\end{{{env}}}(?!\$\$)"
        text = re.sub(pattern, rf"\n$$\n\\begin{{{env}}}\1\\end{{{env}}}\n$$\n", text)
        
    text = re.sub(r"(?<=\s)\(\s*([^\n()]*?\\[a-zA-Z]+[^\n()]*?)\s*\)(?=[\s\.,]|$)", r"$\1$", text)
    return text

# ==========================================
# 2. LOAD DATASET (JSON ARRAY)
# ==========================================
@st.cache_data
def load_tahap4_data(filepath: str) -> pd.DataFrame:
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f) # Membaca JSON array biasa
        return pd.DataFrame(data)
    except FileNotFoundError:
        st.error(f"File `{filepath}` tidak ditemukan! Pastikan file berada di folder yang tepat.")
        return pd.DataFrame()

# Sesuaikan dengan path aslimu
df_all = load_tahap4_data("data/tahap_4_1/output-tahap-4-1.json")

if df_all.empty:
    st.stop()

# ==========================================
# 3. SIDEBAR FILTER
# ==========================================
st.sidebar.title("🔍 Filter Evaluasi")

ans_qc = st.sidebar.multiselect(
    "Answer Check Status:", 
    options=["PASS", "FAIL"], 
    default=["PASS", "FAIL"]
)

reason_qc = st.sidebar.multiselect(
    "Reasoning QC Status:", 
    options=["PASS", "FAIL"], 
    default=["PASS", "FAIL"]
)

search_query = st.sidebar.text_input("Cari ID atau Teks Soal:")

# Terapkan filter
df_filtered = df_all[
    (df_all["answer_check_status"].isin(ans_qc)) & 
    (df_all["reasoning_qc_status"].isin(reason_qc))
]

if search_query:
    df_filtered = df_filtered[
        df_filtered["problem_id"].str.contains(search_query, case=False, na=False) |
        df_filtered["problem"].str.contains(search_query, case=False, na=False)
    ]

df_filtered = df_filtered.reset_index(drop=True)

# ==========================================
# 4. HEADER & RINGKASAN METRIK
# ==========================================
st.title("👨‍🏫 Tahap 4-1: Teacher-Style Reference Generator")
st.caption("Membandingkan solusi asli benchmark dengan hasil restrukturisasi bergaya DeepSeek-R1 (Mathematics Domain).")

# Kalkulasi Metrik
total_soal = len(df_all)
ans_pass = (df_all["answer_check_status"] == "PASS").sum()
reason_pass = (df_all["reasoning_qc_status"] == "PASS").sum()
both_pass = ((df_all["answer_check_status"] == "PASS") & (df_all["reasoning_qc_status"] == "PASS")).sum()

col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
col_kpi1.metric("Total Soal", f"{total_soal}")
col_kpi2.metric("Answer QC PASS", f"{ans_pass}", f"{(ans_pass/total_soal)*100:.0f}%")
col_kpi3.metric("Reasoning QC PASS", f"{reason_pass}", f"{(reason_pass/total_soal)*100:.0f}%")
col_kpi4.metric("Keduanya PASS (Valid)", f"{both_pass}", f"{(both_pass/total_soal)*100:.0f}%")

st.divider()

# ==========================================
# 5. NAVIGASI SAMPEL
# ==========================================
if df_filtered.empty:
    st.warning("Tidak ada data yang cocok dengan kriteria filter.")
    st.stop()

if "t4_index" not in st.session_state:
    st.session_state.t4_index = 0

if st.session_state.t4_index >= len(df_filtered):
    st.session_state.t4_index = 0

col_nav1, col_nav2, col_nav3 = st.columns([1, 4, 1])

with col_nav1:
    if st.button("⬅️ Sebelumnya", key="prev_t4", use_container_width=True):
        if st.session_state.t4_index > 0:
            st.session_state.t4_index -= 1
            st.rerun()

with col_nav3:
    if st.button("Selanjutnya ➡️", key="next_t4", use_container_width=True):
        if st.session_state.t4_index < len(df_filtered) - 1:
            st.session_state.t4_index += 1
            st.rerun()

with col_nav2:
    selected_idx = st.selectbox(
        "Navigasi Langsung:",
        range(len(df_filtered)),
        index=st.session_state.t4_index,
        format_func=lambda i: f"[{i+1}/{len(df_filtered)}] {df_filtered.loc[i, 'problem_id']} - {df_filtered.loc[i, 'problem'][:65]}...",
        label_visibility="collapsed",
    )
    if selected_idx != st.session_state.t4_index:
        st.session_state.t4_index = selected_idx
        st.rerun()

curr_row = df_filtered.loc[st.session_state.t4_index]

# ==========================================
# 6. TAMPILAN DETAIL SOAL
# ==========================================
# Badge Status
ans_color = "green" if curr_row["answer_check_status"] == "PASS" else "red"
rsn_color = "green" if curr_row["reasoning_qc_status"] == "PASS" else "red"

st.markdown(f"**ID Soal:** `{curr_row['problem_id']}` | "
            f"**Answer QC:** :{ans_color}[{curr_row['answer_check_status']}] | "
            f"**Reasoning QC:** :{rsn_color}[{curr_row['reasoning_qc_status']}]")

st.markdown("#### ❓ Problem")
st.info(sanitize_latex(curr_row["problem"]))

# Perbandingan Side-by-Side
col_orig, col_teacher = st.columns(2, gap="medium")

with col_orig:
    st.subheader("📚 Original Benchmark")
    with st.container(border=True):
        # Tampilkan original steps
        orig_steps = curr_row.get("original_solution_steps", [])
        if orig_steps:
            st.markdown("**Langkah-langkah:**")
            for i, step in enumerate(orig_steps):
                st.markdown(f"{i+1}. {sanitize_latex(step)}")
        
        st.markdown("---")
        st.markdown(f"**Jawaban Asli:** {sanitize_latex(curr_row['original_solution'])}")

with col_teacher:
    st.subheader("👨‍🏫 Teacher-Style Reference")
    with st.container(border=True):
        
        # Ekstrak <think> dari raw output
        raw_output = curr_row.get("_raw_teacher_output", "")
        think_match = re.search(r"<think>([\s\S]*?)</think>", raw_output)
        
        if think_match:
            with st.expander("💭 Internal Reasoning (<think> CoT)"):
                st.markdown(sanitize_latex(think_match.group(1).strip()))
        
        # Tampilkan teacher steps (berupa list)
        # KODE BARU (SUDAH DIPERBAIKI):
        teacher_steps = curr_row.get("teacher_style_solution", [])
        if teacher_steps:
            st.markdown("**Format Terstruktur Baru:**")

            # 1. Pecah string jika di dalam satu elemen array terdapat newline (\n)
            flattened_steps = []
            for step in teacher_steps:
                lines = [line.strip() for line in str(step).split("\n") if line.strip()]
                flattened_steps.extend(lines)

            # 2. Render dengan deteksi format penomoran
            for s in flattened_steps:
                clean_text = sanitize_latex(s)

                # Jika sudah diawali angka (misal "1. ", "2. "), biarkan Markdown merender sebagai numbered list
                if re.match(r"^\d+\.\s+", clean_text):
                    st.markdown(clean_text)
                else:
                    # Jika berupa kalimat deskriptif biasa (seperti prob_0, prob_1), gunakan bullet point
                    st.markdown(f"- {clean_text}")
                
        st.markdown("---")
        # Final answer box
        st.success(f"🎯 **Final Answer:** {sanitize_latex(str(curr_row['teacher_style_final_answer']))}")
        
    with st.expander("🔍 Detail QC (Audit)"):
        st.write("**Answer Check Method:**", curr_row["answer_check_method"])
        st.json(curr_row.get("_reasoning_qc_details", {}))