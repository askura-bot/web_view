import json
import re
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Tahap 1 - Synthetic Dataset Viewer",
    page_icon="📐",
    layout="wide",
)


# ==========================================
# 1. HELPER: STANDARISASI LATEX UNTUK KATEX
# ==========================================
def sanitize_latex(text: str) -> str:
    """Mengubah format LaTeX bawaan model (\(...\), \[...\], align*)

    menjadi format $...$ dan $$...$$ yang didukung penuh oleh KaTeX Streamlit.
    """
    if not text:
        return ""

    # 1. Bersihkan escape garis miring yang sering terbawa dari JSON
    text = text.replace(r"\/", "/")

    # 2. Ubah display math \[ ... \] menjadi $$ ... $$
    text = re.sub(r"\\\[\s*([\s\S]*?)\s*\\\]", r"\n$$\n\1\n$$\n", text)

    # 3. Ubah inline math \( ... \) menjadi $...$
    # Spasi di awal & akhir rumus dihapus agar KaTeX tidak menganggapnya teks biasa
    text = re.sub(r"\\\(\s*([\s\S]*?)\s*\\\)", r"$\1$", text)

    # 4. Ubah lingkungan align/align* menjadi aligned (KaTeX hanya mendukung aligned di dalam $$)
    text = re.sub(r"\\begin\{align\*?\}", r"\\begin{aligned}", text)
    text = re.sub(r"\\end\{align\*?\}", r"\\end{aligned}", text)

    # 5. Bungkus lingkungan matriks / aligned jika belum berada di dalam $$ ... $$
    multiline_envs = [
        "aligned",
        "matrix",
        "pmatrix",
        "bmatrix",
        "vmatrix",
        "cases",
    ]
    for env in multiline_envs:
        pattern = rf"(?<!\$\$)\\begin{{{env}}}([\s\S]*?)\\end{{{env}}}(?!\$\$)"
        text = re.sub(
            pattern, rf"\n$$\n\\begin{{{env}}}\1\\end{{{env}}}\n$$\n", text
        )

    # 6. Fallback jika model menghasilkan kurung biasa yang berisi sintaks LaTeX (\frac, \pi, \text, dll.)
    text = re.sub(
        r"(?<=\s)\(\s*([^\n()]*?\\[a-zA-Z]+[^\n()]*?)\s*\)(?=[\s\.,]|$)",
        r"$\1$",
        text,
    )

    return text

# ==========================================
# 2. LOAD DATASET (TRAIN & VAL)
# ==========================================
@st.cache_data
def load_jsonl(filepath: str, split_name: str) -> pd.DataFrame:
    records = []
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if line.strip():
                    item = json.loads(line)
                    item["split"] = split_name
                    item["global_id"] = f"{split_name}_{i+1}"
                    records.append(item)
    except FileNotFoundError:
        st.error(
            f"File `{filepath}` tidak ditemukan! Pastikan file berada di folder `data/`."
        )
    return pd.DataFrame(records)


df_train = load_jsonl("data/tahap_1/train_synthetic_math.jsonl", "train")
df_val = load_jsonl("data/tahap_1/val_synthetic_math.jsonl", "val")

# Gabungkan untuk memudahkan filter lintas split
df_all = pd.concat([df_train, df_val], ignore_index=True)

if df_all.empty:
    st.warning("Belum ada data yang berhasil dimuat. Periksa folder `data/`.")
    st.stop()


# ==========================================
# 3. SIDEBAR FILTER
# ==========================================
st.sidebar.title("🔍 Filter Dataset")

# Filter Split
split_choice = st.sidebar.radio(
    "Dataset Split:",
    ["Semua (Train + Val)", "Train Only (~85%)", "Val Only (~15%)"],
)

if split_choice == "Train Only (~85%)":
    df_filtered = df_all[df_all["split"] == "train"].copy()
elif split_choice == "Val Only (~15%)":
    df_filtered = df_all[df_all["split"] == "val"].copy()
else:
    df_filtered = df_all.copy()

# Filter Sumber (gsm8k / math500)
all_sources = df_filtered["source"].dropna().unique().tolist()
selected_sources = st.sidebar.multiselect(
    "Sumber Dataset:", options=all_sources, default=all_sources
)
df_filtered = df_filtered[df_filtered["source"].isin(selected_sources)]

# Filter Subject (Algebra, Precalculus, dsb.)
all_subjects = sorted(df_filtered["subject"].dropna().unique().tolist())
selected_subjects = st.sidebar.multiselect(
    "Subjek / Topik:", options=all_subjects, default=all_subjects
)
df_filtered = df_filtered[df_filtered["subject"].isin(selected_subjects)]

# Filter Difficulty
all_diffs = ["Easy", "Medium", "Hard"]
available_diffs = [
    d for d in all_diffs if d in df_filtered["difficulty"].unique()
]
selected_diffs = st.sidebar.multiselect(
    "Tingkat Kesulitan:", options=available_diffs, default=available_diffs
)
df_filtered = df_filtered[df_filtered["difficulty"].isin(selected_diffs)]

# Filter Pencarian Kata Kunci
search_query = st.sidebar.text_input("Cari teks dalam Soal/Instruksi:")
if search_query:
    df_filtered = df_filtered[
        df_filtered["instruction"].str.contains(
            search_query, case=False, na=False
        )
    ]

# Reset index untuk navigasi
df_filtered = df_filtered.reset_index(drop=True)


# ==========================================
# 4. HEADER & RINGKASAN METRIK
# ==========================================
st.title("📐 Tahap 1: Dataset Sintetis Matematika (SFT)")
st.caption(
    "Eksplorasi data hasil restrukturisasi penalaran dari DeepSeek-R1 Distill LLaMA 8B yang lolos Final QC."
)

col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
col_kpi1.metric("Total Pool Lolos", f"{len(df_all)} Soal")
col_kpi2.metric("Train Split", f"{len(df_train)} Soal")
col_kpi3.metric("Val Split", f"{len(df_val)} Soal")
col_kpi4.metric("Data Tersaring", f"{len(df_filtered)} Soal")

st.divider()


# ==========================================
# 5. NAVIGASI SAMPEL (PREV / NEXT / SELECT)
# ==========================================
if df_filtered.empty:
    st.warning("Tidak ada data yang cocok dengan kriteria filter yang dipilih.")
    st.stop()

# Simpan index aktif di st.session_state
if "current_index" not in st.session_state:
    st.session_state.current_index = 0

# Pastikan index tidak out of bounds setelah filter berubah
if st.session_state.current_index >= len(df_filtered):
    st.session_state.current_index = 0

col_nav1, col_nav2, col_nav3 = st.columns([1, 4, 1])

with col_nav1:
    if st.button("⬅️ Sebelumnya", use_container_width=True):
        if st.session_state.current_index > 0:
            st.session_state.current_index -= 1
            st.rerun()

with col_nav3:
    if st.button("Selanjutnya ➡️", use_container_width=True):
        if st.session_state.current_index < len(df_filtered) - 1:
            st.session_state.current_index += 1
            st.rerun()

with col_nav2:
    selected_idx = st.selectbox(
        "Navigasi Langsung:",
        range(len(df_filtered)),
        index=st.session_state.current_index,
        format_func=lambda i: f"[{i+1}/{len(df_filtered)}] [{df_filtered.loc[i, 'split'].upper()}] {df_filtered.loc[i, 'subject']} - {df_filtered.loc[i, 'instruction'][:65]}...",
        label_visibility="collapsed",
    )
    if selected_idx != st.session_state.current_index:
        st.session_state.current_index = selected_idx
        st.rerun()

curr_row = df_filtered.loc[st.session_state.current_index]


# ==========================================
# 6. TAMPILAN KARTU DETAIL SOAL & OUTPUT
# ==========================================
# Baris Tag Metadata
badge_split = f"🏷️ **Split:** `{curr_row['split'].upper()}`"
badge_source = f"📦 **Source:** `{curr_row['source'].upper()}`"
badge_subject = f"📚 **Subject:** `{curr_row['subject']}`"
badge_difficulty = f"⚡ **Difficulty:** `{curr_row['difficulty']}`"

st.markdown(
    f"{badge_split} | {badge_source} | {badge_subject} | {badge_difficulty}"
)

col_left, col_right = st.columns([1, 1], gap="medium")

# --- KOLOM KIRI: INSTRUCTION / SOAL ---
with col_left:
    st.subheader("📝 Soal / Instruksi (Prompt)")

    # Bersihkan prefix "Solve this problem step by step: " untuk tampilan soal yang bersih
    instruction_text = curr_row["instruction"]
    clean_prompt = re.sub(
        r"^Solve this problem step by step:\s*",
        "",
        instruction_text,
        flags=re.IGNORECASE,
    )

    with st.container(border=True):
        st.markdown(sanitize_latex(clean_prompt))

    with st.expander("Lihat Format Prompt Mentah (Raw Instruction)"):
        st.code(instruction_text, language="text")


# --- KOLOM KANAN: OUTPUT SINTETIS (STEP-BY-STEP + FINAL ANSWER) ---
with col_right:
    st.subheader("💡 Penalaran Sintetis (Target Output)")

    output_text = curr_row["output"]

    # Pisahkan 'Final Answer:' agar bisa di-highlight dengan visual yang menarik
    fa_match = re.search(
        r"(Final\s*Answer\s*:\s*.+)", output_text, re.IGNORECASE
    )
    final_answer_text = fa_match.group(1).strip() if fa_match else None
    steps_text = (
        re.sub(r"Final\s*Answer\s*:\s*.+", "", output_text, flags=re.IGNORECASE).strip()
        if fa_match
        else output_text
    )

    with st.container(border=True):
        # Render langkah reasoning matematika
        st.markdown(sanitize_latex(steps_text))

        # Highlight Jawaban Akhir
        if final_answer_text:
            st.success(f"🎯 **{sanitize_latex(final_answer_text)}**")

    with st.expander("Lihat Format Output Mentah (Raw JSON String)"):
        st.code(output_text, language="text")