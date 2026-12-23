import json
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Tahap 4.2 - Hasil Evaluasi",
    page_icon="📊",
    layout="wide",
)

# ==========================================
# 1. FUNGSI LOAD DATA
# ==========================================
@st.cache_data
def load_json_data(filepath: str):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        st.error(f"File tidak ditemukan: `{filepath}`")
        return []

# Sesuaikan dengan path folder lokalmu
PATH_AGGREGATE = "data/tahap_4_2/evaluation_aggregate_summary.json"
PATH_STATS = "data/tahap_4_2/evaluation_statistical_tests.json"
PATH_STATS_COMPLETE = "data/tahap_4_2/statistical_analysis_complete.json"
PATH_PER_PROBLEM = "data/tahap_4_2/evaluation_per_problem.json"
PATH_GEN_LOG = "data/tahap_4_2/generation_log.json"
PATH_SUMMARY = "data/tahap_4_2/evaluation_summary.json"


data_agg = load_json_data(PATH_AGGREGATE)
data_stats = load_json_data(PATH_STATS)
data_stats_complete = load_json_data(PATH_STATS_COMPLETE)
data_prob = load_json_data(PATH_PER_PROBLEM)
data_gen_log = load_json_data(PATH_GEN_LOG)
data_summary = load_json_data(PATH_SUMMARY)
df_gen = pd.DataFrame(data_gen_log)

if not data_agg or not data_stats or not data_prob:
    st.stop()

df_agg = pd.DataFrame(data_agg)
df_prob = pd.DataFrame(data_prob)

# ==========================================
# 2. HEADER & PENGATURAN GLOBAL
# ==========================================
st.title("📊 Tahap 4.2: Hasil Evaluasi SFT vs Base")
st.markdown("""
Halaman ini menyajikan metrik komparasi model **Meta-Llama-3.1-8B-Instruct (Base)** melawan **Model Fine-Tuned (FT)** pada 11 soal domain Mathematics. 
Evaluasi diukur menggunakan dua jenis referensi:
1. **Original Reference**: Mengukur kebenaran jawaban berdasarkan benchmark asli.
2. **Teacher-Style Reference**: Mengukur *alignment* atau kemiripan gaya penalaran (reasoning style) dengan DeepSeek-R1.
""")

st.sidebar.title("⚙️ Pengaturan Tampilan")
ref_choice = st.sidebar.radio(
    "Pilih Tipe Referensi (Ground Truth):",
    ["original", "teacher_style"],
    format_func=lambda x: "Original Benchmark" if x == "original" else "Teacher-Style (DeepSeek)"
)

if data_summary:
    with st.sidebar.expander("⚙️ Konfigurasi Eksperimen (Config)"):
        config = data_summary.get("config", {})
        st.write(f"**Temperature:** {config.get('temperature')}")
        st.write(f"**Max Tokens:** {config.get('max_new_tokens')}")
        st.write(f"**Quantization:** {config.get('quantization')}")
        st.write(f"**Runs per Model:** {config.get('n_runs_per_model')}")
        st.caption("Data bersumber dari `evaluation_summary.json`")

# Filter dataframe berdasarkan pilihan di sidebar
df_agg_filtered = df_agg[df_agg["reference_type"] == ref_choice].set_index("model")
df_prob_filtered = df_prob[df_prob["reference_type"] == ref_choice]
stat_filtered = next((s for s in data_stats if s["reference_type"] == ref_choice), None)

st.divider()

# ==========================================
# 3. KONTEN BERBASIS TAB
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs(["📈 Ringkasan Agregat", "🧪 Uji Signifikansi Statistik", "🔍 Analisis per Soal", "📝 Generation Log"])

# ------------------------------------------
# TAB 1: RINGKASAN AGREGAT
# ------------------------------------------
with tab1:
    st.subheader(f"Ringkasan Performa (Referensi: {ref_choice.replace('_', ' ').title()})")
    
    if "base" in df_agg_filtered.index and "finetuned" in df_agg_filtered.index:
        col1, col2, col3 = st.columns(3)
        
        # Ekstrak metrik
        base_fs = df_agg_filtered.loc["base", "final_score_mean"]
        ft_fs = df_agg_filtered.loc["finetuned", "final_score_mean"]
        delta_fs = ft_fs - base_fs
        
        base_sa = df_agg_filtered.loc["base", "step_accuracy_mean"]
        ft_sa = df_agg_filtered.loc["finetuned", "step_accuracy_mean"]
        delta_sa = ft_sa - base_sa

        base_cons = df_agg_filtered.loc["base", "consistency_mean"]
        ft_cons = df_agg_filtered.loc["finetuned", "consistency_mean"]
        delta_cons = ft_cons - base_cons

        col1.metric("Rata-rata Final Score (Composite)", f"{ft_fs:.4f}", f"{delta_fs:+.4f} dari Base")
        col2.metric("Rata-rata Step Accuracy", f"{ft_sa:.4f}", f"{delta_sa:+.4f} dari Base")
        col3.metric("Rata-rata Konsistensi (Std Dev ↓ lebih baik)", f"{ft_cons:.4f}", f"{delta_cons:+.4f} dari Base", delta_color="inverse")

        st.info("💡 **Catatan Metrik:** Final Score dihitung dari `(Cosine Similarity + Numeric Overlap) / 2`. Step Accuracy dihitung dari ekstraksi langkah sequential.")
        
        st.markdown("**Tabel Data Mentah Agregat:**")
        st.dataframe(df_agg_filtered.reset_index(), use_container_width=True)
    else:
        st.warning("Data model base/finetuned tidak lengkap di file summary.")

# ------------------------------------------
# TAB 2: COMPLETE STATISTICAL ANALYSIS
# ------------------------------------------

with tab2:

    st.subheader(
        "🧪 Complete Statistical Analysis"
    )

    st.markdown(
        """
        Analisis statistik membandingkan Base Model
        dan Fine-Tuned Model menggunakan:

        - Paired T-Test
        - Wilcoxon Signed-Rank Test
        - Effect Size (Cohen's d)
        - 95% Confidence Interval

        Kriteria signifikansi:
        **p-value < 0.05**
        """
    )


    if data_stats_complete:


        stat_final_score = next(
            (
                x for x in data_stats_complete
                if x["reference_type"] == ref_choice
                and x["metric"] == "final_score_mean"
            ),
            None
        )


        stat_step_accuracy = next(
            (
                x for x in data_stats_complete
                if x["reference_type"] == ref_choice
                and x["metric"] == "step_accuracy"
            ),
            None
        )


        def interpret_effect_size(d):

            d = abs(d)

            if d < 0.2:
                return "Negligible Effect"

            elif d < 0.5:
                return "Small Effect"

            elif d < 0.8:
                return "Medium Effect"

            else:
                return "Large Effect"



        def show_complete_stat(title, data):

            if data is None:

                st.warning(
                    f"{title} tidak tersedia"
                )

                return


            st.markdown(
                f"## {title}"
            )


            c1,c2,c3,c4 = st.columns(4)


            # Paired t-test

            ttest = data["paired_ttest"]

            p_ttest = ttest["p_value"]


            c1.metric(
                "Paired T-Test p-value",
                f"{p_ttest:.5f}"
            )


            # Wilcoxon

            wil = data["wilcoxon"]

            p_wil = wil["p_value"]


            c2.metric(
                "Wilcoxon p-value",
                f"{p_wil:.5f}"
            )


            # Effect Size

            effect = data["effect_size"]["cohens_d"]


            c3.metric(
                "Effect Size (Cohen d)",
                f"{effect:.4f}"
            )


            # CI

            ci = data["confidence_interval"]


            c4.metric(
                "Mean Difference",
                f"{ci['mean_difference']:.4f}"
            )


            if (
                p_ttest < 0.05
                and p_wil < 0.05
            ):

                st.success(
                    "✅ Perubahan signifikan secara statistik"
                )

            else:

                st.warning(
                    "⚠️ Tidak terdapat perubahan signifikan"
                )


            st.write(
                f"""
                **Interpretasi Effect Size**

                Cohen's d = `{effect:.4f}`

                Kategori:
                **{interpret_effect_size(effect)}**
                """
            )


            st.write(
                """
                **95% Confidence Interval**

                """
            )


            st.info(
                f"""
                Lower CI:
                `{ci['lower_ci']:.4f}`

                Upper CI:
                `{ci['upper_ci']:.4f}`
                """
            )


            st.divider()



        show_complete_stat(
            "📌 Final Score",
            stat_final_score
        )


        show_complete_stat(
            "📌 Step Accuracy",
            stat_step_accuracy
        )


    else:

        st.error(
            """
            File statistical_analysis_complete.json
            tidak ditemukan.
            """
        )

# ------------------------------------------
# TAB 3: PERBANDINGAN PER SOAL
# ------------------------------------------
with tab3:
    st.subheader("Pemetaan Performa per Soal (Problem ID)")
    
    # Pivot tabel agar Base dan FT bersebelahan untuk tiap soal
    if not df_prob_filtered.empty:
        df_pivot = df_prob_filtered.pivot(
            index="problem_id", 
            columns="model", 
            values=["final_score_mean", "step_accuracy"]
        )
        
        # Ratakan multi-index kolom untuk tampilan Streamlit
        df_pivot.columns = [f"{col[1].upper()} - {col[0].replace('_', ' ').title()}" for col in df_pivot.columns]
        
        # Tambahkan kolom Delta
        if "FINETUNED - Final Score Mean" in df_pivot.columns and "BASE - Final Score Mean" in df_pivot.columns:
            df_pivot["Δ Final Score (FT-Base)"] = df_pivot["FINETUNED - Final Score Mean"] - df_pivot["BASE - Final Score Mean"]
            df_pivot["Δ Step Accuracy (FT-Base)"] = df_pivot["FINETUNED - Step Accuracy"] - df_pivot["BASE - Step Accuracy"]
        
        # Terapkan styling warna (Hijau jika FT > Base, Merah jika FT < Base)
        def color_delta(val):
            if pd.isna(val): return ''
            color = 'rgba(39, 174, 96, 0.2)' if val > 0 else 'rgba(231, 76, 60, 0.2)' if val < 0 else ''
            return f'background-color: {color}'

        styled_df = df_pivot.style.map(
            color_delta, 
            subset=["Δ Final Score (FT-Base)", "Δ Step Accuracy (FT-Base)"]
        ).format("{:.4f}")

        st.dataframe(styled_df, use_container_width=True, height=450)
    else:
        st.info("Data per problem tidak ditemukan.")

# ------------------------------------------
# TAB 4: RAW GENERATION LOG & TRUNCATION AUDIT
# ------------------------------------------
with tab4:
    st.subheader("Inspeksi Log Output Mentah & Truncation Audit")
    st.markdown("Melihat hasil generasi teks asli dari ke-3 *run* untuk memastikan ada tidaknya teks yang terpotong (*length finish reason*).")

    if not df_gen.empty:
        col_f1, col_f2, col_f3 = st.columns(3)
        
        # 1. Pilih Model
        selected_model_log = col_f1.selectbox("Pilih Model:", df_gen["model"].unique())
        
        # 2. Filter Status (Finish Reason)
        status_options = ["Semua", "stop (Selesai Normal)", "length (Terpotong)"]
        selected_status_label = col_f2.selectbox("Filter Status:", status_options)
        
        # Logika Filter Data
        df_model_filtered = df_gen[df_gen["model"] == selected_model_log]
        
        if "stop" in selected_status_label:
            df_status_filtered = df_model_filtered[df_model_filtered["finish_reason"] == "stop"]
        elif "length" in selected_status_label:
            df_status_filtered = df_model_filtered[df_model_filtered["finish_reason"] == "length"]
        else:
            df_status_filtered = df_model_filtered
            
        # 3. Tampilkan Jumlah Log (Count)
        col_f3.metric(
            "Jumlah Log Ditemukan", 
            f"{len(df_status_filtered)} / {len(df_model_filtered)}",
            f"Dari total Run {selected_model_log.title()}"
        )
        
        st.divider()

        # 4. Pilih Problem ID (Dropdown otomatis menyesuaikan ketersediaan data setelah difilter)
        available_probs = df_status_filtered["problem_id"].unique()
        
        if len(available_probs) > 0:
            selected_prob_log = st.selectbox(
                "Pilih ID Soal untuk Diinspeksi:", 
                available_probs,
                help="Hanya menampilkan soal yang memiliki run dengan status sesuai filter di atas."
            )
            
            # Filter data akhir untuk dirender
            df_final_show = df_status_filtered[df_status_filtered["problem_id"] == selected_prob_log]
            
            st.markdown(f"Menampilkan **{len(df_final_show)}** run dengan status `{selected_status_label}` untuk soal **{selected_prob_log}** pada model **{selected_model_log}**.")

            # Tampilkan masing-masing run dalam kolom berdampingan
            cols_runs = st.columns(len(df_final_show))
            for i, (_, row) in enumerate(df_final_show.iterrows()):
                with cols_runs[i]:
                    # Beri warna merah jika terpotong (length / is_truncated), hijau jika stop normal
                    status_color = "red" if row['is_truncated'] else "green"
                    
                    st.markdown(f"### Run {row['run']}")
                    st.markdown(f"**Status:** :{status_color}[{row['finish_reason'].upper()}]")
                    st.markdown(f"**Tokens Generated:** `{row['generated_token_count']}`")
                    st.markdown(f"**Has Final Answer:** `{row['has_final_answer']}`")
                    
                    with st.container(border=True, height=400):
                        st.markdown(row["output_text"])
        else:
            st.info(f"✨ Tidak ada log dengan status **{selected_status_label}** pada model **{selected_model_log}**.")
    else:
        st.warning("Data `generation_log.json` tidak tersedia.")