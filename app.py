# app.py
"""
ETL Intelligent E-commerce — Application Streamlit principale.
Pipeline : Upload → Profiling → Baseline → LLM → Évaluation → Dashboard
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import json
import io
import time
from datetime import datetime

from profiler import load_csv_smart, profile_dataframe, profile_to_llm_string
from cleaner import BaselineCleaner, apply_llm_strategy
from llm_engine import LLMEngine
from eval_module import EvalFramework
from utils import safe_json_dumps, convert_to_serializable

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION PAGE
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ETL Intelligent E-commerce",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        color: white;
    }
    .metric-card {
        background: #f8f9fa;
        border-left: 4px solid #0f3460;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .anomaly-high { border-left-color: #e74c3c !important; }
    .anomaly-medium { border-left-color: #f39c12 !important; }
    .anomaly-low { border-left-color: #27ae60 !important; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { 
        padding: 8px 20px; 
        border-radius: 8px 8px 0 0;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# INITIALISATION SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
def init_session_state():
    """Initialise toutes les variables de session."""
    defaults = {
        "uploaded_files": {},
        "profiles": {},
        "llm_analyses": {},
        "baseline_results": {},
        "llm_results": {},
        "eval_results": {},
        "llm_engine": None,
        "eval_framework": None,
        "current_step": 0,
        "processing_done": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration LLM")

    groq_key = st.text_input(
        "🔑 Clé API Groq",
        type="password",
        help="Obtenez votre clé sur console.groq.com"
    )

    model_choice = st.selectbox(
        "🤖 Modèle Llama 3",
        ["llama-3.1-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"]
    )

    temperature = st.slider(
        "🌡️ Température LLM",
        0.0, 1.0, 0.2, 0.05
    )

    if groq_key:
        import os
        os.environ["GROQ_API_KEY"] = groq_key
        os.environ["MODEL_NAME"] = model_choice
        os.environ["LLM_TEMPERATURE"] = str(temperature)

        if st.session_state.llm_engine is None or \
           st.session_state.llm_engine.model != model_choice:
            st.session_state.llm_engine = LLMEngine()
            st.session_state.eval_framework = EvalFramework(st.session_state.llm_engine)
            st.success("✅ LLM configuré")
    else:
        st.warning("⚠️ Entrez votre clé API Groq pour activer le LLM")

    st.markdown("---")
    st.markdown("### 📊 État du Pipeline")
    steps = ["Upload", "Profiling", "Baseline", "LLM", "Évaluation", "Dashboard"]
    for i, step in enumerate(steps):
        icon = "✅" if st.session_state.current_step > i else ("🔄" if st.session_state.current_step == i else "⏳")
        st.markdown(f"{icon} **{step}**")

    st.markdown("---")
    if st.button("🔄 Réinitialiser tout", type="secondary"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🧠 ETL Intelligent E-commerce</h1>
    <p>Pipeline de nettoyage de données automatisé — Baseline vs Llama 3 | Cadre d'évaluation scientifique en 5 niveaux</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TABS PRINCIPALES
# ───────────────────────────────────────────────   ─────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📁 1. Upload",
    "🔍 2. Profiling",
    "⚙️ 3. Pipeline",
    "📊 4. Dashboard",
    "🔬 5. Évaluation",
    "📥 6. Export"
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 : UPLOAD
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("## 📁 Chargement des Fichiers CSV")
    st.info("💡 Uploadez un ou plusieurs fichiers CSV E-commerce (transactions, catalogue, clients...)")

    uploaded = st.file_uploader(
        "Glissez vos fichiers CSV ici",
        type=["csv"],
        accept_multiple_files=True,
        key="file_uploader"
    )

    if uploaded:
        for file in uploaded:
            if file.name not in st.session_state.uploaded_files:
                with st.spinner(f"Chargement de {file.name}..."):
                    try:
                        df, meta = load_csv_smart(file)
                        st.session_state.uploaded_files[file.name] = df
                        st.success(f"✅ **{file.name}** — {meta['rows']} lignes × {meta['cols']} colonnes "
                                  f"| Encodage: {meta['encoding']} | Séparateur: `{meta['separator']}`")
                    except Exception as e:
                        st.error(f"❌ Erreur lors du chargement de {file.name}: {e}")

        st.session_state.current_step = max(st.session_state.current_step, 1)

        if st.session_state.uploaded_files:
            st.markdown("### 📋 Fichiers chargés")
            for fname, df in st.session_state.uploaded_files.items():
                with st.expander(f"👁️ Aperçu — {fname}"):
                    st.dataframe(df.head(10), use_container_width=True)
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Lignes", df.shape[0])
                    col2.metric("Colonnes", df.shape[1])
                    col3.metric("Valeurs manquantes", f"{df.isna().sum().sum()}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 : PROFILING
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("## 🔍 Profilage Automatique des Données")

    if not st.session_state.uploaded_files:
        st.warning("⚠️ Uploadez d'abord vos fichiers CSV (Onglet 1)")
    else:
        if st.button("🚀 Lancer le Profilage", type="primary", key="btn_profile"):
            st.session_state.profiles = {}
            for fname, df in st.session_state.uploaded_files.items():
                with st.spinner(f"Profilage de {fname}..."):
                    profile = profile_dataframe(df, fname)
                    st.session_state.profiles[fname] = profile
            st.session_state.current_step = max(st.session_state.current_step, 2)
            st.success("✅ Profilage terminé!")

        if st.session_state.profiles:
            for fname, profile in st.session_state.profiles.items():
                st.markdown(f"### 📄 {fname}")

                # Score qualité global
                score = profile["score_qualite_global"]
                color = "🟢" if score > 70 else ("🟡" if score > 40 else "🔴")
                st.metric(f"{color} Score Qualité Global", f"{score}/100")

                # Anomalies
                if profile["anomalies_detectees"]:
                    st.markdown("**⚠️ Anomalies Détectées :**")
                    for anomalie in profile["anomalies_detectees"]:
                        sev = anomalie["severite"]
                        css_class = f"anomaly-{sev}"
                        st.markdown(
                            f'<div class="metric-card {css_class}">'
                            f'[{sev.upper()}] <strong>{anomalie["type"]}</strong> '
                            f'dans <code>{anomalie["colonne"]}</code> — {anomalie["count"]} cas'
                            f'</div>',
                            unsafe_allow_html=True
                        )

                # Tableau des colonnes
                col_data = []
                for col in profile["columns"]:
                    col_data.append({
                        "Colonne": col["name"],
                        "Type Sémantique": col["semantic_type"],
                        "Dtype": col["dtype"],
                        "Manquants %": f"{col['missing_pct']}%",
                        "Valeurs Uniques": col["unique_values"],
                        "Exemples": str(col["sample_values"][:3])
                    })
                st.dataframe(pd.DataFrame(col_data), use_container_width=True)

                # Graphique distribution des manquants
                missing_data = {col["name"]: col["missing_pct"] for col in profile["columns"]}
                if any(v > 0 for v in missing_data.values()):
                    fig = px.bar(
                        x=list(missing_data.keys()),
                        y=list(missing_data.values()),
                        title=f"% Valeurs Manquantes par Colonne — {fname}",
                        labels={"x": "Colonne", "y": "% Manquants"},
                        color=list(missing_data.values()),
                        color_continuous_scale="RdYlGn_r"
                    )
                    fig.update_layout(showlegend=False, xaxis_tickangle=-45)
                    st.plotly_chart(fig, use_container_width=True)

                st.markdown("---")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 : PIPELINE (BASELINE + LLM)
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("## ⚙️ Double Pipeline : Baseline vs LLM")

    if not st.session_state.profiles:
        st.warning("⚠️ Lancez d'abord le profilage (Onglet 2)")
    else:
        col_base, col_llm = st.columns(2)

        with col_base:
            st.markdown("### 🔧 Pipeline Baseline")
            st.info("Règles simples : médiane, mode, regex, déduplication")
            if st.button("▶️ Exécuter Baseline", type="secondary", key="btn_baseline"):
                st.session_state.baseline_results = {}
                for fname, df in st.session_state.uploaded_files.items():
                    with st.spinner(f"Baseline sur {fname}..."):
                        cleaner = BaselineCleaner()
                        df_clean, rapport = cleaner.clean(df)
                        st.session_state.baseline_results[fname] = (df_clean, rapport)
                st.success("✅ Baseline terminé!")

        with col_llm:
            st.markdown("### 🤖 Pipeline LLM (Llama 3)")
            if not st.session_state.llm_engine:
                st.error("❌ Configurez votre clé API dans la sidebar")
            else:
                st.info("Analyse contextuelle par Llama 3 + application Pandas")
                if st.button("▶️ Exécuter LLM", type="primary", key="btn_llm"):
                    st.session_state.llm_analyses = {}
                    st.session_state.llm_results = {}
                    for fname, df in st.session_state.uploaded_files.items():
                        with st.spinner(f"🤖 Analyse LLM de {fname}..."):
                            profile = st.session_state.profiles[fname]
                            profile_str = profile_to_llm_string(profile)
                            sample_str = df.head(5).to_string()
                            columns = df.columns.tolist()

                            # Appel LLM — Prompt A
                            llm_analysis = st.session_state.llm_engine.analyse_metier(
                                profile_str, sample_str, columns
                            )
                            st.session_state.llm_analyses[fname] = llm_analysis

                            st.markdown(f"**Stratégie proposée pour {fname} :**")
                            st.json(llm_analysis.get("strategie_nettoyage", []))

                        with st.spinner(f"Application de la stratégie LLM sur {fname}..."):
                            df_llm_clean, llm_rapport = apply_llm_strategy(df, llm_analysis)
                            st.session_state.llm_results[fname] = (df_llm_clean, llm_rapport)

                    st.session_state.current_step = max(st.session_state.current_step, 3)
                    st.success("✅ Pipeline LLM terminé!")

        # Affichage résultats comparatifs
        if st.session_state.baseline_results or st.session_state.llm_results:
            st.markdown("### 📋 Résultats des Pipelines")
            for fname in st.session_state.uploaded_files:
                st.markdown(f"#### {fname}")
                cols = st.columns(2)

                if fname in st.session_state.baseline_results:
                    _, br = st.session_state.baseline_results[fname]
                    with cols[0]:
                        st.markdown("**📊 Baseline**")
                        st.metric("⏱️ Durée", f"{br['duree_s']}s")
                        st.metric("✏️ Valeurs imputées", br['valeurs_imputees'])
                        st.metric("🗑️ Doublons supprimés", br['doublons_supprimes'])
                        st.metric("💰 Prix corrigés", br['prix_corriges'])
                        st.metric("📈 Taux correction", f"{br['taux_correction']}%")

                if fname in st.session_state.llm_results:
                    _, lr = st.session_state.llm_results[fname]
                    with cols[1]:
                        st.markdown("**🤖 LLM**")
                        st.metric("⏱️ Durée", f"{lr['duree_s']}s")
                        st.metric("✅ Actions appliquées", lr['actions_appliquees'])
                        st.metric("⏭️ Actions ignorées", lr['actions_ignorees'])
                        st.metric("📊 Total actions", lr['total_actions'])
                        st.metric("📈 Taux exécution", f"{lr['taux_execution']}%")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 : DASHBOARD (COMPARAISON VISUELLE)
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("## 📊 Dashboard — Comparaison Avant/Après")

    if not (st.session_state.baseline_results or st.session_state.llm_results):
        st.warning("⚠️ Exécutez d'abord au moins un pipeline (Onglet 3)")
    else:
        for fname, df_original in st.session_state.uploaded_files.items():
            st.markdown(f"### 📄 {fname}")

            # Récupération des DataFrames
            df_base = st.session_state.baseline_results.get(fname, (df_original.copy(), {}))[0] if fname in st.session_state.baseline_results else None
            df_llm_clean = st.session_state.llm_results.get(fname, (df_original.copy(), {}))[0] if fname in st.session_state.llm_results else None

            # Graphique 1 : Valeurs manquantes avant/après
            missing_original = df_original.isna().mean() * 100
            fig_data = {"Colonne": [], "Avant": [], "Après (Baseline)": [], "Après (LLM)": []}

            for col in df_original.columns[:15]:  # Limite pour lisibilité
                fig_data["Colonne"].append(col)
                fig_data["Avant"].append(round(missing_original[col], 2))

                if df_base is not None and col in df_base.columns:
                    fig_data["Après (Baseline)"].append(round(df_base[col].isna().mean() * 100, 2))
                else:
                    fig_data["Après (Baseline)"].append(None)

                if df_llm_clean is not None and col in df_llm_clean.columns:
                    fig_data["Après (LLM)"].append(round(df_llm_clean[col].isna().mean() * 100, 2))
                else:
                    fig_data["Après (LLM)"].append(None)

            df_fig = pd.DataFrame(fig_data)
            fig = go.Figure()
            fig.add_bar(x=df_fig["Colonne"], y=df_fig["Avant"], name="Avant", marker_color="#e74c3c")
            if any(v is not None for v in fig_data["Après (Baseline)"]):
                fig.add_bar(x=df_fig["Colonne"], y=df_fig["Après (Baseline)"], name="Après Baseline", marker_color="#3498db")
            if any(v is not None for v in fig_data["Après (LLM)"]):
                fig.add_bar(x=df_fig["Colonne"], y=df_fig["Après (LLM)"], name="Après LLM", marker_color="#27ae60")

            fig.update_layout(
                title=f"% Valeurs Manquantes par Colonne — {fname}",
                barmode="group",
                xaxis_tickangle=-45,
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

            # Radar chart : qualité multidimensionnelle
            categories = ['Complétude', 'Unicité', 'Conformité', 'Cohérence', 'Précision']

            def compute_quality_scores(df):
                completeness = (1 - df.isna().mean().mean()) * 100
                uniqueness = (1 - df.duplicated().mean()) * 100
                conformity = min(100, uniqueness * 0.9)
                coherence = min(100, completeness * 0.95)
                precision = min(100, (completeness + uniqueness) / 2)
                return [completeness, uniqueness, conformity, coherence, precision]

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=compute_quality_scores(df_original),
                theta=categories, fill='toself', name='Original', line_color='red'
            ))
            if df_base is not None:
                fig_radar.add_trace(go.Scatterpolar(
                    r=compute_quality_scores(df_base),
                    theta=categories, fill='toself', name='Baseline', line_color='blue'
                ))
            if df_llm_clean is not None:
                fig_radar.add_trace(go.Scatterpolar(
                    r=compute_quality_scores(df_llm_clean),
                    theta=categories, fill='toself', name='LLM', line_color='green'
                ))

            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                title=f"Radar Qualité — {fname}",
                height=400
            )
            st.plotly_chart(fig_radar, use_container_width=True)

            # Métriques comparatives
            st.markdown("#### 📊 Métriques Comparatives")
            col1, col2, col3 = st.columns(3)

            missing_orig = df_original.isna().sum().sum()
            missing_base = df_base.isna().sum().sum() if df_base is not None else missing_orig
            missing_llm = df_llm_clean.isna().sum().sum() if df_llm_clean is not None else missing_orig

            with col1:
                st.metric("Valeurs manquantes — Original", missing_orig)
                if df_base is not None:
                    reduction_base = ((missing_orig - missing_base) / max(missing_orig, 1)) * 100
                    st.metric("Baseline — Réduction", f"{reduction_base:.1f}%", delta=f"{int(missing_orig - missing_base)}")
                if df_llm_clean is not None:
                    reduction_llm = ((missing_orig - missing_llm) / max(missing_orig, 1)) * 100
                    st.metric("LLM — Réduction", f"{reduction_llm:.1f}%", delta=f"{int(missing_orig - missing_llm)}")

            dupes_orig = df_original.duplicated().sum()
            dupes_base = df_base.duplicated().sum() if df_base is not None else dupes_orig
            dupes_llm = df_llm_clean.duplicated().sum() if df_llm_clean is not None else dupes_orig

            with col2:
                st.metric("Doublons — Original", dupes_orig)
                if df_base is not None:
                    st.metric("Baseline — Supprimés", dupes_orig - dupes_base)
                if df_llm_clean is not None:
                    st.metric("LLM — Supprimés", dupes_orig - dupes_llm)

            with col3:
                st.metric("Lignes totales — Original", len(df_original))
                if df_base is not None:
                    st.metric("Baseline — Lignes conservées", len(df_base))
                if df_llm_clean is not None:
                    st.metric("LLM — Lignes conservées", len(df_llm_clean))

            st.markdown("---")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 : ÉVALUATION SCIENTIFIQUE (5 NIVEAUX)
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("## 🔬 Cadre d'Évaluation Scientifique en 5 Niveaux")

    if not st.session_state.eval_framework:
        st.error("❌ Configurez le LLM dans la sidebar")
    elif not (st.session_state.baseline_results and st.session_state.llm_results):
        st.warning("⚠️ Exécutez les DEUX pipelines d'abord (Onglet 3)")
    else:
        st.info("""
        **Cadre scientifique pour évaluer la qualité du nettoyage :**
        - **Niveau 1** : Reproductibilité (logging complet)
        - **Niveau 2** : Généralisation (performance multi-fichiers)
        - **Niveau 3** : Explication Causale (pourquoi LLM gagne/perd)
        - **Niveau 4** : Comparaison Statistique (metrics détaillées)
        - **Niveau 5** : Auto-Amélioration (recommandations futures)
        """)

        if st.button("🔍 Lancer l'Évaluation Complète (5 niveaux)", type="primary", key="btn_eval"):
            st.session_state.eval_results = {}
            progress_bar = st.progress(0)

            # Niveau 1 : Reproductibilité
            fname_first = list(st.session_state.uploaded_files.keys())[0]
            df_orig = st.session_state.uploaded_files[fname_first]

            with st.spinner("Niveau 1 — Reproductibilité..."):
                llm_log = st.session_state.llm_engine.get_call_log() if st.session_state.llm_engine else []
                _, br = st.session_state.baseline_results[fname_first]
                _, lr = st.session_state.llm_results[fname_first]

                niveau1 = st.session_state.eval_framework.niveau1_reproductibilite(
                    llm_log, br, lr, df_orig
                )
                st.session_state.eval_results["niveau1"] = niveau1
            progress_bar.progress(20)

            # Niveau 2 : Généralisation
            with st.spinner("Niveau 2 — Généralisation..."):
                resultats_par_fichier = []
                for fname in st.session_state.uploaded_files:
                    profile = st.session_state.profiles.get(fname, {})
                    llm_analysis = st.session_state.llm_analyses.get(fname, {})
                    resultats_par_fichier.append({
                        "filename": fname,
                        "type_metier": llm_analysis.get("type_metier", "inconnu"),
                        "confiance": llm_analysis.get("confiance", 0),
                        "score_llm": llm_analysis.get("confiance", 0) * 100,
                        "score_baseline": profile.get("score_qualite_global", 50)
                    })

                niveau2 = st.session_state.eval_framework.niveau2_generalisation(resultats_par_fichier)
                st.session_state.eval_results["niveau2"] = niveau2
            progress_bar.progress(40)

            # Niveau 3 : Explication Causale
            with st.spinner("Niveau 3 — Explication Causale (LLM analyse)..."):
                _, br = st.session_state.baseline_results[fname_first]
                _, lr = st.session_state.llm_results[fname_first]
                llm_analysis = st.session_state.llm_analyses.get(fname_first, {})

                metrics = {
                    "baseline_duree": br.get("duree_s", 0),
                    "llm_duree": lr.get("duree_s", 0),
                    "baseline_corrections": br.get("valeurs_imputees", 0),
                    "llm_actions": lr.get("actions_appliquees", 0)
                }

                niveau3 = st.session_state.eval_framework.niveau3_explication_causale(
                    br, lr, llm_analysis.get("type_metier", "inconnu"), metrics
                )
                st.session_state.eval_results["niveau3"] = niveau3
            progress_bar.progress(60)

            # Niveau 4 : Comparaison Statistique
            with st.spinner("Niveau 4 — Comparaison Statistique..."):
                df_orig = st.session_state.uploaded_files[fname_first]
                df_base, _ = st.session_state.baseline_results[fname_first]
                df_llm_clean, _ = st.session_state.llm_results[fname_first]

                niveau4 = st.session_state.eval_framework.niveau4_comparaison_statistique(
                    df_orig, df_base, df_llm_clean, br, lr
                )
                st.session_state.eval_results["niveau4"] = niveau4
            progress_bar.progress(80)

            # Niveau 5 : Auto-Amélioration
            with st.spinner("Niveau 5 — Auto-Amélioration (LLM recommande)..."):
                datasets_summary = []
                for fname, df in st.session_state.uploaded_files.items():
                    datasets_summary.append({
                        "filename": fname,
                        "rows": len(df),
                        "cols": len(df.columns),
                        "type": st.session_state.llm_analyses.get(fname, {}).get("type_metier", "inconnu")
                    })

                performance = niveau4.get("llm", {})
                residual_errors = []
                for fname in st.session_state.profiles:
                    residual_errors.extend(st.session_state.profiles[fname].get("anomalies_detectees", []))

                patterns = [t["etape"] for t in br.get("transformations", [])]

                niveau5 = st.session_state.eval_framework.niveau5_auto_amelioration(
                    datasets_summary, performance, residual_errors[:10], patterns
                )
                st.session_state.eval_results["niveau5"] = niveau5
            progress_bar.progress(100)

            st.success("✅ Évaluation complète terminée!")
            st.session_state.current_step = max(st.session_state.current_step, 4)

        # Affichage des résultats d'évaluation
        if st.session_state.eval_results:
            eval_tabs = st.tabs([
                "📍 Niveau 1 — Reproductibilité",
                "🔄 Niveau 2 — Généralisation",
                "🎯 Niveau 3 — Explication Causale",
                "📊 Niveau 4 — Comparaison Stat.",
                "⚡ Niveau 5 — Auto-Amélioration"
            ])

            # Niveau 1
            with eval_tabs[0]:
                n1 = st.session_state.eval_results.get("niveau1", {})
                st.markdown("### 📍 Reproductibilité")
                st.info("**Objectif :** Générer un rapport complet avec prompts exacts, température du modèle et lineage des données.")

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Appels LLM", n1.get("nb_appels_llm", 0))
                col2.metric("Modèle", n1.get("modele_llm", "N/A")[:15])
                col3.metric("Température", f"{n1.get('temperature_llm', 'N/A')}")
                col4.metric("Dataset Hash", str(n1.get("dataset_hash", "N/A"))[:10])

                st.markdown("**Data Lineage (Historique des transformations) :**")
                lineage_df = pd.DataFrame(n1.get("data_lineage", []))
                if not lineage_df.empty:
                    st.dataframe(lineage_df, use_container_width=True)

                with st.expander("📜 Prompts Utilisés"):
                    st.json(n1.get("prompts_utilises", []))

            # Niveau 2
            with eval_tabs[1]:
                n2 = st.session_state.eval_results.get("niveau2", {})
                st.markdown("### 🔄 Généralisation")
                st.info("**Objectif :** Analyser si le LLM est aussi efficace sur tous les types de fichiers.")

                col1, col2, col3 = st.columns(3)
                col1.metric("Fichiers analysés", n2.get("nb_fichiers_analyses", 0))
                col2.metric("Score moyen LLM", f"{n2.get('score_moyen_llm', 0):.1f}")
                col3.metric("Score moyen Baseline", f"{n2.get('score_moyen_baseline', 0):.1f}")

                st.markdown("**Types métier couverts :**")
                types = n2.get("types_couverts", [])
                st.write(", ".join(types) if types else "N/A")

                col1, col2 = st.columns(2)
                with col1:
                    st.info(f"🏆 Meilleur pour LLM: {n2.get('meilleur_type_llm', 'N/A')}")
                with col2:
                    st.warning(f"⚠️ Pire pour LLM: {n2.get('pire_type_llm', 'N/A')}")

                if n2.get("detail_par_fichier"):
                    st.dataframe(pd.DataFrame(n2["detail_par_fichier"]), use_container_width=True)

            # Niveau 3
            with eval_tabs[2]:
                n3 = st.session_state.eval_results.get("niveau3", {})
                st.markdown("### 🎯 Explication Causale")
                st.info("**Objectif :** Comprendre POURQUOI la Baseline a échoué où le LLM a réussi (ou inversement).")

                analyse = n3.get("analyse", {})
                if isinstance(analyse, dict):
                    st.json(analyse)

            # Niveau 4
            with eval_tabs[3]:
                n4 = st.session_state.eval_results.get("niveau4", {})
                st.markdown("### 📊 Comparaison Statistique")
                st.info("**Objectif :** Dashboard quantitatif de comparaison Baseline vs LLM.")

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**📊 Baseline**")
                    baseline_data = n4.get("baseline", {})
                    st.metric("⏱️ Durée (s)", baseline_data.get("duree_s", "N/A"))
                    st.metric("Manquants avant", f"{baseline_data.get('valeurs_manquantes_avant', 0):.1f}%")
                    st.metric("Manquants après", f"{baseline_data.get('valeurs_manquantes_apres', 0):.1f}%")
                    st.metric("Réduction bruit", f"{baseline_data.get('reduction_bruit', 0):.1f}%")

                with col2:
                    st.markdown("**🤖 LLM**")
                    llm_data = n4.get("llm", {})
                    st.metric("⏱️ Durée (s)", llm_data.get("duree_s", "N/A"))
                    st.metric("Manquants avant", f"{llm_data.get('valeurs_manquantes_avant', 0):.1f}%")
                    st.metric("Manquants après", f"{llm_data.get('valeurs_manquantes_apres', 0):.1f}%")
                    st.metric("Réduction bruit", f"{llm_data.get('reduction_bruit', 0):.1f}%")

                vainqueur = n4.get("vainqueur", "Égalité")
                if vainqueur == "LLM":
                    st.success(f"🏆 **Vainqueur : {vainqueur}**")
                elif vainqueur == "Baseline":
                    st.info(f"🏆 **Vainqueur : {vainqueur}**")
                else:
                    st.warning(f"🏆 **Résultat : {vainqueur}**")

                # Graphique comparatif
                categories_comp = ["Durée (s)", "Manquants après %", "Réduction bruit %"]
                base_vals = [
                    baseline_data.get("duree_s", 0),
                    baseline_data.get("valeurs_manquantes_apres", 0),
                    baseline_data.get("reduction_bruit", 0)
                ]
                llm_vals = [
                    llm_data.get("duree_s", 0),
                    llm_data.get("valeurs_manquantes_apres", 0),
                    llm_data.get("reduction_bruit", 0)
                ]

                fig = go.Figure(data=[
                    go.Bar(name='Baseline', x=categories_comp, y=base_vals, marker_color='#3498db'),
                    go.Bar(name='LLM', x=categories_comp, y=llm_vals, marker_color='#27ae60')
                ])
                fig.update_layout(barmode='group', title="Baseline vs LLM — Métriques Clés", height=400)
                st.plotly_chart(fig, use_container_width=True)

            # Niveau 5
            with eval_tabs[4]:
                n5 = st.session_state.eval_results.get("niveau5", {})
                st.markdown("### ⚡ Auto-Amélioration")
                st.info("**Objectif :** Recommandations pour améliorer DURABLEMENT la qualité à la source.")

                recommandations = n5.get("recommandations", {})
                if isinstance(recommandations, dict):
                    st.json(recommandations)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 : EXPORT
# ══════════════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 : EXPORT
# ══════════════════════════════════════════════════════════════════════════════
with tab6:
    st.markdown("## 📥 Export & Téléchargement des Résultats")

    if not st.session_state.baseline_results and not st.session_state.llm_results:
        st.warning("⚠️ Vous n'avez rien à exporter pour l'instant")
    else:
        st.markdown("### 📊 Données Nettoyées")

        for fname in st.session_state.uploaded_files:
            col1, col2, col3 = st.columns(3)

            with col1:
                if fname in st.session_state.baseline_results:
                    df_clean, _ = st.session_state.baseline_results[fname]
                    csv_bytes = df_clean.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        f"📥 {fname[:20]}\n(Baseline)",
                        data=csv_bytes,
                        file_name=f"baseline_{fname}",
                        mime="text/csv",
                        key=f"btn_dl_base_{fname}"
                    )

            with col2:
                if fname in st.session_state.llm_results:
                    df_llm_clean, _ = st.session_state.llm_results[fname]
                    csv_bytes = df_llm_clean.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        f"📥 {fname[:20]}\n(LLM)",
                        data=csv_bytes,
                        file_name=f"llm_{fname}",
                        mime="text/csv",
                        key=f"btn_dl_llm_{fname}"
                    )

            with col3:
                if fname in st.session_state.baseline_results or fname in st.session_state.llm_results:
                    from utils import safe_json_dumps
                    rapport = {
                        "fichier": fname,
                        "baseline": st.session_state.baseline_results.get(fname, (None, {}))[1],
                        "llm": st.session_state.llm_results.get(fname, (None, {}))[1],
                        "profil": st.session_state.profiles.get(fname, {})
                    }
                    json_rapport = safe_json_dumps(rapport, indent=2).encode('utf-8')
                    st.download_button(
                        f"📋 {fname[:20]}\n(Rapport)",
                        data=json_rapport,
                        file_name=f"rapport_{fname.replace('.csv', '.json')}",
                        mime="application/json",
                        key=f"btn_dl_rap_{fname}"
                    )

        st.markdown("---")
        st.markdown("### 🔬 Rapport Scientifique Complet")

        if st.session_state.eval_results and st.session_state.eval_framework:
            from utils import safe_json_dumps
            rapport_complet = st.session_state.eval_framework.export_rapport_complet()
            st.download_button(
                "📥 RAPPORT_EVALUATION_COMPLET.json",
                data=rapport_complet.encode('utf-8'),
                file_name=f"rapport_evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                key="btn_dl_eval_complet"
            )

            with st.expander("📜 Aperçu du rapport complet"):
                try:
                    st.json(json.loads(rapport_complet))
                except Exception as e:
                    st.warning(f"Erreur affichage JSON: {str(e)}")
                    st.code(rapport_complet[:500] + "...")

        # Log LLM pour reproductibilité
        if st.session_state.llm_engine:
            from utils import safe_json_dumps
            log_json = safe_json_dumps(st.session_state.llm_engine.get_call_log(), indent=2)
            st.download_button(
                "📋 LLM_CALL_LOG.json",
                data=log_json.encode('utf-8'),
                file_name=f"llm_call_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                key="btn_dl_llm_log"
            )

        st.markdown("---")
        st.markdown("### 📋 Récapitulatif d'Exécution")
        summary_col1, summary_col2 = st.columns(2)

        with summary_col1:
            st.markdown("**Fichiers traités:**")
            for fname in st.session_state.uploaded_files:
                st.write(f"✅ {fname}")

        with summary_col2:
            st.markdown("**Actions effectuées:**")
            st.write(f"📊 {len(st.session_state.profiles)} profils générés")
            st.write(f"🔧 {len(st.session_state.baseline_results)} baseline(s) exécutés")
            st.write(f"🤖 {len(st.session_state.llm_results)} LLM(s) exécutés")
            st.write(f"🔬 {len(st.session_state.eval_results)} niveaux d'évaluation")