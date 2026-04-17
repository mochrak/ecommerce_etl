<<<<<<< HEAD
# 🧠 ETL Intelligent E-commerce

Pipeline de nettoyage de données automatisé avec comparaison Baseline vs Llama 3.

## 📋 Features

✅ **Upload CSV** — Supportez plusieurs fichiers CSV
✅ **Profiling** — Analyse automatique de la qualité des données
✅ **Pipeline Baseline** — Nettoyage par règles simples (médiane, mode, regex)
✅ **Pipeline LLM** — Nettoyage intelligent avec Llama 3 via Groq API
✅ **Dashboard** — Visualisations avant/après
✅ **Évaluation 5 niveaux** — Cadre scientifique complet:
   - Reproductibilité
   - Généralisation
   - Explication Causale
   - Comparaison Statistique
   - Auto-Amélioration
✅ **Export** — CSV nettoyés + Rapports JSON

## 🛠️ Installation

### 1. Clonez le repository

```bash
git clone https://github.com/votre_username/ecommerce_etl.git
cd ecommerce_etl
2. Créez un environnement virtuel
bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
3. Installez les dépendances
bash
pip install -r requirements.txt
4. Configurez votre clé API Groq
Créez un fichier .env:

env
GROQ_API_KEY=votre_clé_ici
MODEL_NAME=mixtral-8x7b-32768
LLM_TEMPERATURE=0.2
Obtenez votre clé sur: https://console.groq.com/keys

5. Lancez l'application
bash
streamlit run app.py
L'app s'ouvre sur: http://localhost:8501

📊 Architecture
Code
ecommerce_etl/
├── app.py                 # Application Streamlit principale (6 onglets)
├── profiler.py            # Profilage automatique des données
├── cleaner.py             # Pipeline Baseline + Application LLM
├── llm_engine.py          # Wrapper Groq/Llama 3
├── eval_module.py         # Évaluation scientifique 5 niveaux
├── prompts.py             # Prompts pour le LLM
├── utils.py               # Utilitaires (conversion JSON, etc.)
├── requirements.txt       # Dépendances Python
├── .env                   # Clé API (à créer)
├── .gitignore             # Fichiers à ignorer
└── test_*.csv             # Fichiers de test
=======
# ecommerce_etl
 ETL Intelligent E-commerce - Pipeline de nettoyage de données avec Baseline vs Llama 3
>>>>>>> 15ff7f51ed8bf486c63f1273755188f6efe71c40
