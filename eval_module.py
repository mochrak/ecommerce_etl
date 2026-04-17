# eval_module.py
"""
Cadre d'Évaluation Scientifique en 5 Niveaux.
"""
import json
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional


class EvalFramework:
    """
    Orchestrateur des 5 niveaux d'évaluation scientifique.
    """

    def __init__(self, llm_engine=None):
        self.llm_engine = llm_engine
        self.results = {}

    # ─── NIVEAU 1 : REPRODUCTIBILITÉ ───────────────────────────────────────────
    def niveau1_reproductibilite(self, llm_call_log: list, baseline_rapport: dict,
                                  llm_rapport: dict, df_original: pd.DataFrame) -> dict:
        """
        Génère le rapport de reproductibilité complet.
        """
        lineage = []

        for i, transform in enumerate(baseline_rapport.get("transformations", [])):
            lineage.append({
                "ordre": i + 1,
                "pipeline": "Baseline",
                "etape": transform["etape"],
                "detail": transform["detail"]
            })

        for i, transform in enumerate(llm_rapport.get("transformations", [])):
            lineage.append({
                "ordre": i + 1,
                "pipeline": "LLM",
                "etape": transform.get("action", ""),
                "colonne": transform.get("colonne", ""),
                "statut": transform.get("statut", "")
            })

        rapport = {
            "niveau": 1,
            "nom": "Reproductibilité",
            "timestamp": datetime.now().isoformat(),
            "dataset_hash": str(pd.util.hash_pandas_object(df_original).sum()),
            "modele_llm": self.llm_engine.model if self.llm_engine else "N/A",
            "temperature_llm": self.llm_engine.temperature if self.llm_engine else "N/A",
            "nb_appels_llm": len(llm_call_log),
            "prompts_utilises": [
                {"hash": log["meta"].get("prompt_hash"), "tokens": log["meta"].get("tokens_used")}
                for log in llm_call_log if "meta" in log
            ],
            "data_lineage": lineage
        }

        self.results["niveau1"] = rapport
        return rapport

    # ─── NIVEAU 2 : GÉNÉRALISATION ─────────────────────────────────────────────
    def niveau2_generalisation(self, resultats_par_fichier: list) -> dict:
        """
        Compare la performance du LLM sur différents types de fichiers CSV.
        resultats_par_fichier : [{"filename": ..., "type_metier": ..., "score_llm": ..., "score_baseline": ...}]
        """
        if not resultats_par_fichier:
            return {"niveau": 2, "erreur": "Aucun résultat à comparer"}

        df_res = pd.DataFrame(resultats_par_fichier)

        rapport = {
            "niveau": 2,
            "nom": "Généralisation",
            "nb_fichiers_analyses": len(resultats_par_fichier),
            "types_couverts": df_res["type_metier"].unique().tolist() if "type_metier" in df_res else [],
            "score_moyen_llm": float(round(df_res["score_llm"].mean(), 3)) if "score_llm" in df_res else None,
            "score_moyen_baseline": float(round(df_res["score_baseline"].mean(), 3)) if "score_baseline" in df_res else None,
            "meilleur_type_llm": str(df_res.loc[df_res["score_llm"].idxmax(), "type_metier"]) if "score_llm" in df_res and not df_res.empty else None,
            "pire_type_llm": str(df_res.loc[df_res["score_llm"].idxmin(), "type_metier"]) if "score_llm" in df_res and not df_res.empty else None,
            "detail_par_fichier": resultats_par_fichier
        }

        self.results["niveau2"] = rapport
        return rapport

    # ─── NIVEAU 3 : EXPLICATION CAUSALE ────────────────────────────────────────
    def niveau3_explication_causale(self, baseline_rapport: dict, llm_rapport: dict,
                                     dataset_type: str, metrics: dict) -> dict:
        """
        Appel LLM pour l'analyse causale — Prompt B.
        """
        if not self.llm_engine:
            return {"niveau": 3, "erreur": "LLM Engine non configuré"}

        analyse = self.llm_engine.explication_causale(
            baseline_summary=baseline_rapport,
            llm_summary=llm_rapport,
            dataset_type=dataset_type,
            metrics=metrics
        )

        rapport = {
            "niveau": 3,
            "nom": "Explication Causale",
            "dataset_type": dataset_type,
            "analyse": analyse
        }

        self.results["niveau3"] = rapport
        return rapport

    # ─── NIVEAU 4 : COMPARAISON STATISTIQUE ────────────────────────────────────
    def niveau4_comparaison_statistique(self, df_original: pd.DataFrame,
                                         df_baseline: pd.DataFrame, df_llm: pd.DataFrame,
                                         baseline_rapport: dict, llm_rapport: dict) -> dict:
        """
        Dashboard statistique Baseline vs LLM.
        """
        def missing_rate(df):
            return float(round(df.isna().mean().mean() * 100, 3))

        def duplicate_rate(df):
            return float(round(df.duplicated().mean() * 100, 3))

        rapport = {
            "niveau": 4,
            "nom": "Comparaison Statistique",
            "baseline": {
                "duree_s": float(baseline_rapport.get("duree_s", 0)),
                "taux_correction_pct": float(baseline_rapport.get("taux_correction", 0)),
                "valeurs_manquantes_avant": missing_rate(df_original),
                "valeurs_manquantes_apres": missing_rate(df_baseline),
                "doublons_avant": duplicate_rate(df_original),
                "doublons_apres": duplicate_rate(df_baseline),
                "reduction_bruit": float(round(missing_rate(df_original) - missing_rate(df_baseline), 3))
            },
            "llm": {
                "duree_s": float(llm_rapport.get("duree_s", 0)),
                "taux_execution_pct": float(llm_rapport.get("taux_execution", 0)),
                "valeurs_manquantes_avant": missing_rate(df_original),
                "valeurs_manquantes_apres": missing_rate(df_llm),
                "doublons_avant": duplicate_rate(df_original),
                "doublons_apres": duplicate_rate(df_llm),
                "reduction_bruit": float(round(missing_rate(df_original) - missing_rate(df_llm), 3))
            },
            "vainqueur": self._determiner_vainqueur(baseline_rapport, llm_rapport, df_original, df_baseline, df_llm)
        }

        self.results["niveau4"] = rapport
        return rapport

    def _determiner_vainqueur(self, br, lr, df_orig, df_base, df_llm):
        """Détermine quel pipeline a mieux nettoyé les données."""
        score_base = int(df_orig.isna().sum().sum() - df_base.isna().sum().sum())
        score_llm = int(df_orig.isna().sum().sum() - df_llm.isna().sum().sum())
        if score_llm > score_base:
            return "LLM"
        elif score_base > score_llm:
            return "Baseline"
        return "Égalité"

    # ─── NIVEAU 5 : AUTO-AMÉLIORATION ──────────────────────────────────────────
    def niveau5_auto_amelioration(self, datasets_summary: list, performance: dict,
                                   residual_errors: list, patterns: list) -> dict:
        """
        Appel LLM pour les recommandations futures — Prompt C.
        """
        if not self.llm_engine:
            return {"niveau": 5, "erreur": "LLM Engine non configuré"}

        recommandations = self.llm_engine.auto_amelioration(
            datasets_summary=datasets_summary,
            performance=performance,
            residual_errors=residual_errors,
            patterns=patterns
        )

        rapport = {
            "niveau": 5,
            "nom": "Auto-Amélioration",
            "recommandations": recommandations
        }

        self.results["niveau5"] = rapport
        return rapport

    def export_rapport_complet(self) -> str:
        """
        Exporte tous les niveaux en JSON pour téléchargement.
        Gère la conversion des types pandas/numpy en types Python sérialisables.
        """
        def convert_types(obj):
            """Convertit les types non-sérialisables en types Python standard."""
            if isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_types(item) for item in obj]
            elif isinstance(obj, pd.DataFrame):
                return obj.to_dict(orient='records')
            elif isinstance(obj, pd.Series):
                return obj.to_dict()
            elif isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
                return int(obj)
            elif isinstance(obj, (np.uint64, np.uint32, np.uint16, np.uint8)):
                return int(obj)
            elif isinstance(obj, (np.float64, np.float32, np.float16)):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, (pd.Timestamp, datetime)):
                return str(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj

        converted_results = convert_types(self.results)
        return json.dumps(converted_results, ensure_ascii=False, indent=2)

    def get_results(self) -> dict:
        """Retourne tous les résultats d'évaluation."""
        return self.results

    def get_niveau(self, niveau_num: int) -> dict:
        """Retourne les résultats d'un niveau spécifique."""
        return self.results.get(f"niveau{niveau_num}", {})

    def generer_resume(self) -> str:
        """Génère un résumé texte de l'évaluation."""
        resume = []
        resume.append("=" * 80)
        resume.append("RÉSUMÉ DE L'ÉVALUATION SCIENTIFIQUE")
        resume.append("=" * 80)

        # Niveau 1
        if "niveau1" in self.results:
            n1 = self.results["niveau1"]
            resume.append(f"\n📍 NIVEAU 1 - REPRODUCTIBILITÉ")
            resume.append(f"   Appels LLM: {n1.get('nb_appels_llm', 0)}")
            resume.append(f"   Modèle: {n1.get('modele_llm', 'N/A')}")
            resume.append(f"   Température: {n1.get('temperature_llm', 'N/A')}")

        # Niveau 2
        if "niveau2" in self.results:
            n2 = self.results["niveau2"]
            resume.append(f"\n🔄 NIVEAU 2 - GÉNÉRALISATION")
            resume.append(f"   Fichiers analysés: {n2.get('nb_fichiers_analyses', 0)}")
            resume.append(f"   Score moyen LLM: {n2.get('score_moyen_llm', 0):.1f}")
            resume.append(f"   Score moyen Baseline: {n2.get('score_moyen_baseline', 0):.1f}")

        # Niveau 4
        if "niveau4" in self.results:
            n4 = self.results["niveau4"]
            resume.append(f"\n📊 NIVEAU 4 - COMPARAISON STATISTIQUE")
            resume.append(f"   Vainqueur: {n4.get('vainqueur', 'N/A')}")
            baseline = n4.get('baseline', {})
            llm = n4.get('llm', {})
            resume.append(f"   Baseline - Réduction bruit: {baseline.get('reduction_bruit', 0):.1f}%")
            resume.append(f"   LLM - Réduction bruit: {llm.get('reduction_bruit', 0):.1f}%")

        resume.append("\n" + "=" * 80)
        return "\n".join(resume)