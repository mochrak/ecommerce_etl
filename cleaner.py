# cleaner.py
"""
Pipeline Baseline — Règles de nettoyage hard-coded pour E-commerce.
Indépendant du LLM. Sert de référence pour la comparaison scientifique.
"""
import pandas as pd
import numpy as np
import time
import re
from typing import Tuple


class BaselineCleaner:
    """
    Nettoyage par règles déterministes.
    Chaque étape est loggée pour comparaison avec le pipeline LLM.
    """

    def __init__(self):
        self.log = []  # Journal des transformations

    def clean(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
        """
        Applique toutes les règles baseline et retourne (df_clean, rapport).
        """
        start = time.time()
        df = df.copy()
        initial_shape = df.shape

        # Étape 1 : Suppression des doublons stricts
        before = len(df)
        df = df.drop_duplicates()
        removed_dupes = before - len(df)
        self._log("Suppression doublons", f"{removed_dupes} lignes supprimées")

        # Étape 2 : Nettoyage des colonnes texte
        text_cols = df.select_dtypes(include=['object']).columns
        for col in text_cols:
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].replace({'nan': np.nan, 'None': np.nan, '': np.nan})
        self._log("Normalisation texte", f"{len(text_cols)} colonnes traitées")

        # Étape 3 : Imputation numérique par la médiane
        num_cols = df.select_dtypes(include=[np.number]).columns
        imputed = 0
        for col in num_cols:
            n_missing = df[col].isna().sum()
            if n_missing > 0:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                imputed += n_missing
        self._log("Imputation médiane", f"{imputed} valeurs imputées dans {len(num_cols)} colonnes")

        # Étape 4 : Imputation catégorielle par le mode
        cat_imputed = 0
        for col in text_cols:
            n_missing = df[col].isna().sum()
            if n_missing > 0 and not df[col].isna().all():
                mode_val = df[col].mode()
                if not mode_val.empty:
                    df[col] = df[col].fillna(mode_val[0])
                    cat_imputed += n_missing
        self._log("Imputation mode", f"{cat_imputed} valeurs texte imputées")

        # Étape 5 : Correction des prix négatifs
        price_cols = [c for c in df.columns if any(k in c.lower()
                      for k in ['price', 'prix', 'amount', 'montant', 'cost', 'total'])]
        price_fixed = 0
        for col in price_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                neg_mask = df[col] < 0
                df.loc[neg_mask, col] = df[col].abs()
                price_fixed += neg_mask.sum()
        self._log("Correction prix négatifs", f"{price_fixed} valeurs corrigées")

        # Étape 6 : Normalisation des emails (regex)
        email_cols = [c for c in df.columns if 'email' in c.lower() or 'mail' in c.lower()]
        for col in email_cols:
            email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
            invalid_mask = df[col].notna() & ~df[col].astype(str).str.match(email_pattern)
            df.loc[invalid_mask, col] = np.nan
            self._log(f"Validation email [{col}]", f"{invalid_mask.sum()} emails invalides remplacés")

        duration = time.time() - start

        rapport = {
            "methode": "Baseline (règles hard-coded)",
            "duree_s": round(duration, 3),
            "shape_avant": initial_shape,
            "shape_apres": df.shape,
            "doublons_supprimes": removed_dupes,
            "valeurs_imputees": imputed + cat_imputed,
            "prix_corriges": price_fixed,
            "transformations": self.log,
            "taux_correction": round((imputed + cat_imputed + removed_dupes) / max(initial_shape[0], 1) * 100, 2)
        }

        return df, rapport

    def _log(self, etape: str, detail: str):
        self.log.append({"etape": etape, "detail": detail, "timestamp": time.time()})


def apply_llm_strategy(df: pd.DataFrame, llm_strategy: dict) -> Tuple[pd.DataFrame, dict]:
    """
    Applique la stratégie générée par le LLM sur le DataFrame via Pandas.
    VERSION AMÉLIORÉE avec plus de méthodes reconnues.
    """
    start = time.time()
    df = df.copy()
    log = []
    applied = 0
    skipped = 0

    actions = llm_strategy.get("strategie_nettoyage", [])

    for action in actions:
        col = action.get("colonne", "")
        methode = action.get("methode", "").lower()
        action_type = action.get("action", "").lower()

        if col not in df.columns:
            skipped += 1
            log.append({"action": action_type, "colonne": col, "statut": "ignoré — colonne absente"})
            continue

        try:
            # ===== IMPUTATION =====
            if "médiane" in methode or "median" in methode:
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].fillna(df[col].median())
                    applied += 1
                    log.append({"action": action_type, "colonne": col, "statut": "appliqué (médiane)"})
                else:
                    skipped += 1
                    log.append({"action": action_type, "colonne": col, "statut": "colonne non numérique"})

            elif "mode" in methode or "valeur la plus fréquente" in methode:
                mode_v = df[col].mode()
                if not mode_v.empty:
                    df[col] = df[col].fillna(mode_v[0])
                    applied += 1
                    log.append({"action": action_type, "colonne": col, "statut": "appliqué (mode)"})
                else:
                    skipped += 1
                    log.append({"action": action_type, "colonne": col, "statut": "pas de mode trouvé"})

            elif "valeur par défaut" in methode or "remplacement par" in methode:
                # Remplir avec la valeur la plus fréquente (mode)
                mode_v = df[col].mode()
                if not mode_v.empty:
                    df[col] = df[col].fillna(mode_v[0])
                    applied += 1
                    log.append({"action": action_type, "colonne": col, "statut": "appliqué (valeur défaut)"})
                else:
                    skipped += 1
                    log.append({"action": action_type, "colonne": col, "statut": "impossible"})

            # ===== SUPPRESSION =====
            elif "suppression colonne" in action_type or "drop column" in methode or "supprimer la colonne" in methode:
                df = df.drop(columns=[col])
                applied += 1
                log.append({"action": action_type, "colonne": col, "statut": "colonne supprimée"})

            elif "suppression lignes" in action_type or "dropna" in methode or "supprimer les lignes" in methode:
                before = len(df)
                df = df.dropna(subset=[col])
                removed = before - len(df)
                applied += 1
                log.append({"action": action_type, "colonne": col, "statut": f"{removed} lignes supprimées"})

            # ===== NETTOYAGE TEXTE =====
            elif "normalisation" in methode or "standardisation" in methode or "nettoyage" in methode:
                if df[col].dtype == object:
                    df[col] = df[col].astype(str).str.strip().str.lower().str.title()
                    applied += 1
                    log.append({"action": action_type, "colonne": col, "statut": "normalisé"})
                else:
                    skipped += 1
                    log.append({"action": action_type, "colonne": col, "statut": "colonne non texte"})

            # ===== VALIDATION EMAIL =====
            elif "validation" in methode or "email" in methode or "adresse" in methode:
                if df[col].dtype == object:
                    email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
                    invalid_mask = df[col].notna() & ~df[col].astype(str).str.match(email_pattern)
                    invalid_count = invalid_mask.sum()
                    df.loc[invalid_mask, col] = np.nan
                    applied += 1
                    log.append({"action": action_type, "colonne": col, "statut": f"{invalid_count} emails invalides marqués"})
                else:
                    skipped += 1
                    log.append({"action": action_type, "colonne": col, "statut": "colonne non texte"})

            # ===== CONVERSION DATETIME =====
            elif "datetime" in methode or "to_datetime" in methode or "format" in methode:
                try:
                    df[col] = pd.to_datetime(df[col], errors='coerce')
                    applied += 1
                    log.append({"action": action_type, "colonne": col, "statut": "converti en datetime"})
                except Exception as e:
                    skipped += 1
                    log.append({"action": action_type, "colonne": col, "statut": f"erreur conversion: {str(e)[:30]}"})

            # ===== CORRECTION VALEURS NEGATIVES =====
            elif "négatif" in methode or "prix" in methode or "valeur absolue" in methode:
                if pd.api.types.is_numeric_dtype(df[col]):
                    neg_mask = df[col] < 0
                    if neg_mask.any():
                        df.loc[neg_mask, col] = df[col].abs()
                        applied += 1
                        log.append({"action": action_type, "colonne": col, "statut": f"{neg_mask.sum()} valeurs négatives corrigées"})
                    else:
                        skipped += 1
                        log.append({"action": action_type, "colonne": col, "statut": "aucune valeur négative"})
                else:
                    skipped += 1
                    log.append({"action": action_type, "colonne": col, "statut": "colonne non numérique"})

            # ===== SUPPRESSION DOUBLONS =====
            elif "doublon" in methode or "deduplication" in methode or "unique" in methode:
                before = len(df)
                df = df.drop_duplicates()
                removed = before - len(df)
                applied += 1
                log.append({"action": action_type, "colonne": col, "statut": f"{removed} doublons supprimés"})

            else:
                skipped += 1
                log.append({"action": action_type, "colonne": col, "statut": f"méthode non reconnue: {methode[:30]}"})

        except Exception as e:
            skipped += 1
            log.append({"action": action_type, "colonne": col, "statut": f"erreur: {str(e)[:50]}"})

    duration = time.time() - start
    rapport = {
        "methode": "LLM (Llama 3)",
        "duree_s": round(duration, 3),
        "actions_appliquees": applied,
        "actions_ignorees": skipped,
        "total_actions": len(actions),
        "transformations": log,
        "taux_execution": round(applied / max(len(actions), 1) * 100, 2) if len(actions) > 0 else 0
    }

    return df, rapport