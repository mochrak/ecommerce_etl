# utils.py
"""
Utilitaires partagés — Fonctions communes à tous les modules.
"""
import pandas as pd
import numpy as np
import json
import datetime
from typing import Dict, Any, List, Optional


def convert_to_serializable(obj: Any) -> Any:
    """
    Convertit tous les types non-sérialisables en types Python standard.
    Utilisé pour éviter les erreurs JSON avec numpy/pandas.
    """
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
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
    elif isinstance(obj, (pd.Timestamp, pd.Timedelta)):
        return str(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    else:
        return obj


def safe_json_dumps(obj: Any, indent: int = 2, **kwargs) -> str:
    """
    JSON dumps sûr qui convertit les types non-sérialisables.
    
    Paramètres:
        obj: L'objet à sérialiser
        indent: Nombre d'espaces pour l'indentation (défaut: 2)
        **kwargs: Autres paramètres JSON (sort_keys, etc.)
    
    Utilisation:
        safe_json_dumps(obj, indent=2)
        safe_json_dumps(obj, indent=2, sort_keys=True)
    """
    converted = convert_to_serializable(obj)
    return json.dumps(
        converted,
        ensure_ascii=False,
        indent=indent,
        **kwargs
    )


def compare_dataframes(df1: pd.DataFrame, df2: pd.DataFrame) -> Dict[str, Any]:
    """
    Compare deux DataFrames et retourne les statistiques de différence.
    """
    return {
        "shape_avant": df1.shape,
        "shape_apres": df2.shape,
        "lignes_perdues": df1.shape[0] - df2.shape[0],
        "colonnes_perdues": df1.shape[1] - df2.shape[1],
        "valeurs_manquantes_avant": int(df1.isna().sum().sum()),
        "valeurs_manquantes_apres": int(df2.isna().sum().sum()),
        "doublons_avant": int(df1.duplicated().sum()),
        "doublons_apres": int(df2.duplicated().sum())
    }


def calculate_quality_score(df: pd.DataFrame) -> float:
    """
    Calcule un score de qualité global (0-100) pour un DataFrame.
    
    Formule:
    - Complétude (50%) : 100 - % manquants
    - Unicité (30%) : 100 - % doublons
    - Cohérence (20%) : moyenne des autres métriques
    """
    completeness = (1 - df.isna().mean().mean()) * 100
    uniqueness = (1 - df.duplicated().mean()) * 100
    coherence = (completeness + uniqueness) / 2

    score = (completeness * 0.5) + (uniqueness * 0.3) + (coherence * 0.2)
    return float(round(max(0, min(100, score)), 2))


def format_metric(value: float, unit: str = "") -> str:
    """Formate un nombre pour affichage lisible."""
    if isinstance(value, float):
        return f"{value:.2f} {unit}".strip()
    return f"{value} {unit}".strip()


def get_column_quality_profile(series: pd.Series) -> Dict[str, Any]:
    """
    Retourne un profil détaillé de qualité pour une colonne.
    """
    return {
        "name": series.name,
        "dtype": str(series.dtype),
        "missing_pct": float(round(series.isna().mean() * 100, 2)),
        "unique_count": int(series.nunique()),
        "unique_pct": float(round((series.nunique() / len(series)) * 100, 2)),
        "duplicate_count": int(series.duplicated().sum()),
        "sample_values": series.dropna().head(3).tolist()
    }