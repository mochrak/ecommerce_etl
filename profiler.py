# profiler.py
"""
Profilage automatique de CSV E-commerce — détection d'anomalies métier
"""
import pandas as pd
import numpy as np
from datetime import datetime
import chardet
import json


def detect_encoding(file_path_or_bytes):
    """Détecte l'encodage d'un fichier CSV."""
    raw = file_path_or_bytes if isinstance(file_path_or_bytes, bytes) else open(file_path_or_bytes, 'rb').read()
    result = chardet.detect(raw[:100000])
    return result.get('encoding', 'utf-8') or 'utf-8'


def load_csv_smart(uploaded_file):
    """
    Charge un CSV avec détection automatique du séparateur et de l'encodage.
    Retourne: (DataFrame, metadata_dict)
    """
    raw_bytes = uploaded_file.read()
    encoding = detect_encoding(raw_bytes)
    uploaded_file.seek(0)

    # Essai avec différents séparateurs
    for sep in [',', ';', '\t', '|']:
        try:
            df = pd.read_csv(uploaded_file, sep=sep, encoding=encoding, 
                           low_memory=False, on_bad_lines='skip')
            uploaded_file.seek(0)
            if len(df.columns) > 1:
                return df, {"encoding": encoding, "separator": sep, "rows": len(df), "cols": len(df.columns)}
        except Exception:
            uploaded_file.seek(0)
            continue

    raise ValueError("Impossible de parser ce CSV avec les séparateurs standards.")


def profile_dataframe(df: pd.DataFrame, filename: str) -> dict:
    """
    Génère un profil complet d'un DataFrame pour le LLM et l'UI.
    """
    profile = {
        "filename": filename,
        "shape": {"rows": len(df), "columns": len(df.columns)},
        "columns": [],
        "anomalies_detectees": [],
        "score_qualite_global": 0.0,
        "timestamp": datetime.now().isoformat()
    }

    total_score = []

    for col in df.columns:
        series = df[col]
        col_type = _infer_semantic_type(series, col)
        missing_pct = series.isna().mean() * 100
        unique_count = series.nunique()
        duplicate_pct = (1 - unique_count / max(len(series), 1)) * 100

        col_info = {
            "name": col,
            "dtype": str(series.dtype),
            "semantic_type": col_type,
            "missing_pct": round(missing_pct, 2),
            "unique_values": unique_count,
            "duplicate_pct": round(duplicate_pct, 2),
            "sample_values": series.dropna().head(5).tolist()
        }

        # Métriques numériques
        if pd.api.types.is_numeric_dtype(series):
            col_info["stats"] = {
                "min": float(series.min()) if not series.isna().all() else None,
                "max": float(series.max()) if not series.isna().all() else None,
                "mean": float(series.mean()) if not series.isna().all() else None,
                "std": float(series.std()) if not series.isna().all() else None,
                "zeros_pct": round((series == 0).mean() * 100, 2),
                "negatives_pct": round((series < 0).mean() * 100, 2)
            }
            # Anomalie : prix négatifs
            if col_type == "price" and (series < 0).any():
                profile["anomalies_detectees"].append({
                    "type": "Prix négatif",
                    "colonne": col,
                    "severite": "haute",
                    "count": int((series < 0).sum())
                })
            # Anomalie : outliers IQR
            if not series.isna().all():
                q1, q3 = series.quantile(0.25), series.quantile(0.75)
                iqr = q3 - q1
                outliers = ((series < q1 - 3 * iqr) | (series > q3 + 3 * iqr)).sum()
                if outliers > 0:
                    profile["anomalies_detectees"].append({
                        "type": "Outlier IQR (3×)",
                        "colonne": col,
                        "severite": "moyenne",
                        "count": int(outliers)
                    })

        # Anomalie : valeurs manquantes critiques
        if missing_pct > 30:
            profile["anomalies_detectees"].append({
                "type": "Valeurs manquantes critiques",
                "colonne": col,
                "severite": "haute" if missing_pct > 60 else "moyenne",
                "count": int(series.isna().sum())
            })

        # Score qualité par colonne (100 = parfait)
        col_score = max(0, 100 - missing_pct - (duplicate_pct * 0.3))
        total_score.append(col_score)

        profile["columns"].append(col_info)

    profile["score_qualite_global"] = round(np.mean(total_score), 2) if total_score else 0.0
    return profile


def _infer_semantic_type(series: pd.Series, col_name: str) -> str:
    """Infère le type sémantique E-commerce d'une colonne."""
    name_lower = col_name.lower()

    price_keywords = ['price', 'prix', 'amount', 'montant', 'cost', 'coût', 'revenue', 'total', 'subtotal']
    date_keywords = ['date', 'time', 'timestamp', 'created', 'updated', 'ordered', 'shipped']
    id_keywords = ['id', 'sku', 'ref', 'code', 'uid', 'uuid']
    qty_keywords = ['qty', 'quantity', 'quantite', 'stock', 'count']
    email_keywords = ['email', 'mail', 'courriel']
    cat_keywords = ['category', 'categorie', 'type', 'genre', 'segment']

    for kw in price_keywords:
        if kw in name_lower:
            return "price"
    for kw in date_keywords:
        if kw in name_lower:
            return "date"
    for kw in id_keywords:
        if kw in name_lower:
            return "identifier"
    for kw in qty_keywords:
        if kw in name_lower:
            return "quantity"
    for kw in email_keywords:
        if kw in name_lower:
            return "email"
    for kw in cat_keywords:
        if kw in name_lower:
            return "category"

    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "text"


def profile_to_llm_string(profile: dict) -> str:
    """Convertit un profil en string compact pour le contexte LLM."""
    lines = [
        f"Fichier: {profile['filename']}",
        f"Dimensions: {profile['shape']['rows']} lignes × {profile['shape']['columns']} colonnes",
        f"Score qualité: {profile['score_qualite_global']}/100",
        f"Anomalies: {len(profile['anomalies_detectees'])} détectées",
        "\nColonnes:"
    ]
    for col in profile['columns']:
        lines.append(
            f"  - {col['name']} [{col['semantic_type']}] | "
            f"Manquants: {col['missing_pct']}% | "
            f"Uniques: {col['unique_values']}"
        )
    if profile['anomalies_detectees']:
        lines.append("\nAnomalies:")
        for a in profile['anomalies_detectees']:
            lines.append(f"  ⚠ [{a['severite'].upper()}] {a['type']} dans '{a['colonne']}' ({a['count']} cas)")
    return "\n".join(lines)