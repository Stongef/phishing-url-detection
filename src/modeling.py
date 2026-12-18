"""
Veri sızıntısız (leakage-free) bölme, scikit-learn Pipeline kurulumu ve metrik hesaplama modülü.

Tasarım kararları (11–12. hafta ve danışman geri bildirimi uyumlu):
    - Bölme: StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed),
      grup değişkeni = kayıtlı alan adı ('domain_group').
      5 farklı rastgele tohum (ör. [42, 100, 202, 303, 404]) ile 5 ayrı
      alan adına göre gruplanmış ve sınıf oranı korunmuş ~%80/%20 eğitim/test
      bölmesi üretilir. Her bölmede eğitim ve test arasında ortak alan adı sayısı 0'dır.
    - Ön işleme: StandardScaler yalnızca eğitim kümesinden öğrenilir (Pipeline içinde).
    - Metrikler: Accuracy, Precision, Recall, F1 ve False Positive Rate (FPR)
      + karışıklık matrisi (TP, FP, TN, FN). Pozitif sınıf: 1 = Phishing.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features import URLFeatureExtractor

DEFAULT_SEEDS: tuple[int, ...] = (42, 100, 202, 303, 404)


def get_domain_grouped_splits(
    y: np.ndarray | pd.Series,
    domain_groups: np.ndarray | pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Tek bir tohum için alan adına göre gruplanmış k-katlı bölme indeksleri üretir."""
    y_arr = np.asarray(y)
    g_codes, _ = pd.factorize(np.asarray(domain_groups), sort=False)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for train_idx, test_idx in sgkf.split(np.zeros(len(y_arr)), y_arr, groups=g_codes):
        overlap = set(g_codes[train_idx]) & set(g_codes[test_idx])
        if overlap:
            raise RuntimeError(f"Alan adı sızıntısı tespit edildi! Ortak alan adı: {len(overlap)}")
        splits.append((train_idx, test_idx))
    return splits


def get_seed_domain_split(
    y: np.ndarray | pd.Series,
    domain_groups: np.ndarray | pd.Series,
    seed: int = 42,
    n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Belirli bir rastgele tohum için alan adına göre gruplu ~%80/%20 eğitim/test bölmesi döndürür."""
    y_arr = np.asarray(y)
    g_codes, _ = pd.factorize(np.asarray(domain_groups), sort=False)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(np.zeros(len(y_arr)), y_arr, groups=g_codes))
    overlap = set(g_codes[train_idx]) & set(g_codes[test_idx])
    if overlap:
        raise RuntimeError(
            f"seed={seed} bölmesinde alan adı sızıntısı tespit edildi! Ortak: {len(overlap)}"
        )
    return train_idx, test_idx


def build_classifier(model_name: str, random_state: int = 42):
    """Projedeki standart sınıflandırıcılardan birini döndürür."""
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=random_state)
    if model_name == "decision_tree":
        return DecisionTreeClassifier(random_state=random_state)
    if model_name == "random_forest":
        return RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
    raise ValueError(
        f"Bilinmeyen model_name='{model_name}'. "
        "Seçenekler: 'logistic_regression', 'decision_tree', 'random_forest'"
    )


def build_url_pipeline(
    model_name: str = "logistic_regression",
    feature_set: str = "full",
    feature_names: Sequence[str] | None = None,
    random_state: int = 42,
    use_scaler: bool | None = None,
) -> Pipeline:
    """Ham URL'den tahmine kadar uçtan uca veri sızıntısız scikit-learn Pipeline kurar."""
    if use_scaler is None:
        use_scaler = model_name == "logistic_regression"

    steps: list[tuple[str, Any]] = [
        ("features", URLFeatureExtractor(feature_set=feature_set, feature_names=feature_names)),
    ]
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", build_classifier(model_name, random_state=random_state)))
    return Pipeline(steps)


def build_classifier_pipeline(
    model_name: str = "logistic_regression",
    random_state: int = 42,
    use_scaler: bool | None = None,
) -> Pipeline:
    """Durumsuz öznitelik matrisi üzerinde çalışan, veri sızıntısız Pipeline (scaler + model).

    Çoklu tohum / çoklu model deneylerinde durumsuz URL özniteliklerini tekrar tekrar
    hesaplamadan aynı matematiksel sonucu hızlı üretmek için kullanılır.
    Ön işleme (StandardScaler) yine yalnızca eğitim kümesinde fit edilir.
    """
    if use_scaler is None:
        use_scaler = model_name == "logistic_regression"

    steps: list[tuple[str, Any]] = []
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", build_classifier(model_name, random_state=random_state)))
    return Pipeline(steps)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float | int]:
    """İkili sınıflandırma (1 = Phishing, 0 = Meşru) için tüm proje metriklerini hesaplar."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "accuracy": float(accuracy_score(y_t, y_p)),
        "precision": float(precision_score(y_t, y_p, zero_division=0)),
        "recall": float(recall_score(y_t, y_p, zero_division=0)),
        "f1": float(f1_score(y_t, y_p, zero_division=0)),
        "fpr": fpr,
        "fp": int(fp),
        "tp": int(tp),
        "tn": int(tn),
        "fn": int(fn),
        "test_size": int(len(y_t)),
    }


def aggregate_experiment_runs(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Farklı tohumlarla çalışan deney satırlarından ortalama ± standart sapma özeti üretir."""
    group_cols = ["model", "feature_set", "n_features", "eval_dataset"]
    metric_cols = ["accuracy", "precision", "recall", "f1", "fpr"]

    summary_rows: list[dict[str, Any]] = []
    for keys, grp in runs_df.groupby(group_cols, sort=False):
        row: dict[str, Any] = dict(zip(group_cols, keys))
        row["n_runs"] = int(len(grp))
        for m in metric_cols:
            mean_val = float(grp[m].mean())
            std_val = float(grp[m].std(ddof=1)) if len(grp) > 1 else 0.0
            row[f"{m}_mean"] = round(mean_val, 6)
            row[f"{m}_std"] = round(std_val, 6)
            row[f"{m}_mean_pm_std"] = f"{mean_val:.4f} ± {std_val:.4f}"
        row["fp_mean"] = round(float(grp["fp"].mean()), 1)
        row["fp_std"] = round(float(grp["fp"].std(ddof=1)) if len(grp) > 1 else 0.0, 1)
        summary_rows.append(row)

    return pd.DataFrame(summary_rows)
