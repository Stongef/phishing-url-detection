"""
12. ve 13. Hafta - Tek Komutluk Tekrarlanabilir Deney Altyapısı.

Özellikler:
    - Tüm deneyleri tek komutla çalıştırır.
    - Her deneyi 5 farklı rastgele tohumla (random seed: varsayılan 42, 100, 202, 303, 404)
      tekrarlar; her tohumda alan adına göre gruplanmış ve sınıf oranı korunmuş
      (StratifiedGroupKFold) ~%80/%20 bölme yapar ve 0 alan adı örtüşmesini doğrular.
    - Öğrenilen tüm ön işleme adımlarını (StandardScaler) yalnızca eğitim kümesinden
      öğrenen scikit-learn Pipeline kullanır.
    - Her metrik (Accuracy, Precision, Recall, F1, FPR) için ortalama ± standart sapma
      hesaplar ve hem ham çalıştırma sonuçlarını (*_runs.csv) hem de özet tabloyu
      (*_summary.csv) results/ klasörüne kaydeder.

Kullanım örnekleri:
    # 13. Hafta Pilot Çalışma (1 veri seti, 1 model, 1 koşul, 5 tohum):
    python scripts/run_experiments.py --pilot

    # Lojistik Regresyon ile 3 koşul + Kaggle farklı kaynak testi:
    python scripts/run_experiments.py --models logistic_regression --feature-sets full no_artifact domain_only --cross-dataset --output-prefix week13_lr_conditions

    # Bahar dönemi tam deney matrisi (3 model x 3 koşul x 5 tohum + Kaggle):
    python scripts/run_experiments.py --cross-dataset --output-prefix full_benchmark
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import clean_url_dataset, load_kaggle_malicious_urls, load_phiusiil
from src.features import ALL_COMPUTABLE_FEATURES, FEATURE_SETS, extract_url_features_df
from src.modeling import (
    DEFAULT_SEEDS,
    aggregate_experiment_runs,
    build_classifier_pipeline,
    compute_classification_metrics,
    get_seed_domain_split,
)

AVAILABLE_MODELS = ("logistic_regression", "decision_tree", "random_forest")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phishing URL tespiti tek komutluk tekrarlanabilir deney betiği."
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="13. hafta pilot modu: yalnız PhiUSIIL, logistic_regression ve 'full' koşulu (5 tohum).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=AVAILABLE_MODELS,
        default=list(AVAILABLE_MODELS),
        help="Çalıştırılacak modeller.",
    )
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        choices=list(FEATURE_SETS.keys()),
        default=list(FEATURE_SETS.keys()),
        help="Çalıştırılacak öznitelik koşulları.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
        help="Tekrarlanabilir rastgele tohum listesi (varsayılan: 42 100 202 303 404).",
    )
    parser.add_argument(
        "--cross-dataset",
        action="store_true",
        help="Her eğitilen modeli Kaggle Malicious URLs veri seti üzerinde de sınar.",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=None,
        help="CSV çıktı dosyası öneki (varsayılan: pilot modda 'pilot', diğerinde 'experiments').",
    )
    return parser.parse_args(argv)


def run_experiments(
    models: list[str],
    feature_sets: list[str],
    seeds: list[int],
    cross_dataset: bool,
    output_prefix: str,
    raw_dir: Path | None = None,
    res_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Belirtilen modeller, koşullar ve tohumlar için tüm deneyleri yürütür ve CSV'ye kaydeder."""
    t_start = time.perf_counter()
    raw_dir = raw_dir or (ROOT / "data" / "raw")
    res_dir = res_dir or (ROOT / "results")
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("PHISHING URL DENEY ALTYAPISI")
    print("=" * 76)
    print(f"Modeller       : {models}")
    print(f"Koşullar       : {feature_sets}")
    print(f"Tohumlar (seed): {seeds} ({len(seeds)} tekrar)")
    print(f"Farklı kaynak  : {'Açık (Kaggle)' if cross_dataset else 'Kapalı (Yalnız PhiUSIIL)'}")
    print(f"Çıktı öneki    : {output_prefix}")

    # 1) PhiUSIIL veri setini yükle, temizle ve durumsuz (stateless) URL özniteliklerini çıkar
    phi_raw, _ = load_phiusiil(raw_dir=raw_dir)
    phi_df, phi_stats = clean_url_dataset(phi_raw)
    print(
        f"\nPhiUSIIL temiz : {phi_stats['clean_rows']:,} satır "
        f"(Meşru={phi_stats['clean_legit']:,}, Phishing={phi_stats['clean_phishing']:,}, "
        f"Alan adı={phi_stats['unique_domains']:,})"
    )

    needed_features = list(
        dict.fromkeys(f for fs in feature_sets for f in FEATURE_SETS[fs])
    )
    print(f"Durumsuz URL öznitelikleri çıkarılıyor ({len(needed_features)} sütun)...")
    t_feat = time.perf_counter()
    X_phi_all = extract_url_features_df(phi_df["url"], feature_names=needed_features)
    y_phi = phi_df["label"].values
    domains_phi = phi_df["domain_group"].values
    print(f"  PhiUSIIL öznitelik çıkarımı tamamlandı ({time.perf_counter() - t_feat:.1f}s).")

    X_kag_all = None
    y_kag = None
    if cross_dataset:
        kag_raw, _ = load_kaggle_malicious_urls(raw_dir=raw_dir)
        kag_df, kag_stats = clean_url_dataset(kag_raw)
        print(
            f"Kaggle temiz   : {kag_stats['clean_rows']:,} satır "
            f"(Meşru={kag_stats['clean_legit']:,}, Phishing={kag_stats['clean_phishing']:,})"
        )
        t_kf = time.perf_counter()
        X_kag_all = extract_url_features_df(kag_df["url"], feature_names=needed_features)
        y_kag = kag_df["label"].values
        print(f"  Kaggle öznitelik çıkarımı tamamlandı ({time.perf_counter() - t_kf:.1f}s).")

    # 2) Her tohum için alan adına göre gruplu bölme indekslerini önceden üret ve doğrula
    seed_splits: dict[int, tuple] = {}
    for seed in seeds:
        tr_idx, te_idx = get_seed_domain_split(y_phi, domains_phi, seed=seed, n_splits=5)
        seed_splits[seed] = (tr_idx, te_idx)

    # 3) Tüm (model x koşul x tohum) deneylerini çalıştır
    run_rows: list[dict[str, object]] = []
    total_jobs = len(models) * len(feature_sets) * len(seeds)
    job_idx = 0

    print("\n--- Deneyler Çalıştırılıyor ---")
    for model_name in models:
        for feat_set in feature_sets:
            feat_cols = list(FEATURE_SETS[feat_set])
            X_phi_sub = X_phi_all[feat_cols]
            X_kag_sub = X_kag_all[feat_cols] if X_kag_all is not None else None

            for seed in seeds:
                job_idx += 1
                t_job = time.perf_counter()
                tr_idx, te_idx = seed_splits[seed]

                # Ön işleme (StandardScaler) Pipeline içinde YALNIZCA eğitim kümesinde fit edilir
                pipe = build_classifier_pipeline(model_name=model_name, random_state=seed)
                pipe.fit(X_phi_sub.iloc[tr_idx], y_phi[tr_idx])

                # PhiUSIIL test değerlendirmesi
                y_pred_phi = pipe.predict(X_phi_sub.iloc[te_idx])
                m_phi = compute_classification_metrics(y_phi[te_idx], y_pred_phi)
                elapsed = round(time.perf_counter() - t_job, 2)

                run_rows.append({
                    "model": model_name,
                    "feature_set": feat_set,
                    "n_features": len(feat_cols),
                    "eval_dataset": "PhiUSIIL_test",
                    "seed": seed,
                    "train_size": int(len(tr_idx)),
                    "domain_overlap": 0,
                    **m_phi,
                    "elapsed_sec": elapsed,
                })
                print(
                    f"[{job_idx:02d}/{total_jobs:02d}] {model_name:19s} | {feat_set:11s} | "
                    f"seed={seed:<3d} | PhiUSIIL: Acc={m_phi['accuracy']:.4f} "
                    f"F1={m_phi['f1']:.4f} FPR={m_phi['fpr']:.4f} ({elapsed:.1f}s)"
                )

                # İsteğe bağlı Kaggle farklı kaynak testi
                if cross_dataset and X_kag_sub is not None and y_kag is not None:
                    y_pred_kag = pipe.predict(X_kag_sub)
                    m_kag = compute_classification_metrics(y_kag, y_pred_kag)
                    run_rows.append({
                        "model": model_name,
                        "feature_set": feat_set,
                        "n_features": len(feat_cols),
                        "eval_dataset": "Kaggle_cross",
                        "seed": seed,
                        "train_size": int(len(tr_idx)),
                        "domain_overlap": 0,
                        **m_kag,
                        "elapsed_sec": round(time.perf_counter() - t_job, 2),
                    })
                    print(
                        f"        {'':19s} | {'':11s} |          | "
                        f"Kaggle  : Acc={m_kag['accuracy']:.4f} "
                        f"F1={m_kag['f1']:.4f} FPR={m_kag['fpr']:.4f}"
                    )

    runs_df = pd.DataFrame(run_rows)
    summary_df = aggregate_experiment_runs(runs_df)

    runs_path = res_dir / f"{output_prefix}_runs.csv"
    summary_path = res_dir / f"{output_prefix}_summary.csv"
    runs_df.to_csv(runs_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 76)
    print(f"ÖZET TABLO (Ortalama ± Standart Sapma, n={len(seeds)} tohum)")
    print("=" * 76)
    show_cols = [
        "model",
        "feature_set",
        "eval_dataset",
        "accuracy_mean_pm_std",
        "precision_mean_pm_std",
        "recall_mean_pm_std",
        "f1_mean_pm_std",
        "fpr_mean_pm_std",
    ]
    print(summary_df[show_cols].to_string(index=False))
    print(f"\nHam sonuçlar : {runs_path}")
    print(f"Özet sonuçlar: {summary_path}")
    print(f"Toplam süre  : {time.perf_counter() - t_start:.1f}s")
    return runs_df, summary_df


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.pilot:
        models = ["logistic_regression"]
        feature_sets = ["full"]
        cross_dataset = False
        output_prefix = args.output_prefix or "pilot"
    else:
        models = args.models
        feature_sets = args.feature_sets
        cross_dataset = args.cross_dataset
        output_prefix = args.output_prefix or "experiments"

    run_experiments(
        models=models,
        feature_sets=feature_sets,
        seeds=args.seeds,
        cross_dataset=cross_dataset,
        output_prefix=output_prefix,
    )


if __name__ == "__main__":
    main()
