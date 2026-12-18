"""
11. Hafta - Hatasız Temel Kurulum (Leakage-Free Baseline) Betiği.

Amaç:
    - PhiUSIIL veri setini temizlemek ve ÖNCE alan adına göre gruplu eğitim/test
      bölmesi (StratifiedGroupKFold, 5 katın ilk bölmesi: ~%80 eğitim / %20 test)
      yapmak.
    - Eğitim ve test kümeleri arasında ortak alan adı olmadığını (0 örtüşme)
      doğrulamak.
    - Ön işleme adımlarını (StandardScaler) yalnızca eğitim verisinden öğrenen
      scikit-learn Pipeline ile tek bir modelin (Lojistik Regresyon) ilk
      sonuçlarını almak.
    - Danışman geri bildirimi (Madde 1 ve 3) doğrultusunda hem 'full' (14 öznitelik)
      hem 'no_artifact' (11 öznitelik: url_length, is_https, subdomain_count hariç)
      koşullarında PhiUSIIL test sonucunu ve Kaggle farklı kaynak önizlemesini
      raporlayıp results/week11_baseline_results.csv dosyasına kaydetmek.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import clean_url_dataset, load_kaggle_malicious_urls, load_phiusiil
from src.features import FEATURE_SETS
from src.modeling import (
    build_url_pipeline,
    compute_classification_metrics,
    get_domain_grouped_splits,
)


def main() -> None:
    t0 = time.perf_counter()
    raw_dir = ROOT / "data" / "raw"
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("11. HAFTA - HATASIZ TEMEL KURULUM (LOJİSTİK REGRESYON + PIPELINE)")
    print("=" * 72)

    # 1) Veriyi yükle ve temizle (hazır öznitelikler kullanılmaz)
    phi_raw, _ = load_phiusiil(raw_dir=raw_dir)
    phi_df, phi_stats = clean_url_dataset(phi_raw)
    print(
        f"PhiUSIIL temiz veri: {phi_stats['clean_rows']:,} satır "
        f"(Meşru={phi_stats['clean_legit']:,}, Phishing={phi_stats['clean_phishing']:,}, "
        f"Benzersiz alan adı={phi_stats['unique_domains']:,})"
    )

    # Kaggle veri setini (varsa) farklı kaynak önizlemesi için yükle
    kag_df = None
    try:
        kag_raw, _ = load_kaggle_malicious_urls(raw_dir=raw_dir)
        kag_df, kag_stats = clean_url_dataset(kag_raw)
        print(
            f"Kaggle temiz veri  : {kag_stats['clean_rows']:,} satır "
            f"(Meşru={kag_stats['clean_legit']:,}, Phishing={kag_stats['clean_phishing']:,})"
        )
    except FileNotFoundError:
        print("Kaggle CSV bulunamadı; yalnızca PhiUSIIL içi temel kurulum çalıştırılacak.")

    # 2) ÖNCE eğitim/test bölmesi (alan adına göre gruplu, sızıntısız)
    splits = get_domain_grouped_splits(
        y=phi_df["label"].values,
        domain_groups=phi_df["domain_group"].values,
        n_splits=5,
        random_state=42,
    )
    train_idx, test_idx = splits[0]

    X_train_urls = phi_df["url"].iloc[train_idx].reset_index(drop=True)
    y_train = phi_df["label"].iloc[train_idx].values
    X_test_urls = phi_df["url"].iloc[test_idx].reset_index(drop=True)
    y_test = phi_df["label"].iloc[test_idx].values

    train_domains = set(phi_df["domain_group"].iloc[train_idx])
    test_domains = set(phi_df["domain_group"].iloc[test_idx])
    overlap_count = len(train_domains & test_domains)

    print("\n--- Bölme Doğrulaması (StratifiedGroupKFold, Fold 0, seed=42) ---")
    print(f"Eğitim kümesi         : {len(train_idx):,} satır (Phishing oranı: %{y_train.mean()*100:.2f})")
    print(f"Test kümesi           : {len(test_idx):,} satır (Phishing oranı: %{y_test.mean()*100:.2f})")
    print(f"Ortak alan adı sayısı : {overlap_count} (0 olmalı)")
    assert overlap_count == 0, "Eğitim ve test arasında alan adı sızıntısı var!"

    # 3) Her öznitelik koşulu için sızıntısız Pipeline eğit ve değerlendir
    rows: list[dict[str, object]] = []
    for cond_name, feat_list in FEATURE_SETS.items():
        print(f"\n--- Koşul: '{cond_name}' ({len(feat_list)} öznitelik) ---")
        print(f"Öznitelikler: {', '.join(feat_list)}")

        pipe = build_url_pipeline(
            model_name="logistic_regression",
            feature_set=cond_name,
            random_state=42,
        )
        # Pipeline.fit: öznitelik çıkarımı + StandardScaler YALNIZCA eğitim kümesinde öğrenilir
        pipe.fit(X_train_urls, y_train)

        # PhiUSIIL içi test
        y_pred_phi = pipe.predict(X_test_urls)
        m_phi = compute_classification_metrics(y_test, y_pred_phi)
        rows.append({
            "model": "logistic_regression",
            "feature_set": cond_name,
            "n_features": len(feat_list),
            "eval_dataset": "PhiUSIIL_test_fold0",
            "seed": 42,
            **m_phi,
        })
        print(
            f"  [PhiUSIIL Test] Acc={m_phi['accuracy']:.4f} | Prec={m_phi['precision']:.4f} | "
            f"Rec={m_phi['recall']:.4f} | F1={m_phi['f1']:.4f} | FPR={m_phi['fpr']:.4f} "
            f"(FP={m_phi['fp']:,}/{m_phi['fp'] + m_phi['tn']:,})"
        )

        # En etkili 5 Lojistik Regresyon katsayısı (yorumlanabilirlik kontrolü)
        coefs = pd.Series(pipe.named_steps["classifier"].coef_[0], index=feat_list)
        top_coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(5)
        print("  En büyük 5 standartlaştırılmış katsayı (+ phishing yönü, - meşru yönü):")
        for fname, cval in top_coefs.items():
            print(f"    {fname:24s}: {cval:+.4f}")

        # Farklı kaynak testi önizlemesi (Kaggle)
        if kag_df is not None:
            y_pred_kag = pipe.predict(kag_df["url"])
            m_kag = compute_classification_metrics(kag_df["label"].values, y_pred_kag)
            rows.append({
                "model": "logistic_regression",
                "feature_set": cond_name,
                "n_features": len(feat_list),
                "eval_dataset": "Kaggle_cross_dataset",
                "seed": 42,
                **m_kag,
            })
            print(
                f"  [Kaggle Cross ] Acc={m_kag['accuracy']:.4f} | Prec={m_kag['precision']:.4f} | "
                f"Rec={m_kag['recall']:.4f} | F1={m_kag['f1']:.4f} | FPR={m_kag['fpr']:.4f} "
                f"(FP={m_kag['fp']:,}/{m_kag['fp'] + m_kag['tn']:,})"
            )

    out_df = pd.DataFrame(rows)
    out_path = res_dir / "week11_baseline_results.csv"
    out_df.to_csv(out_path, index=False)

    print("\n" + "=" * 72)
    print(f"Sonuçlar kaydedildi: {out_path} (Süre: {time.perf_counter() - t0:.1f}s)")
    print("=" * 72)
    cols_show = ["feature_set", "eval_dataset", "accuracy", "precision", "recall", "f1", "fpr"]
    print(out_df[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
