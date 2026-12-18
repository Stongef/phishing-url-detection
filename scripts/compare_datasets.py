"""
PhiUSIIL (UCI) ve Kaggle Malicious URLs veri setlerinin kapsamlı karşılaştırmalı EDA betiği.

Üretilen çıktılar:
    - Konsolda detaylı temizlik, biçim, öznitelik önizleme, örtüşme ve örnek URL raporu
    - results/eda_cleaning_summary.csv
    - results/eda_format_comparison.csv
    - results/eda_feature_preview.csv
    - figures/eda_class_distribution.png
    - figures/eda_url_length_comparison.png
    - figures/eda_format_comparison.png
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Proje kökünü sys.path'e ekle
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import (
    clean_url_dataset,
    extract_host,
    load_kaggle_malicious_urls,
    load_phiusiil,
)

SUSPICIOUS_WORDS = [
    "login",
    "signin",
    "verify",
    "secure",
    "account",
    "update",
    "confirm",
    "banking",
    "password",
    "credential",
    "wallet",
    "paypal",
    "support",
    "service",
    "webscr",
]
SUSPICIOUS_PATTERN = re.compile("|".join(SUSPICIOUS_WORDS), re.IGNORECASE)
IPV4_REGEX = r"^\d{1,3}(?:\.\d{1,3}){3}$"


def compute_format_and_preview_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Her URL için biçim ve temel öznitelik önizleme sütunlarını hesaplar."""
    u = df["url"].astype(str).str.strip()
    u_low = u.str.lower()

    out = pd.DataFrame(index=df.index)
    out["label"] = df["label"].values
    out["url_len"] = u.str.len()

    # Şema biçimi
    out["is_https"] = u_low.str.startswith("https://")
    out["is_http"] = u_low.str.startswith("http://")
    out["no_scheme"] = ~(out["is_https"] | out["is_http"])

    # www. ve sondaki '/'
    no_scheme_str = u_low.str.replace(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", regex=True)
    out["has_www"] = no_scheme_str.str.startswith("www.")
    out["ends_with_slash"] = u.str.endswith("/")

    # Yapısal bileşenler
    after_host = no_scheme_str.str.extract(r"^[^/?#]*(.*)$")[0].fillna("")
    path_part = after_host.str.split(r"[?#]", n=1, regex=True).str[0].str.strip("/")
    out["has_path"] = path_part != ""
    out["has_query"] = after_host.str.contains("?", regex=False)
    out["has_fragment"] = after_host.str.contains("#", regex=False)

    # IP ve alt alan adı (www. hariç)
    host_no_www = extract_host(u).str.replace(r"^www\.", "", regex=True)
    out["is_ip"] = host_no_www.str.match(IPV4_REGEX) | host_no_www.str.match(r"^\[.*\]$")
    out["has_subdomain_no_www"] = (host_no_www != df["domain_group"]) & (~out["is_ip"])

    # Planlanan özniteliklerin önizlemesi
    out["dot_count"] = u.str.count(r"\.")
    out["hyphen_count"] = u.str.count("-")
    out["digit_count"] = u.str.count(r"\d")
    out["has_at"] = u.str.contains("@", regex=False)
    out["has_html_amp"] = u_low.str.contains("&amp;", regex=False)
    out["suspicious_word_count"] = u_low.str.count(SUSPICIOUS_PATTERN)
    out["has_suspicious_word"] = out["suspicious_word_count"] > 0

    return out


def summarize_by_dataset_and_class(
    datasets: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """İki veri seti x iki sınıf (Meşru/Phishing) için biçim ve öznitelik özet tabloları üretir."""
    format_cols = {
        "is_https": "https:// (%)",
        "is_http": "http:// (%)",
        "no_scheme": "Şemasız / öneksiz (%)",
        "has_www": "www. öneki (%)",
        "ends_with_slash": "Sonda '/' (%)",
        "has_path": "Yolu (path) var (%)",
        "has_query": "Sorgu (?) var (%)",
        "has_fragment": "Parça (#) var (%)",
        "has_subdomain_no_www": "Alt alan adı var (www hariç) (%)",
        "is_ip": "IP tabanlı (%)",
        "has_at": "'@' işareti var (%)",
        "has_html_amp": "HTML '&amp;' var (%)",
        "has_suspicious_word": "Şüpheli kelime var (%)",
    }
    numeric_cols = ["url_len", "dot_count", "hyphen_count", "digit_count", "suspicious_word_count"]

    fmt_rows = []
    num_rows = []
    label_names = {0: "Meşru (0)", 1: "Phishing (1)"}

    for ds_name, feat_df in datasets.items():
        for lbl in (0, 1):
            sub = feat_df[feat_df["label"] == lbl]
            row_fmt: dict[str, object] = {
                "veri_seti": ds_name,
                "sinif": label_names[lbl],
                "adet": len(sub),
            }
            for col, title in format_cols.items():
                row_fmt[title] = round(sub[col].mean() * 100, 2)
            fmt_rows.append(row_fmt)

            row_num: dict[str, object] = {
                "veri_seti": ds_name,
                "sinif": label_names[lbl],
                "adet": len(sub),
            }
            for col in numeric_cols:
                row_num[f"{col}_mean"] = round(sub[col].mean(), 2)
                row_num[f"{col}_median"] = round(sub[col].median(), 2)
                row_num[f"{col}_p90"] = round(sub[col].quantile(0.90), 2)
                row_num[f"{col}_max"] = int(sub[col].max())
            num_rows.append(row_num)

    return pd.DataFrame(fmt_rows), pd.DataFrame(num_rows)


def make_figures(
    clean_dfs: dict[str, pd.DataFrame],
    feat_dfs: dict[str, pd.DataFrame],
    fmt_table: pd.DataFrame,
    fig_dir: Path,
) -> None:
    """Rapor kalitesinde karşılaştırma grafikleri üretip figures/ klasörüne kaydeder."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {0: "#2e8b57", 1: "#d9534f"}  # Meşru: yeşil, Phishing: kırmızı

    # 1) Sınıf dağılımı grafiği (PhiUSIIL vs Kaggle)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (name, df) in zip(axes, clean_dfs.items()):
        counts = df["label"].value_counts().reindex([0, 1])
        bars = ax.bar(
            ["Meşru (0)", "Phishing (1)"],
            counts.values,
            color=[colors[0], colors[1]],
            edgecolor="black",
            linewidth=0.6,
        )
        total = counts.sum()
        for bar, val in zip(bars, counts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + total * 0.015,
                f"{val:,}\n(%{val / total * 100:.1f})",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_title(f"{name} - Temiz Sınıf Dağılımı (n={total:,})")
        ax.set_ylabel("URL Sayısı")
        ax.set_ylim(0, counts.max() * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_class_distribution.png", dpi=200)
    plt.close()

    # 2) URL uzunluğu karşılaştırması (log ölçekli histogram)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    for ax, (name, fdf) in zip(axes, feat_dfs.items()):
        min_len = max(1, int(fdf["url_len"].min()))
        max_len = int(fdf["url_len"].max())
        bins = np.logspace(np.log10(min_len), np.log10(max_len), 45)
        for lbl, lbl_name in ((0, "Meşru (0)"), (1, "Phishing (1)")):
            ax.hist(
                fdf.loc[fdf["label"] == lbl, "url_len"],
                bins=bins,
                alpha=0.6,
                color=colors[lbl],
                label=lbl_name,
            )
        ax.set_xscale("log")
        ax.set_xlabel("URL Uzunluğu (karakter, log ölçek)")
        ax.set_ylabel("Kayıt Sayısı")
        ax.set_title(f"{name} - URL Uzunluğu Dağılımı")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_url_length_comparison.png", dpi=200)
    plt.close()

    # 3) URL biçim ve yapısal oran karşılaştırması (PhiUSIIL vs Kaggle)
    metrics = [
        "https:// (%)",
        "http:// (%)",
        "Şemasız / öneksiz (%)",
        "www. öneki (%)",
        "Yolu (path) var (%)",
        "Alt alan adı var (www hariç) (%)",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, ds_name in zip(axes, clean_dfs.keys()):
        sub = fmt_table[fmt_table["veri_seti"] == ds_name].set_index("sinif")[metrics].T
        x = np.arange(len(metrics))
        w = 0.36
        ax.bar(x - w / 2, sub["Meşru (0)"], width=w, color=colors[0], label="Meşru (0)")
        ax.bar(x + w / 2, sub["Phishing (1)"], width=w, color=colors[1], label="Phishing (1)")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [m.replace(" (%)", "") for m in metrics], rotation=28, ha="right", fontsize=9
        )
        ax.set_ylim(0, 110)
        ax.set_ylabel("Oran (%)")
        ax.set_title(f"{ds_name} - URL Biçim ve Yapı Oranları")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_format_comparison.png", dpi=200)
    plt.close()


def main() -> None:
    raw_dir = ROOT / "data" / "raw"
    res_dir = ROOT / "results"
    fig_dir = ROOT / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("1) VERİ SETLERİNİ YÜKLEME VE TEMİZLEME")
    print("=" * 70)

    phi_raw, phi_meta = load_phiusiil(raw_dir=raw_dir)
    kag_raw, kag_meta = load_kaggle_malicious_urls(raw_dir=raw_dir)

    print(f"PhiUSIIL kaynak : {phi_meta['source']}")
    print(f"  Ham etiketler : {phi_meta['raw_label_counts']}  (1=Meşru, 0=Phishing -> ters çevrildi)")
    print(f"Kaggle kaynak   : {kag_meta['source']}")
    print(f"  Ham 4 sınıf   : {kag_meta['raw_type_counts']}")
    print(f"  Filtrelenen   : yalnız benign(0) + phishing(1) = {len(kag_raw):,} satır")

    phi_clean, phi_stats = clean_url_dataset(phi_raw)
    kag_clean, kag_stats = clean_url_dataset(kag_raw)

    cleaning_df = pd.DataFrame([
        {"veri_seti": "PhiUSIIL", **phi_stats},
        {"veri_seti": "Kaggle (benign+phishing)", **kag_stats},
    ])
    cleaning_df.to_csv(res_dir / "eda_cleaning_summary.csv", index=False)
    print("\n--- Temizlik Özeti ---")
    print(cleaning_df.T.to_string())

    print("\n" + "=" * 70)
    print("2) RASTGELE URL ÖRNEKLERİ (AÇILMAZ, SADECE METİN)")
    print("=" * 70)
    for name, df in (("PhiUSIIL", phi_clean), ("Kaggle", kag_clean)):
        print(f"\n[{name}]")
        for lbl, lbl_ad in ((0, "Meşru (0)"), (1, "Phishing (1)")):
            sample_urls = df[df["label"] == lbl]["url"].sample(5, random_state=42).tolist()
            print(f"  {lbl_ad}:")
            for s in sample_urls:
                print(f"    - {s[:110]}")

    print("\n" + "=" * 70)
    print("3) URL BİÇİMİ VE PLANLANAN ÖZNİTELİKLER KARŞILAŞTIRMASI")
    print("=" * 70)
    clean_dfs = {"PhiUSIIL": phi_clean, "Kaggle": kag_clean}
    feat_dfs = {name: compute_format_and_preview_cols(df) for name, df in clean_dfs.items()}

    fmt_table, num_table = summarize_by_dataset_and_class(feat_dfs)
    fmt_table.to_csv(res_dir / "eda_format_comparison.csv", index=False)
    num_table.to_csv(res_dir / "eda_feature_preview.csv", index=False)

    print("\n--- Biçim ve Yapısal Oranlar (%) ---")
    print(fmt_table.set_index(["veri_seti", "sinif"]).T.to_string())

    print("\n--- Sayısal Öznitelik Önizlemesi (Ortalama / Medyan / %90 / Maks) ---")
    print(num_table.set_index(["veri_seti", "sinif"]).T.to_string())

    print("\n" + "=" * 70)
    print("4) İKİ VERİ SETİ ARASI ÖRTÜŞME (PhiUSIIL ∩ Kaggle)")
    print("=" * 70)
    phi_keys = set(phi_clean["norm_key"])
    kag_keys = set(kag_clean["norm_key"])
    shared_keys = phi_keys & kag_keys

    phi_doms = set(phi_clean["domain_group"])
    kag_doms = set(kag_clean["domain_group"])
    shared_doms = phi_doms & kag_doms

    kag_in_phi_url = kag_clean["norm_key"].isin(phi_keys)
    kag_in_phi_dom = kag_clean["domain_group"].isin(phi_doms)

    print(f"Ortak normalize URL sayısı     : {len(shared_keys):,} "
          f"(Kaggle'ın %{kag_in_phi_url.mean() * 100:.2f}'si)")
    print(f"Ortak kayıtlı alan adı sayısı  : {len(shared_doms):,} "
          f"(Kaggle satırlarının %{kag_in_phi_dom.mean() * 100:.2f}'si)")
    print(f"  Kaggle Meşru satırlarda alan adı örtüşmesi   : "
          f"%{kag_in_phi_dom[kag_clean['label'] == 0].mean() * 100:.2f}")
    print(f"  Kaggle Phishing satırlarda alan adı örtüşmesi: "
          f"%{kag_in_phi_dom[kag_clean['label'] == 1].mean() * 100:.2f}")

    # Kaggle alan adı yoğunlaşması
    print("\n" + "=" * 70)
    print("5) KAGGLE ALAN ADI YOĞUNLAŞMASI (İLK 10)")
    print("=" * 70)
    kag_dom_summary = (
        kag_clean.groupby("domain_group")
        .agg(n=("label", "size"), phishing=("label", "sum"))
        .assign(
            mesru=lambda x: x["n"] - x["phishing"],
            phishing_pct=lambda x: (x["phishing"] / x["n"] * 100).round(1),
        )
        .sort_values("n", ascending=False)
    )
    print(kag_dom_summary.head(10).to_string())

    make_figures(clean_dfs, feat_dfs, fmt_table, fig_dir)
    print("\nGrafikler kaydedildi:", [p.name for p in sorted(fig_dir.glob("eda_*.png"))])
    print("Tablolar kaydedildi :", [p.name for p in sorted(res_dir.glob("eda_*.csv"))])


if __name__ == "__main__":
    main()
