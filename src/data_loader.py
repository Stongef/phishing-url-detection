"""
Veri seti yükleme, etiket standartlaştırma, normalizasyon ve alan adı çıkarma modülü.

Standart etiket kuralı (tüm proje boyunca sabit):
    1 = Phishing (oltalama / pozitif sınıf)
    0 = Meşru / Benign (negatif sınıf)

Not:
    - UCI PhiUSIIL veri setinde ham etiketler TERS kodlanmıştır (1 = meşru, 0 = phishing).
      Bu modül yükleme sırasında otomatik olarak 1 = phishing, 0 = meşru biçimine çevirir.
    - Kaggle Malicious URLs veri setinde 4 sınıf bulunur (benign, defacement, phishing, malware).
      Yalnızca 'benign' (0) ve 'phishing' (1) satırları alınır.
    - Hiçbir hazır öznitelik sütunu kullanılmaz; yalnızca ham URL metni ve etiket alınır.
    - Hiçbir URL'ye ağ isteği atılmaz.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import tldextract

# Yerel suffix listesi kullanılır; ağ isteği kesinlikle yapılmaz.
_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())


def normalize_url_key(url_series: pd.Series) -> pd.Series:
    """Gizli tekrar ve çelişki kontrolü için kademeli URL normalizasyon anahtarı üretir.

    Adımlar (10. hafta analiz defteriyle birebir uyumlu):
        1. Baş/son boşlukları kırp ve küçük harfe çevir
        2. Sondaki '/' karakterlerini sil
        3. Şemadan hemen sonraki veya baştaki 'www.' önekini sil
        4. 'http://' veya 'https://' şemasını sil
    """
    s = url_series.astype(str).str.strip().str.lower()
    s = s.str.rstrip("/")
    s = s.str.replace(r"^(https?://)?www\.", r"\1", regex=True)
    s = s.str.replace(r"^https?://", "", regex=True)
    return s


def extract_host(url_series: pd.Series) -> pd.Series:
    """Ham URL'den (şeması olsa da olmasa da) küçük harfli, portsuz ve user@'sız host çıkarır."""
    s = url_series.astype(str).str.strip().str.lower()
    no_scheme = s.str.replace(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", regex=True)
    host = (
        no_scheme.str.split(r"[/?#]", n=1, regex=True)
        .str[0]
        .str.replace(r"^.*@", "", regex=True)
        .str.replace(r":\d+$", "", regex=True)
    )
    return host


def extract_registered_domain(host_series: pd.Series) -> pd.Series:
    """Host serisinden kayıtlı alan adını (eTLD+1) çevrimdışı çıkarır.

    IP adresleri veya geçersiz suffix'li host'lar için host'un kendisini döndürür.
    """
    def _reg_domain(h: str) -> str:
        ext = _TLD_EXTRACTOR(h)
        top_dom = getattr(ext, "top_domain_under_public_suffix", None)
        if top_dom is None:
            top_dom = ext.registered_domain
        return top_dom if top_dom else h

    unique_hosts = host_series.unique()
    mapping = {h: _reg_domain(str(h)) for h in unique_hosts}
    return host_series.map(mapping)


def clean_url_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """['url', 'label'] biçimindeki veri setini temizler ve temizlik istatistiklerini döndürür.

    İşlemler:
        - Eksik (NaN) ve boş string URL'leri çıkarır.
        - Birebir (url, label) tekrarları ve çelişkili ham URL'leri raporlar/temizler.
        - Normalizasyon anahtarı üzerinden gizli tekrarları ve çelişkili etiketli grupları çıkarır.
        - Her kayıt için 'norm_key' ve gruplu bölme için 'domain_group' sütunlarını ekler.
    """
    stats: dict[str, Any] = {}
    work = df[["url", "label"]].copy()
    stats["raw_rows"] = len(work)

    # 1) Eksik ve boş string temizliği
    null_mask = work["url"].isna() | work["label"].isna()
    stats["null_rows"] = int(null_mask.sum())
    work = work[~null_mask].copy()

    work["url"] = work["url"].astype(str)
    empty_mask = work["url"].str.strip() == ""
    stats["empty_url_rows"] = int(empty_mask.sum())
    work = work[~empty_mask].copy()
    work["label"] = work["label"].astype(int)

    # 2) Birebir tekrarlar
    stats["exact_row_duplicates"] = int(work.duplicated(subset=["url", "label"]).sum())
    stats["exact_url_duplicates"] = int(work.duplicated(subset=["url"]).sum())
    raw_conflicts = work.groupby("url")["label"].nunique()
    stats["exact_url_conflicts"] = int((raw_conflicts > 1).sum())

    work = work.drop_duplicates(subset=["url", "label"]).copy()
    stats["after_exact_dedup_rows"] = len(work)

    # 3) Normalizasyon sonrası gizli tekrarlar ve çelişkiler
    work["norm_key"] = normalize_url_key(work["url"])
    norm_label_counts = work.groupby("norm_key")["label"].nunique()
    conflicting_keys = norm_label_counts[norm_label_counts > 1].index

    stats["norm_conflict_keys"] = int(len(conflicting_keys))
    stats["norm_conflict_rows"] = int(work["norm_key"].isin(conflicting_keys).sum())

    dup_norm_mask = work.duplicated(subset=["norm_key"], keep="first")
    stats["norm_duplicate_rows"] = int(dup_norm_mask.sum())

    # Çelişkili anahtarları tamamen at, kalanlarda ilk kaydı tut
    work = (
        work[~work["norm_key"].isin(conflicting_keys)]
        .drop_duplicates(subset=["norm_key"], keep="first")
        .reset_index(drop=True)
    )

    # 4) Gruplu bölme için alan adı çıkarımı
    host = extract_host(work["url"]).str.replace(r"^www\.", "", regex=True)
    work["host"] = host
    work["domain_group"] = extract_registered_domain(host)

    stats["clean_rows"] = len(work)
    stats["clean_phishing"] = int((work["label"] == 1).sum())
    stats["clean_legit"] = int((work["label"] == 0).sum())
    stats["clean_phishing_pct"] = round(work["label"].mean() * 100, 2)
    stats["unique_domains"] = int(work["domain_group"].nunique())

    return work, stats


def find_csv_in_dir(raw_dir: Path, required_columns_options: list[set[str]]) -> Path | None:
    """Verilen klasördeki CSV dosyaları arasında beklenen sütunlara sahip ilk dosyayı bulur."""
    if not raw_dir.exists():
        return None
    for csv_path in sorted(raw_dir.glob("*.csv")):
        try:
            header = pd.read_csv(csv_path, nrows=0)
            cols = {c.strip() for c in header.columns}
            for req in required_columns_options:
                if req.issubset(cols):
                    return csv_path
        except Exception:
            continue
    return None


def load_phiusiil(
    csv_path: str | Path | None = None,
    raw_dir: str | Path = "data/raw",
    allow_ucimlrepo_fallback: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """PhiUSIIL veri setini yükler, yalnızca ['url', 'label'] (1=Phishing, 0=Meşru) döndürür."""
    meta: dict[str, Any] = {"dataset": "PhiUSIIL (UCI id=967)"}

    if csv_path is None:
        csv_path = find_csv_in_dir(Path(raw_dir), [{"URL", "label"}, {"url", "label"}])

    if csv_path is not None and Path(csv_path).exists():
        csv_path = Path(csv_path)
        header = pd.read_csv(csv_path, nrows=0)
        url_col = "URL" if "URL" in header.columns else "url"
        raw_df = pd.read_csv(csv_path, usecols=[url_col, "label"])
        raw_df = raw_df.rename(columns={url_col: "url"})
        meta["source"] = str(csv_path)
    elif allow_ucimlrepo_fallback:
        from ucimlrepo import fetch_ucirepo

        veri = fetch_ucirepo(id=967)
        raw_df = pd.DataFrame({
            "url": veri.data.features["URL"],
            "label": veri.data.targets.iloc[:, 0],
        })
        meta["source"] = "ucimlrepo(id=967)"
    else:
        raise FileNotFoundError(
            f"PhiUSIIL CSV dosyası '{raw_dir}' içinde bulunamadı ve ucimlrepo kapalı."
        )

    meta["raw_label_counts"] = raw_df["label"].value_counts(dropna=False).to_dict()

    # KRİTİK: PhiUSIIL'de 1 = meşru, 0 = phishing -> proje standardına çevir (1 = phishing, 0 = meşru)
    std_df = pd.DataFrame({
        "url": raw_df["url"],
        "label": (raw_df["label"] == 0).astype(int),
    })
    return std_df, meta


def load_kaggle_malicious_urls(
    csv_path: str | Path | None = None,
    raw_dir: str | Path = "data/raw",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Kaggle Malicious URLs veri setini yükler, yalnız benign(0) ve phishing(1) sınıflarını alır."""
    meta: dict[str, Any] = {"dataset": "Kaggle Malicious URLs (sid321axn)"}

    if csv_path is None:
        csv_path = find_csv_in_dir(Path(raw_dir), [{"url", "type"}, {"URL", "type"}])

    if csv_path is None or not Path(csv_path).exists():
        raise FileNotFoundError(
            f"Kaggle Malicious URLs CSV dosyası '{raw_dir}' içinde bulunamadı. "
            "Lütfen malicious_phish.csv dosyasını data/raw/ klasörüne yerleştirin."
        )

    csv_path = Path(csv_path)
    header = pd.read_csv(csv_path, nrows=0)
    url_col = "url" if "url" in header.columns else "URL"
    raw_df = pd.read_csv(csv_path, usecols=[url_col, "type"])
    raw_df = raw_df.rename(columns={url_col: "url"})

    meta["source"] = str(csv_path)
    meta["raw_total_rows"] = len(raw_df)
    meta["raw_type_counts"] = raw_df["type"].value_counts(dropna=False).to_dict()

    # Yalnızca benign ve phishing satırlarını filtrele
    filtered = raw_df[raw_df["type"].isin(["benign", "phishing"])].copy()
    filtered["label"] = filtered["type"].map({"benign": 0, "phishing": 1}).astype(int)

    std_df = filtered[["url", "label"]].reset_index(drop=True)
    return std_df, meta
