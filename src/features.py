"""
URL metinlerinden çevrimdışı, yorumlanabilir öznitelik çıkarımı modülü.

Tüm öznitelikler yalnızca ham URL metni üzerinden hesaplanır; hiçbir ağ isteği
atılmaz ve veri setlerindeki hazır öznitelik sütunları kullanılmaz.

Öznitelik Setleri (Deney Koşulları):
    - full (14 öznitelik): Proje tanımındaki tüm temel URL öznitelikleri.
    - no_artifact (11 öznitelik): Danışman geri bildirimi (Madde 1) doğrultusunda,
      PhiUSIIL veri setinin toplanma biçimini doğrudan kodlayan 3 yapay ayırıcı
      öznitelik ('url_length', 'is_https', 'subdomain_count') çıkarılmış set.
    - domain_only (8 öznitelik): Şema ('http://' / 'https://'), 'www.' öneki ve
      yol/sorgu ('/path?query') biçim farklarından tamamen bağımsız, yalnızca
      alan adı (host) üzerinden hesaplanan öznitelikler.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import tldextract
from sklearn.base import BaseEstimator, TransformerMixin

_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

SUSPICIOUS_KEYWORDS: tuple[str, ...] = (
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
)
_SUSPICIOUS_REGEX = re.compile("|".join(SUSPICIOUS_KEYWORDS), re.IGNORECASE)
_IPV4_REGEX = r"^\d{1,3}(?:\.\d{1,3}){3}$"
_IPV6_REGEX = r"^\[.*\]$"

# Proje tanımındaki 10-15 basit öznitelik aralığında 14 yorumlanabilir öznitelik
ALL_FEATURE_NAMES: tuple[str, ...] = (
    "url_length",            # 1. Toplam URL uzunluğu
    "domain_length",         # 2. Alan adı (host, www. hariç) uzunluğu
    "dot_count",             # 3. Nokta ('.') sayısı
    "hyphen_count",          # 4. Toplam tire ('-') sayısı
    "domain_hyphen_count",   # 5. Alan adındaki tire ('-') sayısı
    "digit_count",           # 6. Rakam sayısı
    "digit_ratio",           # 7. Rakam oranı (digit_count / url_length)
    "has_at_symbol",         # 8. '@' işareti var mı (0/1)
    "is_ip_address",         # 9. Alan adı yerine IP adresi kullanılmış mı (0/1)
    "is_https",              # 10. 'https://' kullanıyor mu (0/1)
    "subdomain_count",       # 11. Alt alan adı sayısı ('www.' hariç)
    "path_slash_count",      # 12. Şema sonrası '/' sayısı (yol derinliği)
    "special_char_count",    # 13. Özel karakter sayısı (?, =, &, %, _)
    "suspicious_word_count", # 14. Şüpheli kelime sayısı
)

# Danışman geri bildirimi Madde 1: PhiUSIIL yapay ayrımını doğrudan kodlayan 3 öznitelik
ARTIFACT_FEATURES: tuple[str, ...] = (
    "url_length",
    "is_https",
    "subdomain_count",
)

# Şema, 'www.' ve yol/sorgu farkından tamamen bağımsız (format-invariant) alan adı öznitelikleri
DOMAIN_ONLY_FEATURES: tuple[str, ...] = (
    "domain_length",
    "domain_dot_count",
    "domain_hyphen_count",
    "domain_digit_count",
    "domain_digit_ratio",
    "is_ip_address",
    "subdomain_count",
    "domain_suspicious_word_count",
)

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "full": ALL_FEATURE_NAMES,
    "no_artifact": tuple(f for f in ALL_FEATURE_NAMES if f not in ARTIFACT_FEATURES),
    "domain_only": DOMAIN_ONLY_FEATURES,
}

# Hesaplanabilen tüm benzersiz özniteliklerin kanonik sırası
ALL_COMPUTABLE_FEATURES: tuple[str, ...] = tuple(
    dict.fromkeys((*ALL_FEATURE_NAMES, *DOMAIN_ONLY_FEATURES))
)


def _count_subdomains_for_host(host_no_www: str, is_ip: bool) -> int:
    """'www.' temizlenmiş tek bir host için alt alan adı parça sayısını döndürür."""
    if is_ip or not host_no_www:
        return 0
    ext = _TLD_EXTRACTOR(host_no_www)
    sub = ext.subdomain.strip(".")
    if not sub:
        return 0
    return len([part for part in sub.split(".") if part])


def extract_url_features_df(
    urls: Iterable[str] | pd.Series | np.ndarray,
    feature_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Verilen ham URL dizisinden istenen öznitelikleri vektörel olarak hesaplar.

    Parametreler:
        urls: Ham URL metinleri.
        feature_names: Döndürülecek öznitelik alt kümesi (None ise 'full' setindeki 14 öznitelik).

    Dönüş:
        float64 türünde, NaN içermeyen pandas DataFrame.
    """
    if isinstance(urls, pd.DataFrame):
        if "url" in urls.columns:
            url_series = urls["url"].astype(str)
        elif "URL" in urls.columns:
            url_series = urls["URL"].astype(str)
        else:
            url_series = urls.iloc[:, 0].astype(str)
    elif isinstance(urls, pd.Series):
        url_series = urls.astype(str).reset_index(drop=True)
    else:
        url_series = pd.Series(list(urls), dtype="object").astype(str)

    selected = list(ALL_FEATURE_NAMES) if feature_names is None else list(feature_names)
    unknown = [c for c in selected if c not in ALL_COMPUTABLE_FEATURES]
    if unknown:
        raise ValueError(f"Bilinmeyen öznitelik adları: {unknown}")

    u = url_series.str.strip()
    u_low = u.str.lower()

    # Şemayı çıkarıp host ve sonrasını ayır
    no_scheme = u_low.str.replace(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", regex=True)
    raw_host = (
        no_scheme.str.split(r"[/?#]", n=1, regex=True)
        .str[0]
        .str.replace(r"^.*@", "", regex=True)
        .str.replace(r":\d+$", "", regex=True)
    )
    host_no_www = raw_host.str.replace(r"^www\.", "", regex=True)
    after_host = no_scheme.str.extract(r"^[^/?#]*(.*)$")[0].fillna("")

    url_len = u.str.len().astype(np.float64)
    domain_len = host_no_www.str.len().astype(np.float64)
    digit_count = u.str.count(r"\d").astype(np.float64)
    domain_digit_count = host_no_www.str.count(r"\d").astype(np.float64)

    is_ip_bool = host_no_www.str.match(_IPV4_REGEX) | host_no_www.str.match(_IPV6_REGEX)

    # Alt alan adı sayısını benzersiz host'lar üzerinde hesapla (hızlı ve çevrimdışı)
    if "subdomain_count" in selected:
        ip_lookup = dict(zip(host_no_www, is_ip_bool))
        unique_hosts = host_no_www.unique()
        sub_map = {
            h: _count_subdomains_for_host(str(h), bool(ip_lookup.get(h, False)))
            for h in unique_hosts
        }
        subdomain_count = host_no_www.map(sub_map).astype(np.float64)
    else:
        subdomain_count = pd.Series(0.0, index=u.index, dtype=np.float64)

    all_cols: dict[str, pd.Series | np.ndarray] = {
        "url_length": url_len,
        "domain_length": domain_len,
        "dot_count": u.str.count(r"\.").astype(np.float64),
        "hyphen_count": u.str.count("-").astype(np.float64),
        "domain_hyphen_count": host_no_www.str.count("-").astype(np.float64),
        "digit_count": digit_count,
        "digit_ratio": np.where(url_len > 0, digit_count / np.maximum(url_len, 1.0), 0.0),
        "has_at_symbol": u.str.contains("@", regex=False).astype(np.float64),
        "is_ip_address": is_ip_bool.astype(np.float64),
        "is_https": u_low.str.startswith("https://").astype(np.float64),
        "subdomain_count": subdomain_count,
        "path_slash_count": after_host.str.count("/").astype(np.float64),
        "special_char_count": u.str.count(r"[?=&%_]").astype(np.float64),
        "suspicious_word_count": u_low.str.count(_SUSPICIOUS_REGEX).astype(np.float64),
        # Biçimden bağımsız (domain_only) ek alan adı öznitelikleri
        "domain_dot_count": host_no_www.str.count(r"\.").astype(np.float64),
        "domain_digit_count": domain_digit_count,
        "domain_digit_ratio": np.where(
            domain_len > 0, domain_digit_count / np.maximum(domain_len, 1.0), 0.0
        ),
        "domain_suspicious_word_count": host_no_www.str.count(_SUSPICIOUS_REGEX).astype(np.float64),
    }

    return pd.DataFrame({col: all_cols[col] for col in selected}, dtype=np.float64)


class URLFeatureExtractor(BaseEstimator, TransformerMixin):
    """scikit-learn Pipeline uyumlu URL öznitelik çıkarıcı dönüştürücü.

    Ham URL metinlerini doğrudan sayısal öznitelik matrisine çevirir.
    Durumsuz (stateless) olduğu için eğitim/test arasında veri sızıntısı oluşturmaz.
    """

    def __init__(self, feature_set: str = "full", feature_names: Sequence[str] | None = None):
        self.feature_set = feature_set
        self.feature_names = feature_names

    def _resolve_feature_names(self) -> list[str]:
        if self.feature_names is not None:
            return list(self.feature_names)
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(
                f"Geçersiz feature_set='{self.feature_set}'. "
                f"Seçenekler: {list(FEATURE_SETS.keys())}"
            )
        return list(FEATURE_SETS[self.feature_set])

    def fit(self, X: Iterable[str], y=None) -> "URLFeatureExtractor":
        self.feature_names_out_ = self._resolve_feature_names()
        return self

    def transform(self, X: Iterable[str]) -> pd.DataFrame:
        names = getattr(self, "feature_names_out_", self._resolve_feature_names())
        return extract_url_features_df(X, feature_names=names)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        names = getattr(self, "feature_names_out_", self._resolve_feature_names())
        return np.asarray(names, dtype=object)
