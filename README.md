# URL Tabanlı Öznitelikler Kullanılarak Oltalama (Phishing) Bağlantılarının Makine Öğrenmesi Yöntemleriyle Tespiti

İstanbul Medeniyet Üniversitesi Bilgisayar Mühendisliği Bölümü Bitirme Projesi (**BIL497 / BIL498**)

- **Grup Üyeleri:** Selim Öztürk (`23120205012`), Mehmet Efe Kayacık (`23120205061`)
- **Danışman:** Tamer Uçar
- **Depo:** https://github.com/Stongef/phishing-url-detection

---

## Proje Özeti

Bu projede, veri setlerindeki hazır öznitelik sütunları kullanılmadan yalnızca ham URL metinlerinden elle çıkarılan 10–15 yorumlanabilir öznitelikle oltalama (phishing) bağlantılarının makine öğrenmesi yöntemleriyle tespiti, öznitelik önemi analizi, farklı kaynak (cross-dataset) genelleme testi ve gerekçeli sonuç üreten Flask web arayüzü geliştirilmektedir.

### Güvenlik Kuralı
Tüm analizler yalnızca URL metinleri üzerinde **çevrimdışı** yapılır. Hiçbir şüpheli bağlantıya ağ isteği atılmaz ve tarayıcıda açılmaz (`tldextract` dahi yerel suffix listesiyle çevrimdışı çalışır).

---

## Klasör Yapısı

```text
phishing-url-detection/
├── data/
│   └── raw/                  # Ham veri setleri (repoya eklenmez, aşağıdan indirilir)
├── notebooks/
│   └── 01_phiusiil_eda_hafta10.ipynb   # 10. haftaya kadar PhiUSIIL EDA çalışması
├── src/
│   ├── data_loader.py        # Veri yükleme, etiket standartlaştırma, temizlik ve domain_group
│   ├── features.py           # 14 temel URL özniteliği ve 3 deney koşulu (full, no_artifact, domain_only)
│   └── modeling.py           # StratifiedGroupKFold bölme, leakage-free Pipeline ve metrikler
├── scripts/
│   ├── compare_datasets.py   # PhiUSIIL vs Kaggle temizlik, biçim karşılaştırması ve grafikler
│   ├── run_baseline.py       # 11. hafta hatasız temel kurulum (Lojistik Regresyon + Pipeline)
│   └── run_experiments.py    # 12–13. hafta tek komutluk 5 tohumlu deney ve pilot betiği
├── tests/
│   └── test_baseline.py      # Öznitelik, bölme, veri sızıntısı ve metrik birim testleri
├── results/                  # Deney ve EDA özet CSV dosyaları
├── figures/                  # Rapor için üretilen PNG grafikleri
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Veri Setleri

Büyük boyutları nedeniyle ham CSV/ZIP dosyaları GitHub deposuna eklenmemiştir. Çalıştırmadan önce aşağıdaki iki açık veri setini indirip `data/raw/` klasörüne yerleştiriniz:

1. **PhiUSIIL Phishing URL Dataset (UCI, id=967 — Ana Veri Seti):**
   - https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
   - Dosya: `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv` *(yerelde yoksa `ucimlrepo` üzerinden otomatik de çekilebilir)*
   - *Not:* Ham veri setinde etiketler terstir (`1 = meşru`, `0 = phishing`). `src/data_loader.py` tüm projede standart olarak **`1 = Phishing`, `0 = Meşru`** biçimine çevirir.
2. **Malicious URLs Dataset (Kaggle — Farklı Kaynak Testi):**
   - https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset
   - Dosya: `data/raw/malicious_phish.csv`
   - *Not:* 4 sınıftan (`benign`, `defacement`, `phishing`, `malware`) yalnızca `benign (0)` ve `phishing (1)` satırları alınır.

---

## Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Çalıştırma Komutları

### 1. Birim Testlerini Çalıştırma (Veri Sızıntısı ve Öznitelik Doğrulaması)
```powershell
python -m pytest -v
```

### 2. PhiUSIIL vs Kaggle Karşılaştırmalı EDA ve Grafikler
```powershell
python scripts/compare_datasets.py
```

### 3. 11. Hafta Temel Kurulum (Lojistik Regresyon + Pipeline)
```powershell
python scripts/run_baseline.py
```

### 4. 13. Hafta Pilot Çalışma (Tek Komut, 5 Tohum, Ort ± Std, CSV)
```powershell
python scripts/run_experiments.py --pilot
```

### 5. 3 Koşullu Deney + Farklı Kaynak Testi (Lojistik Regresyon)
```powershell
python scripts/run_experiments.py --models logistic_regression --feature-sets full no_artifact domain_only --cross-dataset --output-prefix week13_lr_3conditions
```

### 6. Tam Deney Matrisi (3 Model × 3 Koşul × 5 Tohum + Kaggle)
```powershell
python scripts/run_experiments.py --cross-dataset --output-prefix full_benchmark
```

---

## Öznitelik Koşulları ve Güz Dönemi Özet Bulguları

- **`full` (14 öznitelik):** Proje tanımındaki tüm temel URL öznitelikleri (`url_length`, `domain_length`, `dot_count`, `hyphen_count`, `domain_hyphen_count`, `digit_count`, `digit_ratio`, `has_at_symbol`, `is_ip_address`, `is_https`, `subdomain_count`, `path_slash_count`, `special_char_count`, `suspicious_word_count`).
- **`no_artifact` (11 öznitelik):** PhiUSIIL'in toplanma biçimini doğrudan kodlayan 3 yapay öznitelik (`url_length`, `is_https`, `subdomain_count`) çıkarılmış.
- **`domain_only` (8 öznitelik):** Şema (`http/https`), `www.` ve yol/sorgu (`/path?query`) farkından tamamen arındırılmış alan adı öznitelikleri.

| Koşul (Lojistik Regresyon, 5 Tohum) | Test Kümesi | Doğruluk | Kesinlik | Duyarlılık | F1 | Yanlış Alarm Oranı (FPR) |
|---|---|---:|---:|---:|---:|---:|
| `full` (14) | PhiUSIIL | `0.9975 ± 0.0004` | `0.9978 ± 0.0001` | `0.9962 ± 0.0011` | `0.9970 ± 0.0005` | `0.0016 ± 0.0001` |
| `full` (14) | Kaggle | `0.1731 ± 0.0002` | `0.1720 ± 0.0000` | `0.9996 ± 0.0000` | `0.2935 ± 0.0000` | `0.9983 ± 0.0002` |
| `no_artifact` (11) | PhiUSIIL | `0.8500 ± 0.0020` | `0.9645 ± 0.0014` | `0.6659 ± 0.0050` | `0.7878 ± 0.0035` | `0.0176 ± 0.0008` |
| `no_artifact` (11) | Kaggle | `0.1404 ± 0.0000` | `0.1447 ± 0.0000` | `0.8155 ± 0.0002` | `0.2458 ± 0.0001` | `0.9997 ± 0.0000` |
| `domain_only` (8) | PhiUSIIL | `0.8161 ± 0.0016` | `0.8994 ± 0.0021` | `0.6310 ± 0.0033` | `0.7416 ± 0.0026` | `0.0508 ± 0.0011` |
| `domain_only` (8) | Kaggle | `0.6726 ± 0.0000` | `0.2317 ± 0.0000` | `0.3910 ± 0.0000` | `0.2910 ± 0.0000` | `0.2690 ± 0.0000` |
