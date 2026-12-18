"""11–13. hafta öznitelik çıkarımı, bölme, Pipeline ve deney altyapısı birim testleri."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import clean_url_dataset, normalize_url_key
from src.features import (
    ALL_FEATURE_NAMES,
    ARTIFACT_FEATURES,
    DOMAIN_ONLY_FEATURES,
    FEATURE_SETS,
    URLFeatureExtractor,
    extract_url_features_df,
)
from src.modeling import (
    aggregate_experiment_runs,
    build_classifier_pipeline,
    build_url_pipeline,
    compute_classification_metrics,
    get_domain_grouped_splits,
    get_seed_domain_split,
)


def test_feature_extractor_exact_values():
    urls = [
        "https://www.example.com",
        "http://192.168.1.10/login?user=a&verify=1",
        "https://sub1.sub2.my-bank.co.uk/account/verify@evil",
        "movies.msn.com/movies/eternal-sunshine-2004/",
    ]
    df = extract_url_features_df(urls)
    assert list(df.columns) == list(ALL_FEATURE_NAMES)
    assert not df.isna().any().any()

    # 1) Normal HTTPS www URL
    assert df.loc[0, "is_https"] == 1.0
    assert df.loc[0, "is_ip_address"] == 0.0
    assert df.loc[0, "subdomain_count"] == 0.0  # www. hariç tutulur
    assert df.loc[0, "domain_length"] == len("example.com")
    assert df.loc[0, "path_slash_count"] == 0.0
    assert df.loc[0, "suspicious_word_count"] == 0.0

    # 2) IP tabanlı HTTP phishing URL
    assert df.loc[1, "is_https"] == 0.0
    assert df.loc[1, "is_ip_address"] == 1.0
    assert df.loc[1, "subdomain_count"] == 0.0
    assert df.loc[1, "suspicious_word_count"] == 2.0  # login + verify
    assert df.loc[1, "special_char_count"] == 4.0     # ?, =, &, =

    # 3) Çoklu alt alan adı + tire + '@' + şüpheli kelimeler
    assert df.loc[2, "subdomain_count"] == 2.0        # sub1, sub2
    assert df.loc[2, "domain_hyphen_count"] == 1.0    # my-bank
    assert df.loc[2, "has_at_symbol"] == 1.0
    assert df.loc[2, "suspicious_word_count"] == 2.0  # account + verify

    # 4) Şemasız Kaggle tarzı URL
    assert df.loc[3, "is_https"] == 0.0
    assert df.loc[3, "subdomain_count"] == 1.0        # movies
    assert df.loc[3, "domain_hyphen_count"] == 0.0    # tire yalnızca path'te
    assert df.loc[3, "hyphen_count"] == 2.0
    assert df.loc[3, "digit_count"] == 4.0            # 2004


def test_no_artifact_feature_set_excludes_artifacts():
    no_art = FEATURE_SETS["no_artifact"]
    for f in ARTIFACT_FEATURES:
        assert f not in no_art
    assert len(no_art) == len(ALL_FEATURE_NAMES) - len(ARTIFACT_FEATURES)

    ext = URLFeatureExtractor(feature_set="no_artifact")
    out = ext.fit_transform(["https://www.example.com", "http://evil.com/login"])
    assert list(out.columns) == list(no_art)


def test_domain_only_is_format_invariant():
    """http/https, www. ve path/query değişse de domain_only öznitelikleri birebir aynı olmalı."""
    variants = [
        "https://www.secure-bank12.example.com",
        "http://secure-bank12.example.com/",
        "secure-bank12.example.com/login/verify?user=test&id=9999",
    ]
    df = extract_url_features_df(variants, feature_names=DOMAIN_ONLY_FEATURES)
    assert list(df.columns) == list(DOMAIN_ONLY_FEATURES)
    np.testing.assert_allclose(df.iloc[0].values, df.iloc[1].values)
    np.testing.assert_allclose(df.iloc[0].values, df.iloc[2].values)
    assert df.loc[0, "domain_hyphen_count"] == 1.0
    assert df.loc[0, "domain_digit_count"] == 2.0
    assert df.loc[0, "domain_suspicious_word_count"] == 1.0  # 'secure' host içinde
    assert df.loc[0, "subdomain_count"] == 1.0


def test_domain_grouped_splits_have_zero_overlap():
    domains = [f"dom{i // 4}.com" for i in range(100)]
    y = np.array([i % 2 for i in range(100)])
    splits = get_domain_grouped_splits(y, domains, n_splits=5, random_state=42)
    assert len(splits) == 5
    for tr, te in splits:
        assert len(set(np.array(domains)[tr]) & set(np.array(domains)[te])) == 0


def test_multi_seed_splits_are_distinct_and_leak_free():
    domains = np.array([f"dom{i // 2}.com" for i in range(200)])
    y = np.array([i % 2 for i in range(200)])
    tr1, te1 = get_seed_domain_split(y, domains, seed=42)
    tr2, te2 = get_seed_domain_split(y, domains, seed=100)
    assert len(set(domains[tr1]) & set(domains[te1])) == 0
    assert len(set(domains[tr2]) & set(domains[te2])) == 0
    assert not np.array_equal(np.sort(te1), np.sort(te2))


def test_pipeline_scaler_learns_only_from_train():
    train_urls = [
        "https://www.alpha.com",
        "https://www.beta.org",
        "http://10.0.0.1/login",
        "http://bad-site.xyz/verify/account",
    ]
    y_train = np.array([0, 0, 1, 1])
    # Aşırı uzun test URL'si: scaler'ın ortalamasını kesinlikle etkilememeli
    test_urls = ["http://evil.com/" + "a" * 5000]

    pipe = build_url_pipeline("logistic_regression", feature_set="full", random_state=42)
    pipe.fit(train_urls, y_train)

    train_feats = extract_url_features_df(train_urls)
    scaler = pipe.named_steps["scaler"]
    np.testing.assert_allclose(scaler.mean_, train_feats.mean(axis=0).values, rtol=1e-6)

    preds = pipe.predict(test_urls)
    assert preds.shape == (1,)


def test_raw_url_pipeline_matches_stateless_feature_pipeline():
    urls = [
        "https://www.alpha.com",
        "https://www.beta.org",
        "https://www.gamma.net",
        "http://10.0.0.1/login",
        "http://bad-site.xyz/verify/account",
        "http://sub.evil-99.top/signin?a=1",
    ]
    y = np.array([0, 0, 0, 1, 1, 1])
    p_raw = build_url_pipeline("logistic_regression", feature_set="domain_only", random_state=42)
    p_raw.fit(urls, y)

    X_feat = extract_url_features_df(urls, feature_names=FEATURE_SETS["domain_only"])
    p_fast = build_classifier_pipeline("logistic_regression", random_state=42)
    p_fast.fit(X_feat, y)

    np.testing.assert_allclose(p_raw.predict_proba(urls), p_fast.predict_proba(X_feat), rtol=1e-12)


def test_metrics_fpr_and_f1():
    # TN=3, FP=1, FN=1, TP=3 -> Acc=0.75, Prec=0.75, Rec=0.75, F1=0.75, FPR=0.25
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 1, 0, 1, 1, 1]
    m = compute_classification_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["precision"] == pytest.approx(0.75)
    assert m["recall"] == pytest.approx(0.75)
    assert m["f1"] == pytest.approx(0.75)
    assert m["fpr"] == pytest.approx(0.25)
    assert m["fp"] == 1 and m["tn"] == 3 and m["tp"] == 3 and m["fn"] == 1


def test_aggregate_experiment_runs_mean_and_std():
    runs = pd.DataFrame([
        {
            "model": "logistic_regression",
            "feature_set": "full",
            "n_features": 14,
            "eval_dataset": "PhiUSIIL_test",
            "accuracy": 0.90,
            "precision": 0.92,
            "recall": 0.88,
            "f1": 0.90,
            "fpr": 0.02,
            "fp": 10,
        },
        {
            "model": "logistic_regression",
            "feature_set": "full",
            "n_features": 14,
            "eval_dataset": "PhiUSIIL_test",
            "accuracy": 0.92,
            "precision": 0.94,
            "recall": 0.90,
            "f1": 0.92,
            "fpr": 0.04,
            "fp": 20,
        },
    ])
    summary = aggregate_experiment_runs(runs)
    assert len(summary) == 1
    assert summary.loc[0, "accuracy_mean"] == pytest.approx(0.91)
    assert summary.loc[0, "fpr_mean"] == pytest.approx(0.03)
    assert "±" in summary.loc[0, "f1_mean_pm_std"]


def test_clean_url_dataset_removes_conflicts_and_hidden_duplicates():
    df = pd.DataFrame({
        "url": [
            "https://www.site1.com",
            "https://www.site1.com/",     # gizli tekrar (aynı etiket)
            "http://www.conflict.com",    # çelişki (etiket 1)
            "https://www.conflict.com",   # çelişki (etiket 0)
            "http://unique-phish.xyz/login",
        ],
        "label": [0, 0, 1, 0, 1],
    })
    cleaned, stats = clean_url_dataset(df)
    assert stats["norm_conflict_keys"] == 1
    assert stats["clean_rows"] == 2
    assert set(normalize_url_key(cleaned["url"])) == {"site1.com", "unique-phish.xyz/login"}
