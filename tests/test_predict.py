"""Prediction tests on synthetic tenders with a known pattern (no real data needed)."""

import numpy as np
import pandas as pd

from gare_copilot.predict import FeatureBuilder, GroupBaseline, TenderModels, time_split


def synthetic(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    buyers = [f"B{i}" for i in range(60)]
    buyer_effect = {b: rng.uniform(0, 25) for b in buyers}
    df = pd.DataFrame({
        "cig": [f"C{i}" for i in range(n)],
        "data_pubblicazione": pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 900, n), "D"),
        "importo_lotto": 10 ** rng.uniform(4, 7, n),
        "importo_gara": np.nan, "n_lotti": 1, "durata_prevista": rng.integers(6, 48, n).astype(float),
        "tipo_contratto": rng.choice(["LAVORI", "SERVIZI", "FORNITURE"], n),
        "procedura": rng.choice(["PROCEDURA APERTA", "PROCEDURA NEGOZIATA"], n),
        "criterio_aggiudicazione": "X", "modalita_realizzazione": "Y",
        "cpv2": rng.choice(["45", "72", "33"], n), "cpv3": "450", "regione": rng.choice(["VENETO", "LAZIO"], n),
        "cf_stazione": rng.choice(buyers, n), "stazione_appaltante": "S", "pnrr": False,
    })
    df["mese_pub"] = df.data_pubblicazione.dt.month
    base = df.cf_stazione.map(buyer_effect) + np.where(df.tipo_contratto == "LAVORI", 8, 0)
    df["n_offerenti"] = rng.poisson(1 + base / 6) + 1
    disc = np.clip(base + rng.normal(0, 3, n), 0.5, 60)
    df["ribasso"] = np.where(rng.random(n) < np.where(df.n_offerenti == 1, 0.5, 0.05), 0.0, disc)
    return df


def test_time_split_is_past_vs_future():
    tr, te = time_split(synthetic(), "2026-01-01")
    assert tr.data_pubblicazione.max() < pd.Timestamp("2026-01-01") <= te.data_pubblicazione.min()


def test_buyer_stats_never_include_the_rows_own_target():
    df = synthetic(500)
    df.loc[0, "cf_stazione"] = "ONLY_ONCE"
    fb = FeatureBuilder().fit(df)
    X = fb.transform(df, is_train=True)
    # a buyer seen once has no other rows to learn from: its training feature must be the global prior
    assert X.loc[0, "buyer_n"] == 0 and abs(X.loc[0, "buyer_ribasso"] - fb.prior["ribasso"]) < 1e-9
    # at prediction time the same buyer is known (1 tender), shrunk toward the prior
    Xp = fb.transform(df.iloc[[0]])
    assert Xp.iloc[0].buyer_n == 1


def test_unknown_categories_and_buyers_are_handled():
    tr = synthetic(800)
    fb = FeatureBuilder().fit(tr)
    new = tr.iloc[:2].copy()
    new["regione"] = "MARTE"
    new["cf_stazione"] = "NEW_BUYER"
    X = fb.transform(new)
    assert (X.regione == len(fb.categories["regione"])).all() and (X.buyer_n == 0).all()


def test_models_learn_the_pattern_and_beat_a_baseline():
    tr, te = time_split(synthetic(6000, seed=1), "2026-01-01")
    m = TenderModels().fit(tr)
    p = m.predict(te)
    assert (p.disc_p10 <= p.disc_p50).all() and (p.disc_p50 <= p.disc_p90).all()
    assert p.p_zero.between(0, 1).all() and (p.expected_bidders > 0).all()
    base = GroupBaseline([["tipo_contratto"]]).fit(tr, tr.ribasso).predict(te)
    mae_model = np.abs(p.expected_discount - te.ribasso).mean()
    mae_base = np.abs(base - te.ribasso).mean()
    assert mae_model < mae_base   # the buyer effect is learnable; the baseline can't see it


def test_group_baseline_falls_back_to_broader_groups():
    df = pd.DataFrame({"a": ["x"] * 40 + ["y"] * 5, "b": ["p"] * 45})
    y = pd.Series([1.0] * 40 + [9.0] * 5)
    gb = GroupBaseline([["a"], ["b"]], min_n=30).fit(df, y)
    pred = gb.predict(pd.DataFrame({"a": ["x", "y", "z"], "b": ["p", "p", "q"]}))
    assert pred[0] == 1.0 and pred[1] == gb.tables[1][1]["p"] and pred[2] == gb.global_


def test_save_and_load(tmp_path):
    tr = synthetic(800)
    m = TenderModels().fit(tr)
    m.save(tmp_path / "m.joblib")
    m2 = TenderModels.load(tmp_path / "m.joblib")
    assert np.allclose(m.predict(tr.iloc[:5]).to_numpy(), m2.predict(tr.iloc[:5]).to_numpy())


def test_exclude_feature_and_conformal_widening():
    tr, te = time_split(synthetic(6000, seed=2), "2026-01-01")
    plain = TenderModels(exclude=("criterio_aggiudicazione",)).fit(tr)
    assert "criterio_aggiudicazione" not in plain.fb.columns and plain.widen == 0
    cal = TenderModels(exclude=("criterio_aggiudicazione",), calibrate=True).fit(tr)
    assert cal.widen >= 0
    p = cal.predict(te)
    pos = te.ribasso > 0
    cov = ((te.ribasso >= p.disc_p10) & (te.ribasso <= p.disc_p90))[pos].mean()
    assert cov > 0.7
