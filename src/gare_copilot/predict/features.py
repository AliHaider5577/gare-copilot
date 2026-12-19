"""Turn tender rows into model features, without leaking the future.

Two kinds of features:
1. Simple ones: log of the value, duration, number of lots, month, PNRR flag.
2. Categories (contract type, procedure, CPV sector, region...) as integer codes. scikit-learn's gradient boosting
   handles them natively (no one-hot), but allows at most 255 values per feature, so rare values become "OTHER".

And one strong feature with a trap: the BUYER's history (average past discount, share of single-bidder tenders).
A buyer that always gets 25% discounts will probably get 25% again. The trap: if a training row's own discount is
inside its buyer's average, the model learns from the answer. So for training rows we use out-of-fold averages
(each fold's average is computed from the other folds), and for new tenders the average of the whole training set.
Averages are shrunk toward the global mean for buyers with few tenders ("smoothing"): 2 tenders are weak evidence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["tipo_contratto", "procedura", "criterio_aggiudicazione", "modalita_realizzazione", "cpv2", "cpv3",
               "regione"]
NUMERIC = ["log_importo", "log_importo_gara", "n_lotti", "durata_prevista", "mese_pub", "pnrr",
           "buyer_n", "buyer_ribasso", "buyer_zero_rate", "buyer_single_rate"]
MAX_CATEGORIES = 250
SMOOTH = 10  # a buyer needs ~10 past tenders before its own average counts as much as the global one


def _buyer_targets(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "cf_stazione": df.cf_stazione.fillna("?"),
        "ribasso": df.ribasso,
        "zero": (df.ribasso == 0).astype(float),
        "single": (df.n_offerenti == 1).astype(float),
    })


def _smoothed_stats(t: pd.DataFrame, prior: dict) -> pd.DataFrame:
    g = t.groupby("cf_stazione").agg(n=("ribasso", "size"), r=("ribasso", "sum"), z=("zero", "sum"), s=("single", "sum"))
    return pd.DataFrame({
        "buyer_n": g.n,
        "buyer_ribasso": (g.r + SMOOTH * prior["ribasso"]) / (g.n + SMOOTH),
        "buyer_zero_rate": (g.z + SMOOTH * prior["zero"]) / (g.n + SMOOTH),
        "buyer_single_rate": (g.s + SMOOTH * prior["single"]) / (g.n + SMOOTH),
    })


class FeatureBuilder:
    def __init__(self, exclude: tuple[str, ...] = ()):
        """exclude: features to leave out, e.g. ones that are not available when the model is used (see notebook 03)."""
        self.exclude = tuple(exclude)

    @property
    def columns(self) -> list[str]:
        return [c for c in NUMERIC + CATEGORICAL if c not in self.exclude]

    def fit(self, train: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> FeatureBuilder:
        self.categories = {}
        for c in CATEGORICAL:
            vc = train[c].fillna("NA").astype(str).value_counts()
            self.categories[c] = {v: i for i, v in enumerate(vc.index[:MAX_CATEGORIES])}  # rest -> OTHER
        t = _buyer_targets(train)
        self.prior = {"ribasso": t.ribasso.mean(), "zero": t.zero.mean(), "single": t.single.mean()}
        self.buyer_stats = _smoothed_stats(t, self.prior)
        # out-of-fold buyer stats for the training rows themselves
        rng = np.random.default_rng(seed)
        fold = rng.integers(0, n_folds, len(train))
        oof = pd.DataFrame(index=train.index, columns=self.buyer_stats.columns, dtype=float)
        for k in range(n_folds):
            stats = _smoothed_stats(t[fold != k], self.prior)
            rows = t[fold == k]
            oof.loc[rows.index] = stats.reindex(rows.cf_stazione).to_numpy()
        self._train_oof = oof
        self._train_index = train.index
        return self

    def _base(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        X["log_importo"] = np.log10(df.importo_lotto.clip(lower=1))
        X["log_importo_gara"] = np.log10(df.importo_gara.fillna(df.importo_lotto).clip(lower=1))
        X["n_lotti"] = df.n_lotti.fillna(1).clip(upper=500)
        X["durata_prevista"] = df.durata_prevista
        X["mese_pub"] = df.mese_pub
        X["pnrr"] = df.pnrr.astype(float)
        for c in CATEGORICAL:
            codes = self.categories[c]
            other = len(codes)
            X[c] = df[c].fillna("NA").astype(str).map(codes).fillna(other).astype(int)
        return X

    def transform(self, df: pd.DataFrame, is_train: bool = False) -> pd.DataFrame:
        X = self._base(df)
        if is_train:
            stats = self._train_oof.loc[df.index]
        else:
            stats = self.buyer_stats.reindex(df.cf_stazione.fillna("?")).set_axis(df.index)
        unseen = stats.buyer_n.isna()
        stats = stats.astype(float)
        stats.loc[unseen, "buyer_n"] = 0
        for col, key in [("buyer_ribasso", "ribasso"), ("buyer_zero_rate", "zero"), ("buyer_single_rate", "single")]:
            stats.loc[unseen, col] = self.prior[key]   # never seen this buyer: use the global average
        X = X.join(stats)
        return X[self.columns]

    @property
    def categorical_mask(self) -> list[bool]:
        return [c in CATEGORICAL for c in self.columns]
