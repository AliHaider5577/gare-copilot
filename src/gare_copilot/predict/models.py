"""The three prediction models and the baselines they must beat.

Why two models for the discount: about a third of awarded lots report exactly 0%. A single regression model would
predict a blurred value in between (say 6%) that is wrong for both groups. So:
  1. zero_model:      probability that the winning discount is 0%           (classifier)
  2. discount_models: discount when it is above 0%, as a range p10 / p50 / p90 (three quantile regressors)
  expected discount = (1 - p_zero) * median discount when positive
This is called a hurdle model. The range is more honest for a user than one number.

  3. bidders_model:   expected number of bidding companies (Poisson loss: counts are >= 0 and skewed)
     single_model:    probability of only one bidder (a known risk signal in procurement)

Calibrated range (conformalized quantile regression): quantile models trained on 2024-2025 were a bit
overconfident on 2026 (their p10-p90 range held 75% of real discounts instead of 80%). So we keep the most recent
part of the training period aside as a calibration set, measure how far outside the range the real discounts fall
there, and widen the range by that amount. Then all models are retrained on the full training period (keeping the
widening), so no model loses the most recent months, which are the most relevant for the future. It's a simple, distribution-free fix with a coverage guarantee when
the future looks like the calibration period.

All are scikit-learn HistGradientBoosting: gradient-boosted trees that handle missing values and categories natively,
fast on 100k+ rows, no extra system libraries (LightGBM needs libomp on Macs).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .features import FeatureBuilder

QUANTILES = (0.1, 0.5, 0.9)


def _common(mask, seed):
    return dict(categorical_features=mask, max_iter=400, learning_rate=0.05, max_leaf_nodes=63,
                min_samples_leaf=40, l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                n_iter_no_change=30, random_state=seed)


class TenderModels:
    def __init__(self, seed: int = 0, exclude: tuple[str, ...] = (), calibrate: bool = False,
                 calib_frac: float = 0.15, coverage: float = 0.8):
        self.seed = seed
        self.fb = FeatureBuilder(exclude)
        self.calibrate, self.calib_frac, self.coverage = calibrate, calib_frac, coverage
        self.widen = 0.0

    def fit(self, train: pd.DataFrame) -> TenderModels:
        if self.calibrate:   # 1) measure the widening on the newest tenders, 2) refit everything on all data
            ordered = train.sort_values("data_pubblicazione")
            n_cal = int(len(ordered) * self.calib_frac)
            self._fit(ordered.iloc[:-n_cal], calib=ordered.iloc[-n_cal:])
        return self._fit(train, calib=None, keep_widen=self.calibrate)

    def _fit(self, train: pd.DataFrame, calib: pd.DataFrame | None, keep_widen: bool = False) -> TenderModels:
        if not keep_widen:
            self.widen = 0.0
        self.fb = FeatureBuilder(self.fb.exclude)
        self.fb.fit(train, seed=self.seed)
        X = self.fb.transform(train, is_train=True)
        mask = self.fb.categorical_mask
        y = train.ribasso.to_numpy()
        pos = y > 0
        self.zero_model = HistGradientBoostingClassifier(**_common(mask, self.seed)).fit(X, (y == 0).astype(int))
        self.discount_models = {
            q: HistGradientBoostingRegressor(loss="quantile", quantile=q, **_common(mask, self.seed)).fit(X[pos], y[pos])
            for q in QUANTILES
        }
        b = train.n_offerenti.clip(upper=100).to_numpy()   # a few tenders report hundreds of bidders: cap outliers
        self.bidders_model = HistGradientBoostingRegressor(loss="poisson", **_common(mask, self.seed)).fit(X, b)
        self.single_model = HistGradientBoostingClassifier(**_common(mask, self.seed)).fit(X, (b == 1).astype(int))
        if calib is not None:
            c = calib[calib.ribasso > 0]
            self.widen = 0.0
            p = self.predict(c)
            score = np.maximum(p.disc_p10 - c.ribasso, c.ribasso - p.disc_p90)   # > 0 = outside the range
            n = len(score)
            level = min(1.0, np.ceil((n + 1) * self.coverage) / n)
            self.widen = float(max(0.0, np.quantile(score, level)))
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self.fb.transform(df)
        out = pd.DataFrame(index=df.index)
        out["p_zero"] = self.zero_model.predict_proba(X)[:, 1]
        qs = np.column_stack([self.discount_models[q].predict(X) for q in QUANTILES])
        qs = np.sort(np.clip(qs, 0, 100), axis=1)          # quantile models can cross; keep p10 <= p50 <= p90
        out["disc_p10"], out["disc_p50"], out["disc_p90"] = qs.T
        out["disc_p10"] = (out.disc_p10 - self.widen).clip(lower=0)   # widen = 0 unless calibrated
        out["disc_p90"] = (out.disc_p90 + self.widen).clip(upper=100)
        out["expected_discount"] = (1 - out.p_zero) * out.disc_p50
        out["expected_bidders"] = self.bidders_model.predict(X)
        out["p_single_bidder"] = self.single_model.predict_proba(X)[:, 1]
        return out

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> TenderModels:
        return joblib.load(path)


class GroupBaseline:
    """Predict a statistic of the target for the most specific group seen in training, falling back to broader
    groups when a group is too small. E.g. median discount for (CPV sector, region), else (contract type, procedure),
    else the global median. This is what a careful analyst would do in a spreadsheet: the model must beat it."""

    def __init__(self, levels: list[list[str]], stat: str = "median", min_n: int = 30):
        self.levels, self.stat, self.min_n = levels, stat, min_n

    def fit(self, df: pd.DataFrame, y: pd.Series) -> GroupBaseline:
        d = df.assign(_y=y.to_numpy())
        self.global_ = float(getattr(d._y, self.stat)())
        self.tables = []
        for cols in self.levels:
            g = d.groupby(cols, dropna=False)._y.agg([self.stat, "size"])
            self.tables.append((cols, g[g["size"] >= self.min_n][self.stat]))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        out = np.full(len(df), np.nan)
        for cols, table in self.tables:
            keys = pd.MultiIndex.from_frame(df[cols]) if len(cols) > 1 else pd.Index(df[cols[0]])
            vals = table.reindex(keys).to_numpy()
            fill = np.isnan(out) & ~pd.isna(vals)
            out[fill] = vals[fill]
        out[np.isnan(out)] = self.global_
        return out
