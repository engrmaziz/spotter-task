"""Two-stage freight rate model.

Stage 1 - a small linear model on log(rate) that owns everything we need to
extrapolate in time: distance, equipment, weight, market_index, a linear time
trend and the quarter-end ramp. Being linear, its behaviour on unseen dates
(Nov/Dec) is predictable and easy to sanity check.

Stage 2 - LightGBM trained on the stage-1 residual (passed as init_score) using
lane/load features only. It picks up the non-linear lane geography and load
effects. It deliberately does NOT see market_index or any date features: in
backtests, letting the trees use market_index made them learn market x time
artefacts (low market days only exist in Jan/Feb in training) and Sep error
jumped from ~1.6% to ~2.5% MAPE.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

LINEAR_FEATURES = [
    "log_distance",
    "is_reefer",
    "is_flatbed",
    "weight_10k",
    "market_index",
    "t_100d",
    "qend_ramp",
]

TREE_FEATURES = [
    "log_distance",
    "distance",
    "equipment_code",
    "weight",
    "quote_signal",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "crow_miles",
    "circuity",
    "delta_lat",
    "delta_lon",
]

LGB_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 7,
}
NUM_BOOST_ROUND = 1500


def _linear_matrix(frame: pd.DataFrame, weight_fill: float) -> np.ndarray:
    cols = {
        "log_distance": frame["log_distance"],
        "is_reefer": (frame["equipment"] == "Reefer").astype(float),
        "is_flatbed": (frame["equipment"] == "Flatbed").astype(float),
        "weight_10k": frame["weight"].fillna(weight_fill) / 10_000,
        "market_index": frame["market_index"],
        "t_100d": frame["t_days"] / 100,
        "qend_ramp": frame["qend_ramp"],
    }
    return np.column_stack([cols[name] for name in LINEAR_FEATURES]).astype(float)


@dataclass
class FreightRateModel:
    lgb_params: dict = field(default_factory=lambda: dict(LGB_PARAMS))
    num_boost_round: int = NUM_BOOST_ROUND
    ridge_alpha: float = 1e-3

    def fit(self, frame: pd.DataFrame, target: pd.Series) -> "FreightRateModel":
        y = np.log(target.to_numpy())
        self.weight_fill_ = float(frame["weight"].median())

        X_lin = _linear_matrix(frame, self.weight_fill_)
        self.linear_ = Ridge(alpha=self.ridge_alpha).fit(X_lin, y)
        base = self.linear_.predict(X_lin)

        train_set = lgb.Dataset(frame[TREE_FEATURES], label=y, init_score=base)
        self.booster_ = lgb.train(self.lgb_params, train_set, num_boost_round=self.num_boost_round)
        return self

    def predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        base = self.linear_.predict(_linear_matrix(frame, self.weight_fill_))
        return base + self.booster_.predict(frame[TREE_FEATURES])

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(frame))

    def linear_coefficients(self) -> pd.Series:
        coef = pd.Series(self.linear_.coef_, index=LINEAR_FEATURES)
        coef["intercept"] = self.linear_.intercept_
        return coef
