"""Time-based backtesting.

The final predictions are for Nov-Dec 2025, i.e. the 2nd and 3rd month of Q4,
with October (Q4's 1st month) as the last month we have labels for. A random
split would leak future market conditions into training and hide the hard part
(extrapolating the time trend and the quarter-end ramp), so every fold trains on
all months up to a cut-off and tests on the next two months.

"aligned" folds reproduce the real situation exactly (train up to and including
the first month of a quarter, test on the rest of it). "rolling" folds are the
plain expanding-window version and include a test window that starts a new,
unseen quarter, which is a harder case.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    name: str
    train_through_month: int
    test_months: tuple[int, ...]
    kind: str


FOLDS = [
    Fold("Jan-Apr -> May-Jun", 4, (5, 6), "aligned"),
    Fold("Jan-Jul -> Aug-Sep", 7, (8, 9), "aligned"),
    Fold("Jan-Jun -> Jul-Aug", 6, (7, 8), "rolling"),
    Fold("Jan-Aug -> Sep-Oct", 8, (9, 10), "rolling"),
]


def split(frame: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    month = frame["date"].dt.month
    return frame[month <= fold.train_through_month], frame[month.isin(fold.test_months)]


def regression_metrics(actual, predicted) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    err = predicted - actual
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape": float(np.mean(np.abs(err) / actual) * 100),
        "bias_pct": float(np.mean(err / actual) * 100),
        "r2": float(1 - np.sum(err**2) / np.sum((actual - actual.mean()) ** 2)),
    }
