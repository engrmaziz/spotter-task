"""Loading and cleaning for the freight rate data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

TRAIN_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"

TARGET = "posted_rate"

# Labels that are this far (in log space) from a simple robust fit are treated as
# corrupted. The real ones are off by roughly 2x-5x, normal noise is ~4%, and
# there is nothing in between, so the exact cut-off barely matters.
LABEL_OUTLIER_LOG_THRESHOLD = 0.30


def load_train(path: Path = TRAIN_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def load_validation(path: Path = VALIDATION_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def load_december(path: Path = DECEMBER_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon) lookup built from pickup and delivery columns.

    Every city has exactly one coordinate pair in the data, so this is a clean
    lookup (used for the December chart inputs, which have no coordinates).
    """
    parts = []
    for frame in frames:
        for side in ("pickup", "delivery"):
            part = frame[[side, f"{side}_lat", f"{side}_lon"]]
            parts.append(part.set_axis(["city", "lat", "lon"], axis=1))
    coords = pd.concat(parts).drop_duplicates()
    if coords["city"].duplicated().any():
        bad = coords.loc[coords["city"].duplicated(keep=False), "city"].unique()
        raise ValueError(f"cities with more than one coordinate pair: {list(bad)}")
    return coords.set_index("city")


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Mean market_index per date.

    market_index is a daily market level plus per-load noise (sd ~0.025 within a
    day), so the daily mean is a good stand-in when the value is missing.
    """
    stacked = pd.concat([f[["date", "market_index"]] for f in frames])
    return stacked.groupby("date")["market_index"].mean()


def clean_features(frame: pd.DataFrame, market_by_day: pd.Series) -> pd.DataFrame:
    """Fix feature-level data quality issues. Works for train, validation and December."""
    out = frame.copy()

    # ~0.6% of weights are negative. Their absolute values follow the same
    # distribution as the positive ones (and -47,500 mirrors the 47,500 cap), so
    # this is a sign error rather than a different kind of load.
    out["weight"] = out["weight"].abs()
    # Missing weights (~0.6%) are left as NaN; LightGBM handles them natively and
    # the linear base model imputes the median.

    # ~0.8% of market_index values are missing -> fill with that day's mean.
    out["market_index_missing"] = out["market_index"].isna().astype(int)
    out["market_index"] = out["market_index"].fillna(out["date"].map(market_by_day))
    return out


def flag_label_outliers(frame: pd.DataFrame, threshold: float = LABEL_OUTLIER_LOG_THRESHOLD) -> pd.Series:
    """Boolean mask of rows whose posted_rate looks corrupted.

    Fits log(rate) ~ log(distance) + equipment + weight + log(market_index) with
    iterative trimming, then flags rows whose residual is above the threshold.
    """
    y = np.log(frame[TARGET].to_numpy())
    X = np.column_stack(
        [
            np.ones(len(frame)),
            np.log(frame["distance"]),
            (frame["equipment"] == "Reefer").astype(float),
            (frame["equipment"] == "Flatbed").astype(float),
            frame["weight"].fillna(frame["weight"].median()) / 10_000,
            np.log(frame["market_index"]),
        ]
    )
    keep = np.ones(len(frame), dtype=bool)
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        resid = y - X @ coef
        keep = np.abs(resid) < threshold
    return pd.Series(~keep, index=frame.index, name="label_outlier")
