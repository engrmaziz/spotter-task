"""Exploratory analysis: prints the data-quality summary and saves the report figures.

    python eda.py
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import data, features
from src.model import TREE_FEATURES

FIG_DIR = Path(__file__).resolve().parent / "reports" / "figures"
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9.5,
    "axes.edgecolor": "#b5b5b5", "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
})


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print(f"saved reports/figures/{name}")


def data_quality(train_raw: pd.DataFrame, valid_raw: pd.DataFrame) -> None:
    print("== Data quality ==")
    for name, frame in (("train_test", train_raw), ("validation", valid_raw)):
        print(f"{name}: {len(frame):,} rows, {frame['date'].min().date()} -> {frame['date'].max().date()}")
        print(f"  missing weight: {frame['weight'].isna().sum()}, negative weight: {(frame['weight'] < 0).sum()}, "
              f"missing market_index: {frame['market_index'].isna().sum()}")
    seen = set(train_raw["pickup"]) | set(train_raw["delivery"])
    new = sorted((set(valid_raw["pickup"]) | set(valid_raw["delivery"])) - seen)
    touches = (~valid_raw["pickup"].isin(seen) | ~valid_raw["delivery"].isin(seen)).sum()
    print(f"  cities only in validation ({len(new)}): {', '.join(new)} -> {touches:,} validation loads")
    within_day_sd = train_raw.groupby("date")["market_index"].std().mean()
    print(f"  market_index within-day sd: {within_day_sd:.3f} (daily mean varies "
          f"{train_raw.groupby('date')['market_index'].mean().min():.2f}-"
          f"{train_raw.groupby('date')['market_index'].mean().max():.2f})")


def outlier_figure(train: pd.DataFrame, outliers: pd.Series) -> None:
    rpm = train[data.TARGET] / train["distance"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.scatter(train.loc[~outliers, "distance"], rpm[~outliers], s=3, color=BLUE, alpha=0.15,
               linewidths=0, label=f"kept ({(~outliers).sum():,})")
    ax.scatter(train.loc[outliers, "distance"], rpm[outliers], s=9, color=ORANGE, alpha=0.8,
               linewidths=0, label=f"flagged as corrupted ({outliers.sum():,})")
    ax.set_yscale("log")
    ax.set_yticks([0.25, 0.5, 1, 2, 4, 8, 16])
    ax.set_yticklabels(["0.25", "0.5", "1", "2", "4", "8", "16"])
    ax.set_xlabel("Distance (miles)")
    ax.set_ylabel("Posted rate per mile ($, log scale)")
    ax.set_title("Label outliers: ~1.4% of rates are 2-5x too high or too low", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, markerscale=3)
    save(fig, "label_outliers.png")


def daily_time_effect(train: pd.DataFrame) -> pd.Series:
    """Average daily residual after removing lane/load/market effects (backfitting)."""
    y = np.log(train[data.TARGET])
    X_mi = np.column_stack([np.ones(len(train)), train["market_index"]])
    offset = np.zeros(len(train))
    params = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 31, "verbose": -1, "seed": 7}
    for _ in range(3):
        beta, *_ = np.linalg.lstsq(X_mi, y - offset, rcond=None)
        booster = lgb.train(params, lgb.Dataset(train[TREE_FEATURES], y - offset - X_mi @ beta), 500)
        resid = y - booster.predict(train[TREE_FEATURES]) - X_mi @ beta
        offset = resid.groupby(train["date"]).transform("mean").to_numpy()
    effect = resid.groupby(train["date"]).mean()
    return (effect - effect.mean()) * 100


def time_effect_figure(effect: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for month in (3, 6, 9):
        start = pd.Timestamp(2025, month, 1)
        ax.axvspan(start, start + pd.offsets.MonthEnd(0), color="#f0f0f0", lw=0)
    smooth = effect.rolling(3, center=True, min_periods=1).mean()
    ax.plot(effect.index, effect.values, color=BLUE, alpha=0.25, lw=1)
    ax.plot(smooth.index, smooth.values, color=BLUE, lw=2)
    ax.axhline(0, color="#b5b5b5", lw=0.8)
    ax.set_ylabel("Rate vs. average (%)")
    ax.set_title("Time effect after controlling for lane, load and market_index", loc="left", fontweight="bold")
    ax.text(pd.Timestamp("2025-03-02"), effect.max() * 0.95, "shaded = last month of quarter\n(rates ramp ~+4%, then reset)",
            fontsize=8.5, color=MUTED, va="top")
    fig.autofmt_xdate()
    save(fig, "time_effect.png")


def market_index_figure(train_raw: pd.DataFrame, valid_raw: pd.DataFrame) -> None:
    daily = data.daily_market_index(train_raw, valid_raw)
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.plot(daily.index, daily.values, color=BLUE, lw=1.4)
    ax.axvline(pd.Timestamp("2025-11-01"), color=MUTED, lw=1, ls="--")
    ax.text(pd.Timestamp("2025-11-04"), daily.max(), "validation\n(Nov-Dec)", fontsize=8.5, color=MUTED, va="top")
    ax.set_ylabel("Daily mean market_index")
    ax.set_title("market_index: seasonal level plus a weekly cycle (peaks Thu, lows Sun)", loc="left", fontweight="bold")
    fig.autofmt_xdate()
    save(fig, "market_index.png")


def backtest_figure() -> None:
    path = Path(__file__).resolve().parent / "reports" / "backtest_results.csv"
    if not path.exists():
        print("reports/backtest_results.csv not found - run train.py first to get the backtest figure")
        return
    res = pd.read_csv(path)
    folds = list(dict.fromkeys(res["fold"]))
    x = np.arange(len(folds))
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for i, (model, color, label) in enumerate([("baseline_loglinear", "#9c9c9c", "Baseline (log-linear, no time terms)"),
                                               ("two_stage_model", BLUE, "Two-stage model")]):
        vals = res[res["model"] == model].set_index("fold").loc[folds, "mape"]
        bars = ax.bar(x + (i - 0.5) * 0.36, vals, width=0.34, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, color=TEXT, padding=2)
    ax.set_xticks(x, [f.replace(" -> ", "\n-> ") for f in folds])
    ax.set_ylabel("MAPE (%)")
    ax.set_title("Time-based backtest: test months never seen in training", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    ax.set_ylim(0, res["mape"].max() * 1.25)
    ax.grid(axis="x", visible=False)
    save(fig, "backtest_mape.png")


def main() -> None:
    train_raw, valid_raw = data.load_train(), data.load_validation()
    data_quality(train_raw, valid_raw)

    market_by_day = data.daily_market_index(train_raw, valid_raw)
    train = features.build_features(data.clean_features(train_raw, market_by_day))
    outliers = data.flag_label_outliers(train)
    print(f"  corrupted labels: {outliers.sum()} ({outliers.mean():.2%})")

    outlier_figure(train, outliers)
    effect = daily_time_effect(train[~outliers].reset_index(drop=True))
    monthly = effect.groupby(effect.index.month).agg(["first", "mean", "last"]).round(2)
    print("\n== Time effect by month (%, first day / mean / last day) ==\n" + monthly.to_string())
    time_effect_figure(effect)
    market_index_figure(train_raw, valid_raw)
    backtest_figure()


if __name__ == "__main__":
    main()
