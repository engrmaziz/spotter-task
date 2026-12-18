# Freight Rate Prediction

Predicts `posted_rate` for truckload freight from lane, equipment, weight, date and market signals.
Trained on Jan–Oct 2025 (`data/train_test.csv`), predicting Nov–Dec 2025 (`data/validation.csv`).

**Backtest result:** 1.56% MAPE / $37 MAE averaged over four time-based folds
(baseline log-linear model: 3.81% / $89).

## Run it

Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python train.py   # backtest, final fit, writes validation_predictions.csv and fills data/december_chart_inputs.csv
python eda.py     # data-quality summary + figures in reports/figures/
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`train.py` takes ~10 seconds on a laptop. `python train.py --skip-backtest` only fits and predicts.
Outputs:

| File | What |
|---|---|
| `validation_predictions.csv` | `load_id,predicted_rate` for all 12,000 validation loads |
| `data/december_chart_inputs.csv` | the 31 December rows with `predicted_rate` filled |
| `scorer_results/candidate_december.png` | chart produced by the provided `score.py` |
| `reports/backtest_results.csv` | per-fold metrics |
| `reports/figures/` | EDA / backtest figures used in the report |

## What I found in the data

- **Corrupted labels.** 677 rows (1.4%) have a rate 2–5x too high or too low for their lane. There is a clean gap
  between them and normal loads (normal noise is ~4% around a simple log-linear fit), so they are flagged with a
  robust log-linear fit and dropped from training. See `reports/figures/label_outliers.png`.
- **Negative weights** (292 train / 145 validation). The absolute values follow the normal weight distribution and
  `-47,500` mirrors the `47,500` cap, so it's a sign error → `abs()`.
- **Missing values.** `weight` (~0.6%) is left as NaN for LightGBM and median-filled for the linear stage.
  `market_index` (~0.8%) is filled with that day's mean: the index is a daily level plus small per-load noise
  (within-day sd 0.025).
- **New cities in validation.** 8 cities (Chicago, Charlotte, San Diego, …) appear only in validation, touching
  1,447 loads. City coordinates are consistent across files, so the model uses lat/lon features instead of city IDs.
  Holding out 8 cities in a backtest gave 1.52% MAPE on their loads vs 1.42% on the rest.
- **Time structure.** After controlling for lane, load and market, rates drift up ~0.5%/month and **ramp up about 4%
  through the last month of every quarter** (Mar, Jun, Sep), then reset. The December forecast needs this.
- **market_index** has a strong weekly cycle (high Thu, low Sun) and drives rates roughly linearly
  (log-rate slope ≈ 0.14 per unit). Market level and the time trend move together over
  the year (e.g. low-market days in the first half only occur in Jan/Feb), so the two are partly confounded.

## Model

Two stages, both on `log(rate)`:

1. **Linear stage** (`Ridge`): log distance, equipment, weight, `market_index`, a linear time trend and the quarter-end
   ramp. Everything that has to be extrapolated to Nov/Dec lives here, so the out-of-time behaviour is simple and
   inspectable (coefficients are printed by `train.py`).
2. **LightGBM** fitted on top of stage 1 (stage-1 prediction as `init_score`) with lane/load features only:
   coordinates, distance, crow-fly miles, circuity, equipment, weight, `quote_signal`.
   It does **not** get `market_index` or dates. Letting the trees see `market_index` made them learn the market×time
   confounding, and Aug–Sep backtest error went from 1.6% to 2.5%.

## Validation approach

Random K-fold would leak future market conditions into training and hide the part that is actually hard
(extrapolating forward in time), so all evaluation is time-based with expanding windows and 2-month test periods,
matching the Nov–Dec horizon:

| Fold | Type | Baseline MAPE | Model MAPE |
|---|---|---|---|
| Jan–Apr → May–Jun | aligned | 3.21% | 1.38% |
| Jan–Jul → Aug–Sep | aligned | 4.38% | 1.62% |
| Jan–Jun → Jul–Aug | rolling | 2.98% | 1.80% |
| Jan–Aug → Sep–Oct | rolling | 4.67% | 1.43% |

"Aligned" folds reproduce the real setup exactly: training includes the first month of a quarter and the test window
is that quarter's 2nd and 3rd month (Oct is in training, Nov–Dec are predicted). Corrupted labels are removed from the
test months too, so these numbers describe accuracy on genuine rates. For reference, a random split gives ~1.1% MAPE,
which is roughly the noise floor.

The final model is refit on all clean Jan–Oct data.

## December chart

`data/december_chart_inputs.csv` only has pickup, delivery, distance, equipment, weight and date. The other inputs:

- coordinates come from the city lookup (both cities exist in train),
- `market_index` is the daily mean from `validation.csv`, which covers every December date,
- `quote_signal` is the training median.

The resulting curve has the weekly market cycle on top of the quarter-end climb: $823 on Dec 1 to $886 on Dec 31.
For comparison, the same lane (Dry Van) traded at $796–865 in October.

## Layout

```
├── train.py            # backtest, final fit, predictions
├── eda.py              # data-quality summary and figures
├── score.py            # provided scorer (unchanged)
├── src/
│   ├── data.py         # loading, cleaning, label-outlier flagging
│   ├── features.py     # calendar / lane / load features
│   ├── model.py        # two-stage model
│   └── evaluation.py   # time-based folds and metrics
├── data/               # provided CSVs
└── reports/            # backtest results, figures, report
```

## What I'd do next

- Get more than 10 months of history to tell whether the quarter-end ramp and trend are stable, and whether there is
  holiday seasonality (Thanksgiving/Christmas aren't in the training window).
- Prediction intervals (quantile LightGBM on the residual) so pricing can see the uncertainty per load.
- Monitor drift in market_index and in the label-outlier rate once this runs on live data.
