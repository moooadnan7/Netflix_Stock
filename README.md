# NFLX Trend Prediction & Risk Assessment (local LSTM)

Two small LSTM models that run **fully on-device** (no cloud AI APIs):

| Model | Predicts | Used for |
|-------|----------|----------|
| **Trend** | cumulative log-return over the next 5 trading days | expected reward |
| **Risk**  | log of realised volatility over the next 5 trading days | expected risk |

`risk.py` turns the risk forecast + current drawdown into a 0-100 **risk score** (LOW / MEDIUM / HIGH)
and combines it with the trend forecast into a reward-to-risk view.

```
NFLX.csv -> validate/clean -> 8 features -> 30-day windows -> LSTM (trend) --\
                                                              LSTM (risk)  ---> risk score + stance
        train.py -> optimize.py (prune -> ONNX -> INT8) -> infer.py (ONNX Runtime only)
```

![risk profile](outputs/nflx_risk_profile.png)

## Setup & run
```bash
pip install -r requirements.txt
cd src
python baselines.py            # baselines the LSTM must beat
python train.py trend          # -> outputs/trend_model.pt, trend_meta.json
python train.py risk
python optimize.py trend       # prune + ONNX + INT8 + benchmark
python optimize.py risk
python infer.py                # on-device report (ONNX Runtime, no PyTorch)
cd .. && pytest tests
```

## Design decisions (worth defending in an interview)
* **Chronological split 70/15/15**, never shuffled; the feature scaler is fitted on **train only** (tested).
* **Targets are returns / volatility, not prices.** Predicting the price itself gives a flattering R^2 because
  tomorrow's price is close to today's - it measures persistence, not skill.
* **Huber loss** - earnings days produce huge outliers (worst day: -24.6%).
* **Risk target = log realised vol**, so errors are relative and the output is always positive.
* **Risk score** = 0.6 x percentile of predicted vol + 0.4 x drawdown percentile. These weights and the
  33/66 bands are *heuristics* (`config.py`), not statistically fitted.

## Baselines (measured on the 148-sample test set, 2021-06-30 -> 2022-01-28)
| Task | Baseline | Result |
|------|----------|--------|
| Trend | always predict UP | 50.7% direction accuracy |
| Trend | 5-day momentum | 54.1% |
| Trend | Ridge regression | 48.6% |
| Risk | persistence (20d realised vol) | MAE 0.398 (log), corr 0.448 |
| Risk | Ridge regression | MAE 0.413, corr 0.509 |

**LSTM results:** produced by `train.py` -> `outputs/*_meta.json` (`metrics_fp32`) and, after
optimisation, `outputs/optimization_*.json`. Compare them with this table.

### Reading the results honestly
* Direction accuracy has a standard error of about +-4.1 points on 148 samples (and overlapping 5-day windows
  make it worse). Differences of a few points are noise. **Accuracy well above ~58% on direction should be
  treated as a leak until proven otherwise.**
* Volatility is the more forecastable quantity, so the risk model is where an LSTM can plausibly beat the baseline.
* The test period was calm (about 27% vol vs 41% in training) and ends with the January 2022 sell-off:
  a regime shift. Expect bias, and consider walk-forward validation for stronger evidence.

## Optimisation notes
* **Pruning** is unstructured magnitude pruning (30% of weights) with masked fine-tuning. On a dense ONNX graph
  this shrinks compressed size but **does not speed up inference**; real speed-ups need sparse kernels or
  structured pruning.
* **INT8 dynamic quantisation** via ONNX Runtime. The model has only ~53k parameters (about 200 KB), so absolute
  savings are small - check `optimization_*.json` for the measured size/latency/accuracy trade-off.

## Status
| Component | Status |
|-----------|--------|
| Data validation, features, windowing, split | tested (13 tests pass) |
| Risk metrics, score, stance | tested |
| Inference path | tested with a stand-in model session |
| LSTM training, pruning, ONNX export, INT8 | **written but not yet run** - requires your PyTorch environment |

## Limitations
Single stock, ~4 years of daily data, no transaction costs, no fundamentals/news. A research and learning tool -
**not financial advice**.
