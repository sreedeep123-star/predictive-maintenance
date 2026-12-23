# Predictive Maintenance & Cost-Aware Scheduling Engine

An end-to-end system that predicts the **Remaining Useful Life (RUL)** of turbofan engines from multivariate
sensor time series (NASA C-MAPSS), explains *why* each engine is degrading, converts predictions into
**calibrated failure probabilities**, and computes a **capacity-constrained, cost-optimal maintenance
schedule** with savings measured against ground-truth failure times.

Every number in the UI and below is produced by the trained models on the real dataset. Nothing is
hardcoded or simulated for display.

| Question | Where it is answered |
|---|---|
| How long can a machine safely keep operating? | *Safe operating cycles* (5th percentile of the predicted life distribution), Fleet & Engine pages |
| What is its predicted RUL? | LightGBM and LSTM predictions with 90% intervals |
| Which sensors drive its degradation? | Per-engine TreeSHAP (LightGBM) and Integrated Gradients (LSTM, time × sensor) |
| When should maintenance happen? | Renewal-reward cost model + exact capacity-constrained assignment |
| How much money does it save? | Backtest vs run-to-failure and optimal fixed-age maintenance using NASA ground truth |

![Fleet radar](docs/screenshots/fleet.jpg)

The **TurbineIQ** console is built for exploration. The Fleet radar lets you switch the failure horizon, hover
engines in the inspector and filter by clicking the risk chart. The Engine view has a draggable what-if
failure-probability slider and clickable explanations. The Mission planner offers scenario presets and live
cost sliders that re-run the optimiser. Press <kbd>Ctrl</kbd>+<kbd>K</kbd> to jump to any engine, page or dataset.

| Engine diagnosis | Mission planner |
|---|---|
| ![Engine](docs/screenshots/engine.jpg) | ![Planner](docs/screenshots/scheduler.jpg) |

---

## Results (CPU, seed 42, RUL cap 125, 30-cycle windows)

RMSE / NASA score. *Validation*: 20% of training engines held out by engine id (all windows).
*Test*: official test set, one prediction per engine at its last observed cycle.

| Subset | Champion¹ | Val LightGBM | Val LSTM | Test LightGBM | Test LSTM | Test (capped truth²) LightGBM | Test (capped truth²) LSTM |
|---|---|---|---|---|---|---|---|
| FD001 | LSTM | 14.33 | 13.82 | 15.73 / 419 | **14.81 / 406** | 14.61 / 387 | 13.34 / 365 |
| FD002 | LSTM | 16.44 | 15.25 | 26.31 / 8230 | 26.37 / 9507 | 14.69 / 1083 | 14.26 / 1359 |
| FD003 | LightGBM | 11.27 | 11.54 | 15.51 / **439** | 15.45 / 699 | 13.99 / 389 | 14.17 / 663 |
| FD004 | LSTM | 17.05 | 16.44 | 26.74 / **4567** | 26.60 / 5133 | 15.44 / 1353 | 14.39 / 1169 |

¹ Selected on **validation** RMSE; the test set is never used for model selection.
² Models are trained on RUL capped at 125 and cannot output more. FD002/FD004 test sets contain many engines
whose true RUL is far above the cap (57 of 259 in FD002), which dominates the raw-truth RMSE. Both views are
reported in the UI.

**Scheduling backtest** (default economics, auto capacity = 5% of fleet per 5-cycle period, 150-cycle horizon).
Cost per operating cycle, using each test engine's true failure time:

| Subset | Engines | Failures: predictive / fixed-age / run-to-failure | Cost/cycle: predictive / fixed-age / RTF | Reduction vs RTF | Reduction vs fixed-age |
|---|---|---|---|---|---|
| FD001 | 100 | 1 / 0 / 100 | 726 / 1,284 / 2,251 | 67.7% | 43.4% |
| FD002 | 259 | 16 / 10 / 259 | 923 / 1,120 / 2,094 | 55.9% | 17.6% |
| FD003 | 100 | 2 / 3 / 100 | 751 / 1,544 / 2,257 | 66.7% | 51.4% |
| FD004 | 248 | 5 / 7 / 248 | 746 / 1,401 / 1,964 | 62.0% | 46.8% |

Capacity matters. With FD001 limited to 2–3 jobs per period, too many engines need service at once and the
predictive policy becomes worse than fixed-age maintenance, which ignores capacity. The UI exposes these
constraints and reports deferred engines prominently.

---

## Architecture

```
predictive-maintenance/
├── backend/
│   ├── pm_engine/                  # Core library (framework-agnostic)
│   │   ├── config.py               # All tunables, env-driven
│   │   ├── logging_config.py       # Structured JSON logs
│   │   ├── data/                   # download · validation · loader · preprocessing (+ windows, splits)
│   │   ├── features/engineering.py # Causal rolling/slope/lag features
│   │   ├── models/                 # metrics (NASA score) · LightGBM · PyTorch LSTM + trainer
│   │   ├── explain/explainers.py   # TreeSHAP · Integrated Gradients
│   │   ├── eda/analysis.py         # Automated EDA (JSON + optional PNG report)
│   │   ├── scheduling/             # reliability · cost model · optimizer · savings/backtest
│   │   ├── pipeline/train.py       # End-to-end training pipeline
│   │   ├── serving.py              # Inference/explanations/scheduling from persisted artifacts
│   │   └── cli.py                  # download | validate | train | eda-report
│   ├── app/                        # FastAPI app, SQLAlchemy models, background training jobs
│   ├── tests/                      # 40 pytest tests incl. full API integration
│   └── Dockerfile
├── frontend/                       # React + TypeScript + Vite + Tailwind + Recharts + Lucide
├── airflow/dags/pm_pipeline.py     # Optional orchestration (download → validate → train ×4)
├── docker-compose.yml              # PostgreSQL · API · web · trainer (profile) · airflow (profile)
└── .github/workflows/ci.yml
```

### Data pipeline
* **Acquisition**: tries the official NASA archive, then public mirrors of the unmodified files. Row and engine
  counts are verified against the official readme. Manual upload is available via the API/UI.
* **Validation** (`data/validation.py`): column count, non-numeric/infinite values, missing values, exact
  duplicates (removed and reported), conflicting `(unit, cycle)` duplicates (error), unit-id/cycle integrity
  (start, gaps), RUL label count. Errors block the pipeline, and an upload is accepted only if every file passes.
  Nothing is dropped silently.
* **Missing values**: per-unit forward fill (causal), then training-set median. Imputation counts are recorded.
* **Operating regimes**: KMeans on the operating settings. Regimes are accepted only if they explain more than 99% of
  setting variance, which detects the six conditions in FD002/FD004 and one in FD001/FD003. Sensors are z-scored
  **per regime**.
* **Feature selection**: sensors that are constant or quantised to ≤2 values within a regime are dropped. On FD001
  this leaves the standard 14 sensors.
* **Targets**: `RUL = max_cycle(unit) − cycle`, optionally capped (`PM_RUL_CAP`, default 125). Capping removes
  label noise from the early-life period where degradation is unobservable. The trade-off is that predictions
  saturate at the cap.
* **Leakage controls**: engine-level train/validation split. Preprocessor fitted on training engines only.
  Windows never span engines. Tabular features are causal (a unit test proves truncating the future leaves past
  features unchanged). Test ground truth is used only for scoring.

### Models
* **LightGBM baseline**: current readings plus rolling mean/std (5/10/20), rolling OLS slope, lags (1/3/5),
  operating settings and cycle. Huber objective, early stopping on validation engines.
* **PyTorch LSTM**: configurable layers/hidden size/dropout, MLP head, Huber loss, AdamW, ReduceLROnPlateau,
  early stopping with best-checkpoint restore, gradient clipping, deterministic seeds, CUDA when available with
  CPU fallback. Training, inference and serialisation are separate methods.
* **NASA score**: `d = pred − true`; `s = exp(−d/13) − 1` if `d < 0`, `exp(d/10) − 1` otherwise, summed.
  Late (over-optimistic) predictions are penalised more because they schedule maintenance after the failure.

### Explainability
* **TreeSHAP**: exact SHAP values, summed from engineered features back to physical sensors (additivity
  preserved). Available as global importance and per engine.
* **Integrated Gradients** for the LSTM: a time × sensor attribution map. The completeness gap is reported
  to show attribution quality.

### From predictions to decisions
1. **Calibrated uncertainty** (`scheduling/reliability.py`): validation residuals `e = true − pred` are binned by
   predicted RUL (errors are heteroscedastic). For a prediction `p`, the remaining life distribution is
   `T = max(p + e, 0)`. This gives failure probabilities, 90% intervals and *safe operating cycles*.
2. **Cost model** (`scheduling/cost_model.py`), with maintenance at τ:
   `E[C(τ)] = P(T ≥ τ)·(C_p + d_p·c_d) + P(T < τ)·(C_f + d_u·c_d) + C_i·E[⌊min(T,τ)/I⌋]`.
   Minimising `E[C]` alone always says "maintain now". Instead we use renewal-reward theory (Dinkelbach):
   `J(τ) = E[C(τ)] − g*·E[min(T,τ)]`, where `g*` is the optimal long-run cost per cycle of the classic
   **age-replacement** policy fitted on training lifetimes. Each extra cycle of life is worth `g*`.
3. **Fleet optimisation** (`scheduling/optimizer.py`): assign each engine to one period or defer it, with per-period
   capacity, blocked periods and parts lead time, minimising `Σ J_i(τ_p)`. The problem is solved exactly by
   expanding each period into capacity slots, which turns it into a linear assignment solved by the Hungarian
   algorithm (≈2 s for 259 engines). A test verifies optimality against HiGHS branch-and-bound.
4. **Business impact** (`scheduling/savings.py`): backtest against NASA's true failure times, plus a model-based
   expected comparison, for three policies: predictive, fixed-age (A*), and run-to-failure. Policies are compared
   on cost per operating cycle because they run engines for different numbers of cycles.

---

## Running it

### Local (no Docker)
```bash
cd backend
pip install -r requirements-dev.txt          # torch CPU: see comment in requirements.txt
python -m pm_engine.cli download --subsets all
python -m pm_engine.cli validate --subsets all
python -m pm_engine.cli train --subsets FD001   # ~3 min on CPU; 'all' ≈ 20 min
uvicorn app.main:app --port 8000

cd ../frontend
npm install
npm run dev                                   # http://localhost:5173 (proxies /api to :8000)
```
SQLite is used locally unless `DATABASE_URL` is set.

### Docker Compose (PostgreSQL)
```bash
cp .env.example .env
docker compose --profile train run --rm trainer   # download + train all subsets into ./backend/artifacts
docker compose up --build                          # web on http://localhost:8080, API on :8000
docker compose --profile airflow up airflow        # optional: Airflow UI on :8081
```

### Tests
```bash
cd backend && python -m pytest        # 40 tests: metrics, validation, leakage, models, optimizer, API
cd frontend && npm run typecheck && npm test && npm run build
```
The API integration test trains on a small synthetic C-MAPSS-format dataset so CI does not depend on
downloads. It is never used for reported results.

## API (selection)
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness, DB check, trained subsets |
| GET/POST | `/api/datasets`, `/api/datasets/download` | Dataset status / acquisition |
| GET | `/api/datasets/{subset}/quality` | Data-quality report (persisted) |
| POST | `/api/datasets/{subset}/upload` | Validate and store train/test/RUL files |
| POST | `/api/training/{subset}` | Background training job; poll `/api/training/runs/{id}` |
| GET | `/api/models/{subset}` | Metrics, learning curves, residual calibration, config |
| GET | `/api/fleet/{subset}?model=` | Fleet RUL + risk |
| GET | `/api/units/{subset}/{unit}` | Engine detail, failure CDF, SHAP + IG explanations |
| POST | `/api/predict/{subset}` | Predict RUL for raw sensor rows |
| POST | `/api/schedule/{subset}` | Optimised schedule, savings, backtest (persisted) |
| GET | `/api/eda/{subset}`, `/api/explain/{subset}/global` | EDA and global SHAP |

Interactive docs: `http://localhost:8000/docs`.

## Limitations
* Uncertainty comes from validation residuals, not a Bayesian model, and it is conservative near the RUL cap.
* The cost rate `g*` comes from a fixed-age policy, which is an approximation of the predictive policy's own long-run rate.
* The test engines form a single snapshot fleet, so the schedule is a one-shot plan. In production it would be
  re-optimised as new cycles arrive.
* The optional Airflow profile installs the ML stack into the official Airflow image. Dependency pins may need
  adjusting for other Airflow versions.
