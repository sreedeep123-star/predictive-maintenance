"""Automated exploratory data analysis.

Produces JSON-serialisable summaries computed from the actual dataset; the
frontend renders them, so no chart is ever hardcoded. Optional PNG export via
matplotlib is provided for offline reports.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pm_engine.data.loader import CMAPSSSubset, add_train_rul
from pm_engine.data.preprocessing import REGIME_COL, CMAPSSPreprocessor
from pm_engine.data.schema import CYCLE_COL, ID_COL, RUL_COL, SENSOR_COLS, SENSOR_DESCRIPTIONS, SETTING_COLS

EXPLANATIONS = {
    "lifecycle": "Distribution of total cycles each training engine ran before failure. A wide "
                 "spread means engines of the same design degrade at very different rates, which "
                 "is why one fixed maintenance interval wastes life on some engines and misses "
                 "failures on others.",
    "rul": "Remaining-useful-life labels. Training RUL is derived as max cycle minus current "
           "cycle (uncapped shown here). Test RUL is the ground truth at each engine's last "
           "observed cycle. Test engines are truncated at random points, so many have plenty of "
           "life left.",
    "sensor_distributions": "Histograms of raw readings for informative sensors. Skew or "
                            "multiple peaks usually come from operating conditions (FD002/FD004) "
                            "or from the drift that develops late in an engine's life.",
    "correlation": "Pearson correlation between sensors and RUL. Sensors strongly correlated "
                   "with RUL (positive or negative) track degradation. Clusters of mutually "
                   "correlated sensors carry overlapping information about the same component "
                   "(e.g. HPC temperatures and pressures).",
    "degradation": "Average normalised sensor value as engines approach failure (x-axis = cycles "
                   "remaining). Curves that stay flat early and bend sharply near failure show "
                   "the classic wear-out pattern and justify capping RUL: early-life readings "
                   "carry little information about how much life is left.",
    "trends": "Raw sensor trajectories for sample engines. Each engine starts at a slightly "
              "different health level (manufacturing variation) and drifts at its own rate.",
    "operating_conditions": "Sensor means per detected operating regime. Large differences "
                            "between regimes mean raw readings mostly reflect flight condition, "
                            "so sensors are normalised per regime before modelling.",
    "outliers": "Readings more than 4 robust standard deviations (MAD-based) from their regime "
                "median. A few outliers are expected from sensor noise. Clusters of them near "
                "end of life are real degradation, not errors, so they are kept and flagged "
                "rather than removed.",
    "missing": "Missing and invalid values found during validation. The official C-MAPSS files "
               "are complete; uploaded data may not be.",
}


def _hist(values: np.ndarray, bins: int = 30) -> list[dict]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return []
    counts, edges = np.histogram(values, bins=bins)
    return [
        {"bin_start": float(edges[i]), "bin_end": float(edges[i + 1]),
         "bin_mid": float((edges[i] + edges[i + 1]) / 2), "count": int(counts[i])}
        for i in range(len(counts))
    ]


def run_eda(data: CMAPSSSubset, pre: CMAPSSPreprocessor, n_sample_units: int = 5, seed: int = 42) -> dict:
    train = add_train_rul(data.train, rul_cap=None)
    features = pre.feature_cols
    norm = pre.transform(train)

    lifetimes = train.groupby(ID_COL)[CYCLE_COL].max()
    lifecycle = {
        "histogram": _hist(lifetimes.to_numpy(), bins=25),
        "stats": {k: float(v) for k, v in lifetimes.describe().items()},
    }

    rul = {
        "train_histogram": _hist(train[RUL_COL].to_numpy(), bins=30),
        "test_histogram": _hist(data.test_rul.to_numpy(), bins=20),
        "test_stats": {k: float(v) for k, v in data.test_rul.describe().items()},
    }

    sensor_dists = {c: _hist(train[c].to_numpy(), bins=30) for c in features}

    corr_cols = features + [RUL_COL]
    corr = norm[features].assign(**{RUL_COL: train.sort_values([ID_COL, CYCLE_COL])[RUL_COL].to_numpy()})
    cm = corr[corr_cols].corr().round(3)
    correlation = {"labels": corr_cols, "matrix": cm.to_numpy().tolist(),
                   "rul_correlation": [{"feature": c, "corr": float(cm.loc[c, RUL_COL])}
                                       for c in sorted(features, key=lambda f: -abs(cm.loc[f, RUL_COL]))]}

    # Degradation: mean normalised value aligned on cycles-to-failure.
    norm_rul = norm.assign(_rul=train.sort_values([ID_COL, CYCLE_COL])[RUL_COL].to_numpy())
    aligned = norm_rul[norm_rul["_rul"] <= 250].groupby("_rul")[features].mean()
    aligned = aligned.sort_index(ascending=False)
    step = max(1, len(aligned) // 125)
    degradation = [
        {"rul": int(r), **{c: float(round(v, 4)) for c, v in row.items()}}
        for r, row in aligned.iloc[::step].iterrows()
    ]

    rng = np.random.default_rng(seed)
    units = sorted(rng.choice(train[ID_COL].unique(), size=min(n_sample_units, train[ID_COL].nunique()),
                              replace=False).tolist())
    trends = {}
    for u in units:
        g = train[train[ID_COL] == u]
        trends[str(u)] = {
            "cycle": g[CYCLE_COL].tolist(),
            **{c: g[c].round(4).tolist() for c in features},
        }

    regimes = pre.assign_regimes(train)
    reg_df = train.assign(**{REGIME_COL: regimes})
    op = []
    for r, g in reg_df.groupby(REGIME_COL):
        op.append({
            "regime": int(r),
            "rows": int(len(g)),
            "settings": {c: float(g[c].mean()) for c in SETTING_COLS},
            "sensor_means": {c: float(g[c].mean()) for c in features},
        })

    outliers = []
    for c in features:
        grp = reg_df.groupby(REGIME_COL)[c]
        med = grp.transform("median")
        mad = grp.transform(lambda s: (s - s.median()).abs().median()) * 1.4826
        z = ((reg_df[c] - med) / mad.replace(0, np.nan)).abs()
        mask = z > 4
        late = (train.loc[mask, RUL_COL] <= 30).sum()
        outliers.append({"feature": c, "count": int(mask.sum()),
                         "fraction": float(mask.mean()),
                         "within_30_cycles_of_failure": int(late)})

    missing = {k: {"missing_by_column": r.missing_by_column,
                   "issues": [i.__dict__ for i in r.issues]} for k, r in data.reports.items()}

    return {
        "subset": data.name,
        "summary": {
            "train_units": int(train[ID_COL].nunique()),
            "test_units": int(data.test[ID_COL].nunique()),
            "train_rows": int(len(train)),
            "test_rows": int(len(data.test)),
            "n_regimes": pre.n_regimes,
            "informative_sensors": features,
            "dropped_sensors": pre.dropped_cols,
        },
        "sensor_descriptions": {c: SENSOR_DESCRIPTIONS[c] for c in SENSOR_COLS},
        "lifecycle": lifecycle,
        "rul": rul,
        "sensor_distributions": sensor_dists,
        "correlation": correlation,
        "degradation": degradation,
        "trends": trends,
        "operating_conditions": op,
        "outliers": outliers,
        "missing": missing,
        "explanations": EXPLANATIONS,
    }


def export_png_report(eda: dict, out_dir: Path) -> list[Path]:
    """Optional static report for offline review (uses only the computed EDA data)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, ax = plt.subplots(figsize=(7, 4))
    h = eda["lifecycle"]["histogram"]
    ax.bar([b["bin_mid"] for b in h], [b["count"] for b in h],
           width=(h[0]["bin_end"] - h[0]["bin_start"]) * 0.9)
    ax.set(title=f"{eda['subset']} engine lifetimes", xlabel="cycles to failure", ylabel="engines")
    p = out_dir / "lifecycle.png"
    fig.tight_layout()
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(8, 7))
    m = np.array(eda["correlation"]["matrix"])
    im = ax.imshow(m, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = eda["correlation"]["labels"]
    ax.set_xticks(range(len(labels)), labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels)
    fig.colorbar(im)
    ax.set_title("Sensor / RUL correlation")
    p = out_dir / "correlation.png"
    fig.tight_layout()
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(8, 4))
    deg = pd.DataFrame(eda["degradation"])
    for c in eda["summary"]["informative_sensors"]:
        ax.plot(deg["rul"], deg[c], label=c, lw=1)
    ax.invert_xaxis()
    ax.set(title="Mean normalised sensor vs cycles to failure", xlabel="RUL", ylabel="z-score")
    ax.legend(fontsize=6, ncol=4)
    p = out_dir / "degradation.png"
    fig.tight_layout()
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)
    return paths
