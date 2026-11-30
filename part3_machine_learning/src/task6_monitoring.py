"""Tasks 6.4 / 6.5: model monitoring and PASS / ALERT reporting.

Checks, per monitoring batch:
* Feature distribution drift - Population Stability Index (PSI) and a KS test against the training data.
* Prediction error drift   - MAE of the champion regressor against its validation-time MAE.

Three batches are evaluated: the real hold-out year (expected PASS) and two simulated production
problems - covariate drift (warmer, snowier regime) and concept drift (traffic level drops 25 %).
Outputs: reports/monitoring_report.json, outputs/monitoring_dashboard.html and a drift chart.
Run from part3_machine_learning:  python -m src.task6_monitoring
"""
import json
import logging
from datetime import datetime, timezone

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .data_prep import FEATURE_COLUMNS, add_features, prepare_datasets
from .inference import load_champions, load_model_card
from .logging_config import setup_logging
from .metrics import regression_metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

MONITORED_FEATURES = ["temp_c", "rain_1h", "snow_1h", "clouds_all", "weather_severity", "hour", "is_weekend", "is_holiday"]
PSI_ALERT = 0.25          # conventional "significant shift" level
PSI_WATCH = 0.10
MIN_ALERT_FEATURES = 2    # one drifting feature is a watch item; two or more indicate a regime change
MAE_RATIO_ALERT = 1.25    # alert when MAE is 25 % worse than at validation time


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index; categorical-style bins for discrete columns, quantile bins otherwise."""
    eps = 1e-4
    if reference.nunique() <= 12:
        categories = sorted(set(reference.unique()) | set(current.unique()))
        r = reference.value_counts(normalize=True).reindex(categories, fill_value=0).values
        c = current.value_counts(normalize=True).reindex(categories, fill_value=0).values
    else:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(reference, edges)[0] / len(reference)
        c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in MONITORED_FEATURES:
        value = psi(reference[col], current[col])
        ks = stats.ks_2samp(reference[col], current[col])
        status = "ALERT" if value >= PSI_ALERT else "WATCH" if value >= PSI_WATCH else "OK"
        rows.append({"feature": col, "psi": round(value, 4), "ks_statistic": round(float(ks.statistic), 4),
                     "ks_pvalue": float(ks.pvalue), "status": status})
    return pd.DataFrame(rows)


def evaluate_batch(name: str, description: str, batch: pd.DataFrame, reference: pd.DataFrame, model,
                   reference_mae: float) -> dict:
    drift = feature_drift(reference, batch)
    pred = model.predict(batch[FEATURE_COLUMNS])
    m = regression_metrics(batch["traffic_volume"], pred)
    ratio = m["mae"] / reference_mae
    bias = float(np.mean(pred - batch["traffic_volume"]))
    n_alert_features = int((drift["status"] == "ALERT").sum())
    reasons, notes = [], []
    if n_alert_features >= MIN_ALERT_FEATURES:
        reasons.append("feature drift: " + ", ".join(drift.loc[drift["status"] == "ALERT", "feature"]))
    elif n_alert_features:
        notes.append("single-feature drift (watch only): " + ", ".join(drift.loc[drift["status"] == "ALERT", "feature"]))
    if ratio >= MAE_RATIO_ALERT:
        reasons.append(f"prediction error drift: MAE {m['mae']:.0f} is {ratio:.2f}x the reference MAE {reference_mae:.0f}")
    status = "ALERT / Requires investigation" if reasons else "PASS / Normal"
    if reasons:
        logger.warning("Monitoring ALERT for batch '%s': %s", name, "; ".join(reasons))
    else:
        logger.info("Monitoring PASS for batch '%s' (MAE ratio %.2f, max PSI %.3f)", name, ratio, drift["psi"].max())
    for note in notes:
        logger.warning("Monitoring watch item for batch '%s': %s", name, note)
    return {"batch": name, "description": description, "rows": int(len(batch)), "status": status, "reasons": reasons,
            "notes": notes,
            "mae": round(m["mae"], 1), "mae_ratio_vs_reference": round(ratio, 3), "mean_error_bias": round(bias, 1),
            "r2": round(m["r2"], 4), "max_psi": float(drift["psi"].max()),
            "feature_drift": drift.to_dict(orient="records")}


def simulate_covariate_drift(test: pd.DataFrame) -> pd.DataFrame:
    """Warmer regime and 35 % of hours turned into snow: inputs move, the volume pattern is untouched."""
    rng = np.random.RandomState(config.RANDOM_STATE)
    raw = test[["date_time", "temp", "rain_1h", "snow_1h", "clouds_all", "weather_main", "is_holiday",
                "weather_severity", "traffic_volume"]].copy()
    raw["temp"] += 10
    snow = rng.rand(len(raw)) < 0.35
    raw.loc[snow, "weather_main"] = "Snow"
    raw.loc[snow, "weather_severity"] = config.WEATHER_SEVERITY["Snow"]
    raw.loc[snow, "snow_1h"] = 0.3
    return add_features(raw)


def simulate_concept_drift(test: pd.DataFrame) -> pd.DataFrame:
    """Same inputs, but actual traffic is 25 % lower (e.g. remote-work shift or road works)."""
    out = test.copy()
    out["traffic_volume"] = out["traffic_volume"] * 0.75
    return out


def main() -> None:
    setup_logging("task6_monitoring")
    config.ensure_dirs()
    data = prepare_datasets()
    train, test = data["train"], data["test"]
    regressor, _ = load_champions()
    reference_mae = load_model_card()["regressor"]["val_mae"]

    batches = [
        ("holdout_year", "Real hold-out year (Oct 2017 - Sep 2018), no manipulation", test),
        ("covariate_drift", "Simulated: +10 C temperatures and 35% of hours snowing", simulate_covariate_drift(test)),
        ("concept_drift", "Simulated: same inputs, actual traffic 25% lower", simulate_concept_drift(test)),
    ]
    results = [evaluate_batch(n, d, b, train, regressor, reference_mae) for n, d, b in batches]
    # The real hold-out batch drives the live status; the simulated batches prove the alerting works.
    overall = results[0]["status"]
    drills_ok = all(r["status"].startswith("ALERT") for r in results[1:])
    logger.info("Alert drills detected as expected: %s", drills_ok)
    report = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "model": f"{config.REGISTERED_REGRESSOR} v{load_model_card()['regressor']['version']}",
              "reference_mae": reference_mae,
              "thresholds": {"psi_alert": PSI_ALERT, "psi_watch": PSI_WATCH, "mae_ratio_alert": MAE_RATIO_ALERT},
              "overall_status": overall, "alert_drills_detected": drills_ok, "batches": results}
    (config.REPORTS_DIR / "monitoring_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    psi_table = pd.DataFrame({r["batch"]: [d["psi"] for d in r["feature_drift"]] for r in results},
                             index=MONITORED_FEATURES)
    psi_table.to_csv(config.TABLES_DIR / "task6_feature_psi.csv")
    ax = psi_table.plot.bar(figsize=(10, 4.5))
    ax.axhline(PSI_ALERT, color="red", linestyle="--", label="alert (0.25)")
    ax.axhline(PSI_WATCH, color="orange", linestyle=":", label="watch (0.10)")
    ax.set(title="Feature drift (PSI) per monitoring batch", ylabel="PSI")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "task6_drift_psi.png", dpi=130)
    plt.close()
    for r in results:
        logger.info("%-16s -> %s", r["batch"], r["status"])
    logger.info("Overall status: %s. Dashboard: %s", overall, config.OUTPUTS_DIR / "monitoring_dashboard.html")
    from .results_dashboard import main as build_results_dashboard
    build_results_dashboard()


if __name__ == "__main__":
    main()
