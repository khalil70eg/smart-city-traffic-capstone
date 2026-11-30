"""Task 3: LSTM for next-hour traffic volume + SHAP explainability.

The LSTM sees the previous 24 hourly observations (volume, calendar, weather) plus the known
calendar/weather covariates of the hour being predicted. LSTMs are awkward to explain directly,
so SHAP is applied to a comparable gradient-boosted tree model trained on the *same problem and
information* (lagged volumes summarising the 24 h window + the same target-hour covariates).
Run from part3_machine_learning:  python -m src.task3_deep_learning
"""
import logging
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from sklearn.ensemble import GradientBoostingRegressor  # noqa: E402

from . import config  # noqa: E402
from .data_prep import add_features, chronological_split, load_clean_data  # noqa: E402
from .logging_config import setup_logging  # noqa: E402
from .metrics import regression_metrics  # noqa: E402
from .tracking import init_tracking  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

SEQ_LEN = 24
EPOCHS = 40
BATCH_SIZE = 128
COVARIATES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday",
              "temp_c", "rain_1h", "snow_1h", "clouds_all", "weather_severity"]
LAGS = [1, 2, 3, 6, 12, 24]


def build_windows(df: pd.DataFrame):
    """Return the indices of rows that end a window of SEQ_LEN contiguous hours followed by a target hour."""
    t = df["date_time"].values
    span = t[SEQ_LEN:] - t[:-SEQ_LEN]
    start = np.where(span == np.timedelta64(SEQ_LEN, "h"))[0]
    dropped = len(df) - SEQ_LEN - len(start)
    logger.warning("%d of %d candidate windows dropped because of gaps in the hourly series", dropped, len(df) - SEQ_LEN)
    return start


def scale_frame(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    """Scale numeric columns with training-period statistics only."""
    out = df[COVARIATES + ["traffic_volume"]].astype("float64").copy()
    out["rain_1h"] = np.log1p(out["rain_1h"])
    out["snow_1h"] = np.log1p(out["snow_1h"] * 100)
    out["clouds_all"] = out["clouds_all"] / 100.0
    out["weather_severity"] = out["weather_severity"] / 5.0
    for col in ("temp_c", "traffic_volume", "rain_1h", "snow_1h"):
        mean, std = out.loc[train_mask, col].mean(), out.loc[train_mask, col].std() or 1.0
        out[col] = (out[col] - mean) / std
    out.attrs["vol_mean"] = df.loc[train_mask, "traffic_volume"].mean()
    out.attrs["vol_std"] = df.loc[train_mask, "traffic_volume"].std()
    return out


def make_arrays(scaled: pd.DataFrame, start: np.ndarray):
    seq_cols = ["traffic_volume"] + COVARIATES
    values, cov = scaled[seq_cols].values.astype("float32"), scaled[COVARIATES].values.astype("float32")
    idx = start[:, None] + np.arange(SEQ_LEN)[None, :]
    X_seq = values[idx]
    X_cov = cov[start + SEQ_LEN]
    y = scaled["traffic_volume"].values.astype("float32")[start + SEQ_LEN]
    return X_seq, X_cov, y


def build_lstm(n_seq_features: int, n_cov: int):
    from tensorflow import keras
    seq_in = keras.Input(shape=(SEQ_LEN, n_seq_features), name="history")
    cov_in = keras.Input(shape=(n_cov,), name="target_hour_covariates")
    h = keras.layers.LSTM(64)(seq_in)
    c = keras.layers.Dense(16, activation="relu")(cov_in)
    z = keras.layers.Dense(32, activation="relu")(keras.layers.Concatenate()([h, c]))
    out = keras.layers.Dense(1)(z)
    model = keras.Model([seq_in, cov_in], out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return model


def tabular_frame(df: pd.DataFrame, start: np.ndarray) -> pd.DataFrame:
    """Same information as the LSTM, flattened: lagged volumes + target-hour covariates."""
    vol = df["traffic_volume"].values.astype("float64")
    target = start + SEQ_LEN
    data = {f"volume_lag_{lag}h": vol[target - lag] for lag in LAGS}
    data["volume_mean_prev_24h"] = np.stack([vol[start + k] for k in range(SEQ_LEN)]).mean(axis=0)
    for col in COVARIATES:
        data[col] = df[col].values[target]
    return pd.DataFrame(data)


def main() -> None:
    setup_logging("task3_deep_learning")
    config.ensure_dirs()
    from tensorflow import keras
    keras.utils.set_random_seed(config.RANDOM_STATE)

    df = add_features(load_clean_data())
    _, test_rows = chronological_split(df)
    test_start_time = test_rows["date_time"].min()
    train_mask = df["date_time"] < test_start_time

    start = build_windows(df)
    target_time = df["date_time"].values[start + SEQ_LEN]
    is_test = target_time >= np.datetime64(test_start_time)
    train_idx = np.where(~is_test)[0]
    n_val = int(0.1 * len(train_idx))
    fit_idx, val_idx, test_idx = train_idx[:-n_val], train_idx[-n_val:], np.where(is_test)[0]
    logger.info("Windows: train %d, validation %d, test %d", len(fit_idx), len(val_idx), len(test_idx))

    scaled = scale_frame(df, train_mask)
    vol_mean, vol_std = scaled.attrs["vol_mean"], scaled.attrs["vol_std"]
    X_seq, X_cov, y = make_arrays(scaled, start)

    model = build_lstm(X_seq.shape[2], X_cov.shape[1])
    callbacks = [keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss")]
    history = model.fit([X_seq[fit_idx], X_cov[fit_idx]], y[fit_idx],
                        validation_data=([X_seq[val_idx], X_cov[val_idx]], y[val_idx]),
                        epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks, verbose=0)
    logger.info("LSTM trained for %d epochs (best val_loss=%.4f)", len(history.history["loss"]),
                min(history.history["val_loss"]))
    model.save(config.MODELS_DIR / "task3_lstm.keras")
    logger.info("Saved LSTM to %s", config.MODELS_DIR / "task3_lstm.keras")

    y_true = df["traffic_volume"].values[start[test_idx] + SEQ_LEN]
    lstm_pred = model.predict([X_seq[test_idx], X_cov[test_idx]], verbose=0).ravel() * vol_std + vol_mean

    tab = tabular_frame(df, start)
    gbr = GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.8,
                                    random_state=config.RANDOM_STATE)
    fit_all = np.r_[fit_idx, val_idx]
    gbr.fit(tab.iloc[fit_all], df["traffic_volume"].values[start[fit_all] + SEQ_LEN])
    gbr_pred = gbr.predict(tab.iloc[test_idx])

    results = {
        "LSTM (24h window)": lstm_pred,
        "Gradient Boosting on lags (SHAP model)": gbr_pred,
        "Naive: previous hour": tab["volume_lag_1h"].values[test_idx],
        "Naive: same hour yesterday": tab["volume_lag_24h"].values[test_idx],
    }
    rows = [{"model": name, **regression_metrics(y_true, pred)} for name, pred in results.items()]
    table = pd.DataFrame(rows)
    table.to_csv(config.TABLES_DIR / "task3_sequence_model_metrics.csv", index=False)
    logger.info("Next-hour prediction on test windows:\n%s", table.round(3).to_string(index=False))

    # MLflow tracking for the deep model
    init_tracking("task3-lstm")
    with mlflow.start_run(run_name="lstm_24h"):
        mlflow.log_params({"seq_len": SEQ_LEN, "lstm_units": 64, "batch_size": BATCH_SIZE,
                           "epochs_run": len(history.history["loss"]), "optimizer": "adam", "lr": 1e-3})
        mlflow.log_metrics({k: v for k, v in rows[0].items() if k != "model"})
        mlflow.log_artifact(str(config.MODELS_DIR / "task3_lstm.keras"))
        mlflow.set_tags({"task": "3", "target": "next_hour_traffic_volume"})

    # Plots: training curve and a week of predictions
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="validation")
    axes[0].set(title="LSTM training curve (MSE, scaled)", xlabel="epoch")
    axes[0].legend()
    n = min(24 * 7, len(test_idx))
    times = df["date_time"].values[start[test_idx] + SEQ_LEN][:n]
    axes[1].plot(times, y_true[:n], color="black", label="Actual")
    axes[1].plot(times, lstm_pred[:n], label="LSTM", alpha=0.85)
    axes[1].set(title="Next-hour prediction (first test window block)", ylabel="vehicles / hour")
    axes[1].legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "task3_lstm_training_and_predictions.png", dpi=130)
    plt.close(fig)

    # SHAP on the comparable tree model
    sample = tab.iloc[test_idx].sample(n=min(1500, len(test_idx)), random_state=config.RANDOM_STATE)
    explainer = shap.TreeExplainer(gbr)
    shap_values = explainer.shap_values(sample)
    importance = (pd.DataFrame({"feature": sample.columns, "mean_abs_shap": np.abs(shap_values).mean(axis=0)})
                  .sort_values("mean_abs_shap", ascending=False))
    importance.to_csv(config.TABLES_DIR / "task3_shap_importance.csv", index=False)
    logger.info("Top SHAP features:\n%s", importance.head(10).round(1).to_string(index=False))

    shap.summary_plot(shap_values, sample, show=False, max_display=15)
    plt.title("SHAP summary: drivers of next-hour traffic volume")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "task3_shap_summary.png", dpi=130, bbox_inches="tight")
    plt.close()
    shap.summary_plot(shap_values, sample, plot_type="bar", show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "task3_shap_bar.png", dpi=130, bbox_inches="tight")
    plt.close()

    # One local explanation: the busiest sampled hour
    peak = int(np.argmax(gbr.predict(sample)))
    local = pd.DataFrame({"feature": sample.columns, "value": sample.iloc[peak].values,
                          "shap": shap_values[peak]}).sort_values("shap", key=np.abs, ascending=False)
    local.head(10).to_csv(config.TABLES_DIR / "task3_shap_local_example.csv", index=False)
    logger.info("Local explanation (highest-volume sampled hour, base value %.0f):\n%s",
                float(np.ravel(explainer.expected_value)[0]), local.head(6).round(2).to_string(index=False))
    logger.info("Task 3 complete")


if __name__ == "__main__":
    main()
