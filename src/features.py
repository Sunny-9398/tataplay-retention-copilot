import numpy as np
import pandas as pd

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")
WINDOW_START = (
    SNAPSHOT_DATE - pd.DateOffset(months=6) + pd.Timedelta(days=1)
)

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_feature_table(subscribers, recharges):
    """Build the same subscriber features used by Part B."""

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )
    recharges["status"] = (
        recharges["status"].astype(str).str.strip().str.lower()
    )

    recharges_6m = recharges[
        (recharges["recharge_date"] >= WINDOW_START)
        & (recharges["recharge_date"] <= SNAPSHOT_DATE)
    ].copy()

    successful = recharges_6m[
        recharges_6m["status"] == "success"
    ]
    failed = recharges_6m[
        recharges_6m["status"] == "failed"
    ]

    success_count = (
        successful.groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    failed_count = (
        failed.groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    last_success = (
        successful.groupby("subscriber_id")["recharge_date"]
        .max()
        .rename("last_success_date")
    )

    recharge_features = pd.concat(
        [success_count, failed_count, last_success],
        axis=1,
    )

    recharge_features["n_success_6m"] = (
        recharge_features["n_success_6m"].fillna(0)
    )
    recharge_features["n_failed_6m"] = (
        recharge_features["n_failed_6m"].fillna(0)
    )

    recharge_features["recency_days"] = (
        SNAPSHOT_DATE - recharge_features["last_success_date"]
    ).dt.days

    recharge_features = recharge_features.drop(
        columns=["last_success_date"]
    )

    model_data = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left",
    )

    model_data[["n_success_6m", "n_failed_6m"]] = (
        model_data[["n_success_6m", "n_failed_6m"]].fillna(0)
    )

    model_data["recency_days"] = pd.to_numeric(
        model_data["recency_days"], errors="coerce"
    )

    # SQLite NULL values must be treated as missing values,
    # not as a separate categorical value.
    model_data = model_data.replace({None: np.nan})

    return model_data