
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ------------------------------------------------
# STEP 1: LOAD CLEAN SUBSCRIBER DATA
# ------------------------------------------------
subscribers = pd.read_csv("data/clean/subscribers.csv")

print("Total subscribers:", len(subscribers))
print("\nAvailable columns:")
print(subscribers.columns.tolist())

# ------------------------------------------------
# STEP 2: CORRELATION MATRIX
# ------------------------------------------------
correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = subscribers[correlation_features].corr()

print("\n========== CORRELATION MATRIX ==========")
print(correlation_matrix.round(3))

print("\n========== PAIRS WITH ABSOLUTE CORRELATION > 0.9 ==========")

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):
        feature_1 = correlation_features[i]
        feature_2 = correlation_features[j]
        correlation = correlation_matrix.loc[feature_1, feature_2]

        if abs(correlation) > 0.9:
            print(f"{feature_1} <-> {feature_2}: {correlation:.3f}")

# ------------------------------------------------
# STEP 3: PREPARE SPEND PREDICTION DATASET
# ------------------------------------------------
features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

# Use only subscribers who did not churn
active_subscribers = subscribers[
    subscribers["churned"] == 0
].copy()

# Select model features and target
model_data = active_subscribers[features + [target]].dropna()

X = model_data[features]
y = model_data[target]

print("\n========== SPEND MODEL DATASET ==========")
print("Active subscribers:", len(active_subscribers))
print("Rows used for modelling:", len(model_data))
print("Feature count:", len(features))
print("Missing values:", model_data.isna().sum().sum())

# ------------------------------------------------
# STEP 4: TRAIN-TEST SPLIT
# ------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n========== TRAIN-TEST SPLIT ==========")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

assert len(X_train) == 1508
assert len(X_test) == 378

print("\nDataset preparation completed successfully.")


from sklearn.model_selection import cross_val_score

# ------------------------------------------------
# STEP 5: DEFINE ALPHA VALUES
# ------------------------------------------------
alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

# ------------------------------------------------
# STEP 6: LINEAR REGRESSION
# ------------------------------------------------
linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_cv_scores = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)

linear_pipeline.fit(X_train, y_train)
linear_predictions = linear_pipeline.predict(X_test)

# ------------------------------------------------
# STEP 7: RIDGE REGRESSION WITH GRID SEARCH
# ------------------------------------------------
ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_grid = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid={"model__alpha": alphas},
    cv=5,
    scoring="r2",
    n_jobs=-1
)

ridge_grid.fit(X_train, y_train)

best_ridge = ridge_grid.best_estimator_
ridge_predictions = best_ridge.predict(X_test)

# ------------------------------------------------
# STEP 8: LASSO REGRESSION WITH GRID SEARCH
# ------------------------------------------------
lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_grid = GridSearchCV(
    estimator=lasso_pipeline,
    param_grid={"model__alpha": alphas},
    cv=5,
    scoring="r2",
    n_jobs=-1
)

lasso_grid.fit(X_train, y_train)

best_lasso = lasso_grid.best_estimator_
lasso_predictions = best_lasso.predict(X_test)

# ------------------------------------------------
# STEP 9: EVALUATE ALL THREE MODELS
# ------------------------------------------------
def evaluate_model(name, y_true, predictions, cv_r2, best_alpha=None):
    results = {
        "Model": name,
        "Best Alpha": best_alpha if best_alpha is not None else "N/A",
        "CV R2": cv_r2,
        "Test R2": r2_score(y_true, predictions),
        "Test MAE": mean_absolute_error(y_true, predictions),
        "Test RMSE": np.sqrt(mean_squared_error(y_true, predictions))
    }
    return results


model_results = []

model_results.append(
    evaluate_model(
        "Linear Regression",
        y_test,
        linear_predictions,
        linear_cv_scores.mean()
    )
)

model_results.append(
    evaluate_model(
        "Ridge",
        y_test,
        ridge_predictions,
        ridge_grid.best_score_,
        ridge_grid.best_params_["model__alpha"]
    )
)

model_results.append(
    evaluate_model(
        "Lasso",
        y_test,
        lasso_predictions,
        lasso_grid.best_score_,
        lasso_grid.best_params_["model__alpha"]
    )
)

results_df = pd.DataFrame(model_results)

print("\n========== REGRESSION MODEL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

# ------------------------------------------------
# STEP 10: LASSO FEATURE SELECTION
# ------------------------------------------------
lasso_coefficients = pd.DataFrame({
    "feature": features,
    "coefficient": best_lasso.named_steps["model"].coef_
})

print("\n========== LASSO COEFFICIENTS ==========")
print(lasso_coefficients.to_string(index=False))

zero_features = lasso_coefficients.loc[
    lasso_coefficients["coefficient"] == 0,
    "feature"
].tolist()

print("\nFeatures with exactly zero Lasso coefficients:")
print(zero_features)

print("\nBest Ridge alpha:", ridge_grid.best_params_["model__alpha"])
print("Best Lasso alpha:", lasso_grid.best_params_["model__alpha"])

print("\nRegression modelling completed.")


# ------------------------------------------------
# STEP 11: COEFFICIENT STABILITY EXPERIMENT
# ------------------------------------------------

linear_coefficients = []
ridge_coefficients = []

feature_index = features.index("hours_watched_per_week")

for k in range(5):

    # Random 80% subsample of training data
    X_sample = X_train.sample(frac=0.8, random_state=k)
    y_sample = y_train.loc[X_sample.index]

    # Linear Regression pipeline
    linear_stability_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_stability_pipeline.fit(X_sample, y_sample)

    linear_coefficient = (
        linear_stability_pipeline
        .named_steps["model"]
        .coef_[feature_index]
    )

    linear_coefficients.append(linear_coefficient)

    # Ridge Regression pipeline with alpha=30
    ridge_stability_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_stability_pipeline.fit(X_sample, y_sample)

    ridge_coefficient = (
        ridge_stability_pipeline
        .named_steps["model"]
        .coef_[feature_index]
    )

    ridge_coefficients.append(ridge_coefficient)

# ------------------------------------------------
# STEP 12: CALCULATE POPULATION STANDARD DEVIATION
# ------------------------------------------------

linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\n========== COEFFICIENT STABILITY ==========")

print("Linear Regression coefficients:")
print(np.round(linear_coefficients, 4))

print("\nRidge Regression coefficients:")
print(np.round(ridge_coefficients, 4))

print("\nPopulation standard deviation (ddof=0):")
print(f"Linear Regression: {linear_std:.4f}")
print(f"Ridge Regression:  {ridge_std:.4f}")

print("\nStability improvement:")
print(f"Ridge coefficient variation is {linear_std / ridge_std:.2f} times smaller.")

assert ridge_std < linear_std

print("\nStability experiment validation: PASSED")


# ------------------------------------------------
# STEP 13: LOAD PART B AND PART C OUTPUTS
# ------------------------------------------------

test_scores = pd.read_csv("outputs/test_scores.csv")
segments = pd.read_csv("outputs/segments.csv")

# Keep only the required subscriber information
subscriber_features = subscribers[
    ["subscriber_id"] + features + ["churned"]
]

# Merge Part B test subscribers with their original features
priority_data = test_scores[
    ["subscriber_id", "churn_probability"]
].merge(
    subscriber_features,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Add Part C segment information
priority_data = priority_data.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

print("\n========== PRIORITY DATA VALIDATION ==========")
print("Test subscribers:", len(priority_data))
print("Missing values:\n", priority_data.isna().sum())

assert len(priority_data) == 480
assert priority_data["subscriber_id"].nunique() == 480
assert priority_data[features].isna().sum().sum() == 0
assert priority_data["segment_name"].isna().sum() == 0

# ------------------------------------------------
# STEP 14: PREDICT NEXT-CYCLE RECHARGE
# ------------------------------------------------

# Use the best Ridge model trained on non-churned subscribers.
# Predict for all 480 test subscribers, including actual churners.
priority_data["predicted_next_recharge_inr"] = best_ridge.predict(
    priority_data[features]
)

# ------------------------------------------------
# STEP 15: CALCULATE REVENUE AT RISK
# ------------------------------------------------

priority_data["revenue_at_risk_inr"] = (
    priority_data["churn_probability"]
    * priority_data["predicted_next_recharge_inr"]
)

# ------------------------------------------------
# STEP 16: SELECT TOP 15 PRIORITY SUBSCRIBERS
# ------------------------------------------------

retention_priority = priority_data.sort_values(
    by="revenue_at_risk_inr",
    ascending=False
).head(15)

# Required output columns and order
retention_priority = retention_priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# ------------------------------------------------
# STEP 17: SAVE PRIORITY LIST
# ------------------------------------------------

retention_priority.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

# ------------------------------------------------
# STEP 18: FINAL VALIDATION AND SUMMARY
# ------------------------------------------------

total_revenue_at_risk = retention_priority[
    "revenue_at_risk_inr"
].sum()

actual_churners = int(
    retention_priority["churned"].sum()
)

print("\n========== TOP 15 RETENTION PRIORITIES ==========")
print(retention_priority.round(2).to_string(index=False))

print("\n========== REVENUE AT RISK SUMMARY ==========")
print(f"Top 15 revenue at risk: ₹{total_revenue_at_risk:,.2f}")
print(f"Subscribers who actually churned: {actual_churners}/15")

assert len(retention_priority) == 15
assert retention_priority["subscriber_id"].nunique() == 15
assert actual_churners >= 9

print("\nRetention priority validation: PASSED")
print("outputs/retention_priority.csv saved successfully!")
