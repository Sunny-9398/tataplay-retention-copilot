from features import (
    build_feature_table,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
)

from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


TARGET = "churned"


# --------------------------------------------------
# 2. Read Part A clean datasets
# --------------------------------------------------

subscribers = pd.read_csv(DATA_DIR / "subscribers.csv")
recharges = pd.read_csv(DATA_DIR / "recharges.csv")

print("Subscribers:", len(subscribers))
print("Recharge rows:", len(recharges))

model_data = build_feature_table(subscribers, recharges)

# Ensure numeric columns are numeric
for col in NUMERIC_FEATURES:
    model_data[col] = pd.to_numeric(
        model_data[col], errors="coerce"
    )

model_data[TARGET] = model_data[TARGET].astype(int)

print("\n========== MODELLING TABLE ==========")
print("Rows:", len(model_data))
print("Unique subscribers:", model_data["subscriber_id"].nunique())
print("Missing recency:", model_data["recency_days"].isna().sum())
print("Numeric features:", len(NUMERIC_FEATURES))
print("Categorical features:", len(CATEGORICAL_FEATURES))
print("Churners:", model_data[TARGET].sum())

assert len(model_data) == 2400
assert model_data["subscriber_id"].nunique() == 2400
assert model_data["recency_days"].isna().sum() == 76


# --------------------------------------------------
# 5. Save modelling table
# --------------------------------------------------

model_data.to_csv(
    OUTPUT_DIR / "churn_modelling_table.csv",
    index=False
)


# --------------------------------------------------
# 6. Three-way stratified split
# --------------------------------------------------

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

X = model_data[FEATURES]
y = model_data[TARGET]

# First: hold out test set
X_remaining, X_test, y_remaining, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Second: split remaining rows into train and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_remaining,
    y_remaining,
    test_size=0.25,
    stratify=y_remaining,
    random_state=42
)

print("\n========== DATA SPLIT ==========")

for name, target in [
    ("Train", y_train),
    ("Validation", y_val),
    ("Test", y_test)
]:
    print(
        f"{name}: rows={len(target)}, "
        f"churners={target.sum()}"
    )

# Save split assignments for reproducibility
split_assignments = pd.concat([
    pd.DataFrame({
        "subscriber_id": X_train.index,
        "split": "train"
    }),
    pd.DataFrame({
        "subscriber_id": X_val.index,
        "split": "validation"
    }),
    pd.DataFrame({
        "subscriber_id": X_test.index,
        "split": "test"
    })
], ignore_index=True)

# Use subscriber IDs rather than DataFrame index
split_assignments["subscriber_id"] = (
    model_data.loc[
        split_assignments["subscriber_id"], "subscriber_id"
    ].to_numpy()
)

split_assignments["churned"] = (
    model_data.set_index("subscriber_id")
    .loc[split_assignments["subscriber_id"], TARGET]
    .to_numpy()
)

split_assignments.to_csv(
    OUTPUT_DIR / "split_assignments.csv",
    index=False
)


# --------------------------------------------------
# 7. Leakage experiment
# --------------------------------------------------

LEAKAGE_NUMERIC = ["next_cycle_recharge_inr"]
LEAKAGE_CATEGORICAL = ["closure_request_logged"]

# Keep blanks missing; do not fill next-cycle recharge with zero
model_data["next_cycle_recharge_inr"] = pd.to_numeric(
    model_data["next_cycle_recharge_inr"],
    errors="coerce"
)

def build_pipeline(numeric_cols, categorical_cols):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])


def evaluate_leakage(label, numeric_cols, categorical_cols):

    columns = numeric_cols + categorical_cols

    X_experiment = model_data[columns]

    # Use exactly the same train/validation split
    X_train_exp = X_experiment.loc[X_train.index]
    X_val_exp = X_experiment.loc[X_val.index]

    pipeline = build_pipeline(
        numeric_cols,
        categorical_cols
    )

    pipeline.fit(X_train_exp, y_train)

    predictions = pipeline.predict(X_val_exp)

    accuracy = accuracy_score(y_val, predictions)
    f1 = f1_score(y_val, predictions, pos_label=1)

    print(f"\n{label}")
    print("Accuracy:", round(accuracy, 3))
    print("Churn F1:", round(f1, 3))


# Without leakage
evaluate_leakage(
    "WITHOUT LEAKAGE",
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

# With leakage
evaluate_leakage(
    "WITH LEAKAGE",
    NUMERIC_FEATURES + LEAKAGE_NUMERIC,
    CATEGORICAL_FEATURES + LEAKAGE_CATEGORICAL
)


# --------------------------------------------------
# 8. Preprocessing without data leakage
# --------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, NUMERIC_FEATURES),
    ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
])

# Fit ONLY on training data
X_train_transformed = preprocessor.fit_transform(X_train)

# Transform validation and test without fitting again
X_val_transformed = preprocessor.transform(X_val)
X_test_transformed = preprocessor.transform(X_test)

# Output feature count
feature_names = preprocessor.get_feature_names_out()

print("\n========== PREPROCESSING RESULTS ==========")

print("Output columns:", len(feature_names))

# Learned median age
numeric_imputer = (
    preprocessor.named_transformers_["numeric"]
    .named_steps["imputer"]
)

age_index = NUMERIC_FEATURES.index("age")

print(
    "Learned median age:",
    numeric_imputer.statistics_[age_index]
)

# Learned tenure mean from StandardScaler
numeric_scaler = (
    preprocessor.named_transformers_["numeric"]
    .named_steps["scaler"]
)

tenure_index = NUMERIC_FEATURES.index("tenure_months")

print(
    "Scaler learned tenure mean:",
    round(numeric_scaler.mean_[tenure_index], 2)
)

print(
    "Full dataset tenure mean:",
    round(model_data["tenure_months"].mean(), 2)
)

# Confirm no missing values after transformation
def check_missing(data):
    if hasattr(data, "toarray"):
        data = data.toarray()

    return pd.isna(data).sum()

print(
    "Missing values after train transform:",
    check_missing(X_train_transformed)
)

print(
    "Missing values after validation transform:",
    check_missing(X_val_transformed)
)

print(
    "Missing values after test transform:",
    check_missing(X_test_transformed)
)

assert len(feature_names) == 31
assert check_missing(X_train_transformed) == 0
assert check_missing(X_val_transformed) == 0
assert check_missing(X_test_transformed) == 0


# ============================================================
# STEP 4: BASELINE MODELS AND OVERFITTING ANALYSIS
# ============================================================

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def evaluate_model(name, model, X_train, y_train, X_val, y_val):
    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)

    print(f"\n========== {name} ==========")
    print(f"Training accuracy: {accuracy_score(y_train, train_predictions):.3f}")
    print(f"Validation accuracy: {accuracy_score(y_val, val_predictions):.3f}")
    print(f"Validation precision: {precision_score(y_val, val_predictions, zero_division=0):.3f}")
    print(f"Validation recall: {recall_score(y_val, val_predictions, zero_division=0):.3f}")
    print(f"Validation churn F1: {f1_score(y_val, val_predictions, zero_division=0):.3f}")

    return model


# 1. Majority-class baseline: predict that every subscriber stays
majority_predictions = [0] * len(y_val)

print("\n========== MAJORITY BASELINE ==========")
print(f"Validation accuracy: {accuracy_score(y_val, majority_predictions):.3f}")
print(f"Validation churn F1: {f1_score(y_val, majority_predictions, zero_division=0):.3f}")


# 2. Logistic Regression
lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

lr_model = evaluate_model(
    "LOGISTIC REGRESSION",
    lr_pipeline,
    X_train, y_train, X_val, y_val
)


# 3. Unrestricted Decision Tree
dt_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(random_state=42))
])

dt_model = evaluate_model(
    "UNRESTRICTED DECISION TREE",
    dt_pipeline,
    X_train, y_train, X_val, y_val
)


# 4. Default Random Forest
rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

rf_model = evaluate_model(
    "DEFAULT RANDOM FOREST",
    rf_pipeline,
    X_train, y_train, X_val, y_val
)


# 5. Decision Tree max_depth sweep
print("\n========== DECISION TREE DEPTH SWEEP ==========")
print(f"{'Depth':<10}{'Train Accuracy':<20}{'Validation F1':<20}")

depth_results = []

for depth in range(1, 11):
    depth_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    depth_pipeline.fit(X_train, y_train)

    train_pred = depth_pipeline.predict(X_train)
    val_pred = depth_pipeline.predict(X_val)

    train_acc = accuracy_score(y_train, train_pred)
    val_f1 = f1_score(y_val, val_pred, zero_division=0)

    depth_results.append({
        "depth": depth,
        "train_accuracy": train_acc,
        "validation_f1": val_f1
    })

    print(f"{depth:<10}{train_acc:<20.3f}{val_f1:<20.3f}")

best_depth = max(depth_results, key=lambda x: x["validation_f1"])
print(f"\nBest tree depth: {best_depth['depth']}")
print(f"Best validation F1: {best_depth['validation_f1']:.3f}")


# ============================================================
# STEP 5: CROSS-VALIDATION AND HYPERPARAMETER TUNING
# ============================================================

from sklearn.model_selection import GridSearchCV, StratifiedKFold

# Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# -------------------------
# 1. Logistic Regression Grid
# -------------------------

lr_tuning_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

lr_param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

lr_grid = GridSearchCV(
    estimator=lr_tuning_pipeline,
    param_grid=lr_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

lr_grid.fit(X_train, y_train)

print("\n========== LOGISTIC REGRESSION GRID SEARCH ==========")
print("Parameter combinations:", len(lr_grid.cv_results_["params"]))
print("Total CV fits:", len(lr_grid.cv_results_["params"]) * cv.get_n_splits())
print("Best parameters:", lr_grid.best_params_)
print(f"Best mean CV F1: {lr_grid.best_score_:.3f}")

lr_best_index = lr_grid.best_index_
print(
    f"CV F1 standard deviation: "
    f"{lr_grid.cv_results_['std_test_score'][lr_best_index]:.3f}"
)


# -------------------------
# 2. Random Forest Grid
# -------------------------

rf_tuning_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

rf_param_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

rf_grid = GridSearchCV(
    estimator=rf_tuning_pipeline,
    param_grid=rf_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)

print("\n========== RANDOM FOREST GRID SEARCH ==========")
print("Parameter combinations:", len(rf_grid.cv_results_["params"]))
print("Total CV fits:", len(rf_grid.cv_results_["params"]) * cv.get_n_splits())
print("Best parameters:", rf_grid.best_params_)
print(f"Best mean CV F1: {rf_grid.best_score_:.3f}")

rf_best_index = rf_grid.best_index_
print(
    f"CV F1 standard deviation: "
    f"{rf_grid.cv_results_['std_test_score'][rf_best_index]:.3f}"
)


# ============================================================
# STEP 6: THRESHOLD TUNING USING BUSINESS COST
# ============================================================

import numpy as np
from sklearn.metrics import confusion_matrix

FALSE_NEGATIVE_COST = 1200
FALSE_POSITIVE_COST = 300

thresholds = np.arange(0.10, 0.91, 0.05)


def calculate_business_cost(y_true, predictions):
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    cost = (
        fn * FALSE_NEGATIVE_COST
        + fp * FALSE_POSITIVE_COST
    )

    return cost, tn, fp, fn, tp


def tune_threshold(model, model_name):
    probabilities = model.predict_proba(X_val)[:, 1]

    results = []

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        cost, tn, fp, fn, tp = calculate_business_cost(
            y_val, predictions
        )

        results.append({
            "threshold": round(float(threshold), 2),
            "cost": cost,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp
        })

    best_result = min(results, key=lambda x: x["cost"])

    print(f"\n========== {model_name} THRESHOLD RESULTS ==========")
    print(f"{'Threshold':<15}{'Cost (INR)':<15}{'FP':<10}{'FN':<10}")

    for result in results:
        print(
            f"{result['threshold']:<15.2f}"
            f"{result['cost']:<15}"
            f"{result['fp']:<10}"
            f"{result['fn']:<10}"
        )

    print("\nBest threshold:", best_result["threshold"])
    print("Minimum validation cost: INR", best_result["cost"])

    return best_result


# Use the best estimators from GridSearchCV
best_lr_model = lr_grid.best_estimator_
best_rf_model = rf_grid.best_estimator_

lr_threshold_result = tune_threshold(
    best_lr_model, "LOGISTIC REGRESSION"
)

rf_threshold_result = tune_threshold(
    best_rf_model, "RANDOM FOREST"
)

# Save selected thresholds for the final evaluation
lr_best_threshold = lr_threshold_result["threshold"]
rf_best_threshold = rf_threshold_result["threshold"]


# ============================================================
# STEP 6.2: FINAL TEST SET EVALUATION
# ============================================================

from sklearn.metrics import precision_score, recall_score, f1_score

def evaluate_on_test(model, model_name, threshold):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    cost, tn, fp, fn, tp = calculate_business_cost(
        y_test, predictions
    )

    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    print(f"\n========== {model_name} TEST RESULTS ==========")
    print("Threshold:", threshold)
    print(f"TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1 Score: {f1:.3f}")
    print(f"Total Business Cost: INR {cost:,}")

    return {
        "model": model_name,
        "threshold": threshold,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cost": cost
    }


lr_test_result = evaluate_on_test(
    best_lr_model,
    "LOGISTIC REGRESSION",
    lr_best_threshold
)

rf_test_result = evaluate_on_test(
    best_rf_model,
    "RANDOM FOREST",
    rf_best_threshold
)


# Business policy comparisons
no_action_cost = int(sum(y_test) * FALSE_NEGATIVE_COST)
offer_all_cost = int((len(y_test) - sum(y_test)) * FALSE_POSITIVE_COST)

print("\n========== BUSINESS POLICY COMPARISON ==========")
print(f"No retention action: INR {no_action_cost:,}")
print(f"Offer everyone: INR {offer_all_cost:,}")
print(f"Logistic Regression: INR {lr_test_result['cost']:,}")
print(f"Random Forest: INR {rf_test_result['cost']:,}")


# Select model using VALIDATION cost, not test cost
selected_model = best_rf_model
selected_threshold = rf_best_threshold
selected_model_name = "Random Forest"

print("\nSelected model:", selected_model_name)
print("Selected threshold:", selected_threshold)
print("Selection basis: Lowest validation business cost")


# ============================================================
# STEP 7: MODEL EXPLAINABILITY
# ============================================================

import pandas as pd

# -------------------------
# 1. Random Forest Feature Importance
# -------------------------

rf_preprocessor = best_rf_model.named_steps["preprocessor"]
rf_classifier = best_rf_model.named_steps["model"]

rf_feature_names = rf_preprocessor.get_feature_names_out()
rf_importances = rf_classifier.feature_importances_

importance_df = pd.DataFrame({
    "feature": rf_feature_names,
    "importance": rf_importances
}).sort_values(
    by="importance",
    ascending=False
)

print("\n========== RANDOM FOREST TOP 5 FEATURES ==========")
print(importance_df.head(5).to_string(index=False))


# -------------------------
# 2. Logistic Regression Coefficients
# -------------------------

lr_preprocessor = best_lr_model.named_steps["preprocessor"]
lr_classifier = best_lr_model.named_steps["model"]

lr_feature_names = lr_preprocessor.get_feature_names_out()
lr_coefficients = lr_classifier.coef_[0]

coefficient_df = pd.DataFrame({
    "feature": lr_feature_names,
    "coefficient": lr_coefficients
})

# Display selected numeric features
important_lr_features = [
    "numeric__support_calls_90d",
    "numeric__tenure_months",
    "numeric__n_failed_6m"
]

selected_coefficients = coefficient_df[
    coefficient_df["feature"].isin(important_lr_features)
].copy()

print("\n========== LOGISTIC REGRESSION COEFFICIENTS ==========")
print(selected_coefficients.to_string(index=False))

print("\nBusiness interpretation:")
for _, row in selected_coefficients.iterrows():
    direction = (
        "increases"
        if row["coefficient"] > 0
        else "decreases"
    )

    print(
        f"{row['feature']}: coefficient={row['coefficient']:.3f}; "
        f"{direction} predicted churn tendency."
    )


# ============================================================
# STEP 8: SAVE MODEL AND GENERATE TEST SCORES
# ============================================================

import joblib
import os
import numpy as np

os.makedirs("outputs", exist_ok=True)

# Save model and its selected threshold together
model_artifact = {
    "model": selected_model,
    "threshold": selected_threshold,
    "model_name": selected_model_name
}

model_path = "outputs/churn_model.joblib"

joblib.dump(model_artifact, model_path)

print("\n========== MODEL SAVED ==========")
print("Model path:", model_path)


# Reload the saved model
loaded_artifact = joblib.load(model_path)

loaded_model = loaded_artifact["model"]
loaded_threshold = loaded_artifact["threshold"]

print("Reloaded model:", loaded_artifact["model_name"])
print("Reloaded threshold:", loaded_threshold)


# Verify predictions before and after reloading are identical
original_predictions = (
    selected_model.predict_proba(X_test)[:, 1]
    >= selected_threshold
).astype(int)

reloaded_predictions = (
    loaded_model.predict_proba(X_test)[:, 1]
    >= loaded_threshold
).astype(int)

assert np.array_equal(
    original_predictions,
    reloaded_predictions
), "Predictions differ after reloading!"

print("Prediction verification: PASSED")


# Generate test subscriber scores
churn_probabilities = loaded_model.predict_proba(X_test)[:, 1]

test_scores = pd.DataFrame({
    "subscriber_id": model_data.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": churn_probabilities,
    "churned": y_test.values
})

scores_path = "outputs/test_scores.csv"
test_scores.to_csv(scores_path, index=False)

print("\n========== TEST SCORES GENERATED ==========")
print("File:", scores_path)
print("Rows:", len(test_scores))
print("Columns:", list(test_scores.columns))
print("\nSample records:")
print(test_scores.head().to_string(index=False))

assert len(test_scores) == 480
assert test_scores["subscriber_id"].nunique() == 480
assert test_scores["churn_probability"].between(0, 1).all()
assert test_scores["churned"].isin([0, 1]).all()

print("\nAll output validations: PASSED")
