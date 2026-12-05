
import os
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ------------------------------------------------
# STEP 1: LOAD CLEAN SUBSCRIBER DATA
# ------------------------------------------------

subscribers = pd.read_csv("data/clean/subscribers.csv")

print("Subscribers loaded:", len(subscribers))

FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

# Check required columns
print("\nClustering features:")
print(subscribers[FEATURES].head())

# Check missing values
print("\nMissing values:")
print(subscribers[FEATURES].isnull().sum())

assert len(subscribers) == 2400
assert subscribers[FEATURES].isnull().sum().sum() == 0

# ------------------------------------------------
# STEP 2: STANDARDIZE FEATURES
# ------------------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(subscribers[FEATURES])

print("\nStandardization completed.")
print("Scaled data shape:", X_scaled.shape)

# ------------------------------------------------
# STEP 3: TEST K VALUES FROM 2 TO 8
# ------------------------------------------------

results = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "k": k,
        "inertia": inertia,
        "silhouette_score": silhouette
    })

    print(
        f"K={k} | "
        f"Inertia={inertia:.2f} | "
        f"Silhouette={silhouette:.3f}"
    )

# ------------------------------------------------
# STEP 4: DISPLAY AND SAVE RESULTS
# ------------------------------------------------

metrics_df = pd.DataFrame(results)

print("\n========== K-MEANS COMPARISON ==========")
print(metrics_df.to_string(index=False))

os.makedirs("outputs", exist_ok=True)

metrics_df.to_csv(
    "outputs/kmeans_metrics.csv",
    index=False
)

print("\nMetrics saved to outputs/kmeans_metrics.csv")


# ------------------------------------------------
# STEP 5: FIT FINAL K-MEANS MODEL (K=4)
# ------------------------------------------------

FINAL_K = 4

kmeans = KMeans(
    n_clusters=FINAL_K,
    n_init=10,
    random_state=42
)

subscribers["segment_id"] = kmeans.fit_predict(X_scaled)

# ------------------------------------------------
# STEP 6: PROFILE EACH SEGMENT
# ------------------------------------------------

segment_profile = subscribers.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

segment_profile["churn_rate"] *= 100

print("\n========== SEGMENT PROFILES ==========")
print(
    segment_profile.round(2).to_string(index=False)
)

# ------------------------------------------------
# STEP 7: IDENTIFY PREMIUM AND AT-RISK SEGMENTS
# ------------------------------------------------

premium_segment = segment_profile.loc[
    segment_profile["mean_monthly_recharge"].idxmax(),
    "segment_id"
]

at_risk_segment = segment_profile.loc[
    segment_profile["churn_rate"].idxmax(),
    "segment_id"
]

print("\nPremium segment ID:", premium_segment)
print("At-Risk segment ID:", at_risk_segment)

# ------------------------------------------------
# STEP 8: ASSIGN A NEW SUBSCRIBER BY HAND
# ------------------------------------------------

new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

# Use the SAME fitted scaler
new_subscriber_scaled = scaler.transform(
    new_subscriber[FEATURES]
)

# Calculate Euclidean distance to every centroid
distances = (
    (
        kmeans.cluster_centers_ - new_subscriber_scaled
    ) ** 2
).sum(axis=1) ** 0.5

print("\n========== NEW SUBSCRIBER DISTANCES ==========")

for segment_id, distance in enumerate(distances):
    print(f"Segment {segment_id}: distance = {distance:.4f}")

nearest_segment = int(distances.argmin())

# Verify against sklearn prediction
predicted_segment = int(
    kmeans.predict(new_subscriber_scaled)[0]
)

print("\nNearest centroid segment:", nearest_segment)
print("KMeans predict segment:", predicted_segment)

assert nearest_segment == predicted_segment

print("Manual assignment verification: PASSED")

# ------------------------------------------------
# STEP 9: ASSIGN BUSINESS-FRIENDLY SEGMENT NAMES
# ------------------------------------------------
segment_names = {
    0: "Budget Light Viewers",
    1: "Established Regular Viewers",
    2: "Premium Viewers",
    3: "At-Risk New Subscribers"
}

subscribers["segment_name"] = subscribers["segment_id"].map(segment_names)

# ------------------------------------------------
# STEP 10: SAVE SEGMENT ASSIGNMENTS
# ------------------------------------------------
segments_output = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
]

segments_output.to_csv("outputs/segments.csv", index=False)

print("\n========== SEGMENT OUTPUT VALIDATION ==========")
print("Total records:", len(segments_output))
print("Unique subscribers:", segments_output["subscriber_id"].nunique())
print("Missing segment names:", segments_output["segment_name"].isna().sum())
print("\nSegment distribution:")
print(segments_output["segment_name"].value_counts())

assert len(segments_output) == 2400
assert segments_output["subscriber_id"].nunique() == 2400
assert segments_output["segment_name"].isna().sum() == 0

print("\nsegments.csv saved successfully!")