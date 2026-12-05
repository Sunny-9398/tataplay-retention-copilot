
import sqlite3
import pandas as pd
from pathlib import Path

# ============================================
# 1. PROJECT PATHS
# ============================================

BASE_DIR = Path(__file__).resolve().parent.parent

CLEAN_DIR = BASE_DIR / "data" / "clean"
DB_PATH = BASE_DIR / "data" / "tataplay.db"
SQL_PATH = BASE_DIR / "sql" / "queries.sql"


# ============================================
# 2. LOAD CLEAN DATASETS
# ============================================

subscribers = pd.read_csv(
    CLEAN_DIR / "subscribers.csv",
    dtype={"subscriber_id": "string"}
)

recharges = pd.read_csv(
    CLEAN_DIR / "recharges.csv",
    dtype={
        "subscriber_id": "string",
        "recharge_id": "string"
    }
)

plans = pd.read_csv(CLEAN_DIR / "plans.csv")

print("\nDatasets loaded successfully.")


# ============================================
# 3. CREATE SQLITE DATABASE
# ============================================

conn = sqlite3.connect(DB_PATH)

subscribers.to_sql(
    "subscribers",
    conn,
    if_exists="replace",
    index=False
)

recharges.to_sql(
    "recharges",
    conn,
    if_exists="replace",
    index=False
)

plans.to_sql(
    "plans",
    conn,
    if_exists="replace",
    index=False
)

print("\nSQLite database created successfully.")
print("Database location:", DB_PATH)


# ============================================
# 4. READ AND EXECUTE SQL QUERIES
# ============================================

sql_content = SQL_PATH.read_text(encoding="utf-8")

queries = [
    query.strip()
    for query in sql_content.split(";")
    if query.strip()
]

if len(queries) != 4:
    raise ValueError(
        f"Expected 4 SQL queries, found {len(queries)}"
    )

results = []

for i, query in enumerate(queries, start=1):

    result = pd.read_sql_query(query, conn)

    results.append(result)

    print(f"\n========== Q{i} RESULT ==========")
    print(result.to_string(index=False))


# ============================================
# 5. Q1 - VALIDATE USING PANDAS GROUPBY
# ============================================

print("\n========== Q1 PANDAS VALIDATION ==========")

successful_recharges = recharges[
    recharges["status"].str.lower() == "success"
].copy()

pandas_q1 = (
    successful_recharges
    .merge(
        subscribers[["subscriber_id", "plan_id"]],
        on="subscriber_id",
        how="inner"
    )
    .merge(
        plans[["plan_id", "plan_name"]],
        on="plan_id",
        how="inner"
    )
    .groupby("plan_name")
    .agg(
        total_revenue=("amount_inr", "sum"),
        avg_recharge=("amount_inr", "mean"),
        unique_subscribers=("subscriber_id", "nunique")
    )
    .reset_index()
    .sort_values("total_revenue", ascending=False)
)

pandas_q1["avg_recharge"] = pandas_q1["avg_recharge"].round(2)

print(pandas_q1.to_string(index=False))

print("\nPremium plan validation:")

print(
    pandas_q1[
        pandas_q1["plan_name"] == "Premium"
    ].to_string(index=False)
)


# ============================================
# 6. Q2 - LEFT JOIN EXPLANATION
# ============================================

print("\n========== Q2 EXPLANATION ==========")

print(
    "An INNER JOIN would retain only subscribers "
    "having matching successful recharge records."
)

print(
    "The 76 subscribers without successful recharges "
    "would disappear from the result, hiding an important "
    "customer segment."
)

q2_result = results[1]

print("\n========== Q2 VALIDATION ==========")

print("Subscribers without successful recharges:",
      len(q2_result))

print("Subscribers with zero tenure:",
      (q2_result["tenure_months"] == 0).sum())

# ============================================
# 7. Q3 - RANKING ANALYSIS
# ============================================

print("\n========== Q3 RANK 1 COUNT BY CITY ==========")

q3_result = results[2]

rank1_counts = (
    q3_result[q3_result["rank_position"] == 1]
    .groupby("city")["subscriber_id"]
    .count()
    .reset_index(name="rank_1_subscribers")
)

print(rank1_counts.to_string(index=False))

print("\nKolkata Top Four Subscribers:")

kolkata_top_four = (
    q3_result[q3_result["city"] == "Kolkata"]
    .sort_values("row_number_position")
    .head(4)
)

print(kolkata_top_four.to_string(index=False))

print(
    "\nFor identifying all top spenders per city, "
    "RANK() is appropriate because it preserves ties at rank 1; "
    "DENSE_RANK() is a different ranking scheme for subsequent "
    "positions, while ROW_NUMBER() arbitrarily separates tied "
    "top spenders."
)


# ============================================
# 8. Q4 - RUNNING TOTAL VALIDATION
# ============================================

print("\n========== Q4 RUNNING TOTAL ==========")

q4_result = results[3]

print(q4_result.to_string(index=False))

print("\nNumber of successful recharges:", len(q4_result))

if not q4_result.empty:
    print(
        "Final running total:",
        q4_result["running_total"].iloc[-1]
    )


# ============================================
# 9. CLOSE DATABASE
# ============================================

conn.close()

print("\n===================================")
print("SQL TASK COMPLETED SUCCESSFULLY")
print("===================================")
