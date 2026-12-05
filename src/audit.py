
import pandas as pd

# Load raw datasets
subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")

print("\nSubscribers Columns:")
print(subscribers.columns.tolist())

print("\nRecharges Columns:")
print(recharges.columns.tolist())

def audit_dataframe(df, table_name):
    print(f"\n{'=' * 60}")
    print(f"AUDIT REPORT: {table_name}")
    print(f"{'=' * 60}")

    print(f"Total Rows: {len(df)}")
    print(f"Total Columns: {len(df.columns)}")
    print(f"Exact Duplicate Rows: {df.duplicated().sum()}")

    # Column-level audit
    audit = pd.DataFrame({
        "column": df.columns,
        "data_type": df.dtypes.astype(str).values,
        "missing_count": df.isnull().sum().values,
        "missing_percentage": (
            df.isnull().mean().values * 100
        ).round(2)
    })

    print("\nColumn Audit:")
    print(audit.to_string(index=False))

    return audit


# Audit subscribers
subscriber_audit = audit_dataframe(
    subscribers, "Subscribers"
)

# Audit recharges
recharge_audit = audit_dataframe(
    recharges, "Recharges"
)


# Additional data-quality checks
print("\nSUBSCRIBER DATA QUALITY CHECKS")

print("Distinct Subscriber IDs:",
      subscribers["subscriber_id"].nunique())

print("Duplicate Subscriber IDs:",
      subscribers["subscriber_id"].duplicated().sum())

print("Blank Ages:",
      subscribers["age"].isnull().sum())

print("Invalid Ages:",
      ((subscribers["age"] < 10) |
       (subscribers["age"] > 100)).sum())

print("Blank Payment Modes:",
      subscribers["payment_mode"].isnull().sum())

print("Distinct City Spellings:",
      subscribers["city"].nunique())

print("Distinct Auto Renew Values:",
      subscribers["auto_renew"].nunique())

print("Blank Next Cycle Recharge:",
      subscribers["next_cycle_recharge_inr"].isnull().sum())


print("\nRECHARGE DATA QUALITY CHECKS")

print("Distinct Recharge IDs:",
      recharges["recharge_id"].nunique())

print("Duplicate Recharge IDs:",
      recharges["recharge_id"].duplicated().sum())

print("Non-numeric Recharge Amounts:",
      pd.to_numeric(
          recharges["amount_inr"], errors="coerce"
      ).isnull().sum())

print("Distinct Recharge Statuses:",
      recharges["status"].nunique())

# Referential integrity
orphan_ids = set(recharges["subscriber_id"].dropna()) - set(
    subscribers["subscriber_id"].dropna()
)

print("Subscriber IDs missing from Subscribers table:",
      len(orphan_ids))
