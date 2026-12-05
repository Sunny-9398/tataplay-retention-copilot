
import pandas as pd
from pathlib import Path
import shutil

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)

report = []


def log(message):
    print(message)
    report.append(message)


# --------------------------------------------------
# 2. CLEAN SUBSCRIBERS
# --------------------------------------------------

def clean_subscribers():

    df = pd.read_csv(
        RAW_DIR / "subscribers.csv",
        dtype={"subscriber_id": "string"}
    )

    log("\n========== SUBSCRIBERS CLEANING ==========")

    original_rows = len(df)

    # Remove exact duplicate rows
    df = df.drop_duplicates().copy()

    duplicates_removed = original_rows - len(df)
    log(f"Exact duplicate rows removed: {duplicates_removed}")

    # Standardise city names
    city_mapping = {
        "bangalore": "Bengaluru",
        "bengaluru": "Bengaluru",
        "bombay": "Mumbai",
        "mumbai": "Mumbai",
        "madras": "Chennai",
        "chennai": "Chennai",
        "calcutta": "Kolkata",
        "kolkata": "Kolkata",
        "new delhi": "Delhi",
        "delhi": "Delhi",
        "hyd": "Hyderabad",
        "hyderabad": "Hyderabad",
        "pune": "Pune"
    }

    original_city = df["city"].copy()

    normalized_city = df["city"].str.strip().str.casefold()

    df["city"] = normalized_city.map(city_mapping)

    city_changes = (
        original_city.notna()
        & (original_city != df["city"])
    ).sum()

    log(f"City values standardised: {city_changes}")

    unknown_cities = df["city"].isna().sum()
    log(f"Missing/unmapped city values: {unknown_cities}")

    # Standardise auto_renew
    original_renew = df["auto_renew"].copy()

    renew_mapping = {
        "yes": "Yes",
        "no": "No",
        "y": "Yes",
        "n": "No",
        "true": "Yes",
        "false": "No",
        "1": "Yes",
        "0": "No"
    }

    df["auto_renew"] = (
        df["auto_renew"]
        .astype("string")
        .str.strip()
        .str.casefold()
        .map(renew_mapping)
    )

    renew_changes = (
        original_renew.notna()
        & (original_renew.astype("string") != df["auto_renew"])
    ).sum()

    log(f"Auto-renew values standardised: {renew_changes}")

    # Convert age to numeric and invalidate values outside 10-100
    original_age = df["age"].copy()

    df["age"] = pd.to_numeric(df["age"], errors="coerce")

    invalid_age = (
        df["age"].notna()
        & ~df["age"].between(10, 100)
    )

    invalid_age_count = invalid_age.sum()

    df.loc[invalid_age, "age"] = pd.NA

    newly_missing_age = (
        original_age.notna() & df["age"].isna()
    ).sum()

    log(f"Invalid age values converted to missing: {newly_missing_age}")
    log(f"Total missing age values: {df['age'].isna().sum()}")

    log(f"Total missing payment_mode values: {df['payment_mode'].isna().sum()}")

    # Churn statistics
    churned = pd.to_numeric(df["churned"], errors="coerce").eq(1).sum()
    churn_percentage = churned / len(df) * 100

    log(f"Total subscribers: {len(df)}")
    log(f"Churned subscribers: {churned}")
    log(f"Churn percentage: {churn_percentage:.2f}%")

    log("\nCity distribution:")
    city_counts = df["city"].value_counts()

    for city, count in city_counts.items():
        log(f"{city}: {count}")

    log("\nAuto-renew distribution:")
    renew_counts = df["auto_renew"].value_counts()

    for value, count in renew_counts.items():
        log(f"{value}: {count}")

    # Save cleaned subscribers
    df.to_csv(CLEAN_DIR / "subscribers.csv", index=False)

    log("\nCleaned subscribers saved successfully.")

    return df


# --------------------------------------------------
# 3. CLEAN RECHARGES
# --------------------------------------------------

def clean_recharges(subscribers):

    df = pd.read_csv(
        RAW_DIR / "recharges.csv",
        dtype={"subscriber_id": "string"}
    )

    log("\n========== RECHARGES CLEANING ==========")

    original_rows = len(df)

    # Remove exact duplicate rows
    df = df.drop_duplicates().copy()

    duplicates_removed = original_rows - len(df)

    log(f"Exact duplicate rows removed: {duplicates_removed}")

    # Remove recharges for non-existing subscribers
    valid_subscriber_ids = set(subscribers["subscriber_id"].dropna())

    before_filter = len(df)

    df = df[
        df["subscriber_id"].isin(valid_subscriber_ids)
    ].copy()

    invalid_references_removed = before_filter - len(df)

    log(f"Invalid subscriber references removed: {invalid_references_removed}")

    # Convert recharge amounts to numeric
    original_amount = df["amount_inr"].copy()

    df["amount_inr"] = pd.to_numeric(
        df["amount_inr"],
        errors="coerce"
    )

    invalid_amounts = df["amount_inr"].isna()

    # Build subscriber-to-monthly-recharge mapping
    monthly_recharge_mapping = (
        subscribers
        .drop_duplicates(subset=["subscriber_id"])
        .set_index("subscriber_id")["monthly_recharge_inr"]
    )

    monthly_recharge_mapping = pd.to_numeric(
        monthly_recharge_mapping,
        errors="coerce"
    )

    # Rebuild invalid amounts from subscriber data
    rebuilt_amounts = df.loc[
        invalid_amounts, "subscriber_id"
    ].map(monthly_recharge_mapping)

    rebuild_count = rebuilt_amounts.notna().sum()

    df.loc[invalid_amounts, "amount_inr"] = rebuilt_amounts

    unrepaired_amounts = df["amount_inr"].isna().sum()

    log(f"Recharge amounts rebuilt: {rebuild_count}")
    log(f"Amounts still missing: {unrepaired_amounts}")

    # Standardise status to lowercase
    df["status"] = (
        df["status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    log("\nRecharge status distribution:")

    status_counts = df["status"].value_counts()

    for status, count in status_counts.items():
        log(f"{status}: {count}")

    # Parse recharge date
    df["recharge_date"] = pd.to_datetime(
        df["recharge_date"],
        errors="coerce"
    )

    invalid_dates = df["recharge_date"].isna().sum()

    log(f"Missing/invalid recharge dates: {invalid_dates}")

    # Successful recharge amount
    successful_amount = df.loc[
        df["status"] == "success", "amount_inr"
    ].sum()

    log(f"Total recharge records: {len(df)}")
    log(f"Total successful recharge amount: INR {successful_amount:,.0f}")

    # Save cleaned recharges
    df.to_csv(CLEAN_DIR / "recharges.csv", index=False)

    log("\nCleaned recharges saved successfully.")

    return df


# --------------------------------------------------
# 4. COPY PLANS UNCHANGED
# --------------------------------------------------

def copy_plans():

    source = RAW_DIR / "plans.csv"
    destination = CLEAN_DIR / "plans.csv"

    shutil.copy2(source, destination)

    log("\nPlans dataset copied unchanged.")


# --------------------------------------------------
# 5. UPDATE README
# --------------------------------------------------

def update_readme():

    readme_path = BASE_DIR / "README.md"

    start_marker = "<!-- DATA CLEANING REPORT START -->"
    end_marker = "<!-- DATA CLEANING REPORT END -->"

    section = (
        start_marker
        + "\n## Data Cleaning Report\n\n"
        + "The following cleaning rules were applied to the raw datasets:\n\n"
        + "\n".join(f"- {line}" for line in report)
        + "\n\n"
        + "- Subscribers: exact duplicate removal, city standardisation, "
          "auto-renew standardisation and age validation.\n"
        + "- Recharges: exact duplicate removal, subscriber reference "
          "validation, amount conversion/rebuilding, status standardisation "
          "and date parsing.\n"
        + "- Plans: copied unchanged from the raw dataset.\n"
        + end_marker
    )

    if readme_path.exists():
        existing = readme_path.read_text(encoding="utf-8")

        if start_marker in existing and end_marker in existing:
            before = existing.split(start_marker)[0]
            after = existing.split(end_marker, 1)[1]
            content = before + section + after
        else:
            content = existing.rstrip() + "\n\n" + section + "\n"
    else:
        content = "# Tata Play Capstone Project\n\n" + section + "\n"

    readme_path.write_text(content, encoding="utf-8")

    log("\nREADME.md updated successfully.")


# --------------------------------------------------
# 6. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    subscribers = clean_subscribers()

    recharges = clean_recharges(subscribers)

    copy_plans()

    update_readme()

    print("\n===================================")
    print("ALL DATA CLEANING TASKS COMPLETED")
    print("===================================")
