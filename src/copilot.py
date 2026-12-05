
import json
import sqlite3
import sys
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from pydantic import BaseModel
from langchain_core.messages import SystemMessage, HumanMessage

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_feature_table, FEATURE_COLUMNS
from src.rag_assistant import create_vector_store, load_policy_documents, retrieve_policy_chunks
from src.llm_client import call_llm


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

DB_PATH = DATA_DIR / "tataplay.db"
MODEL_PATH = OUTPUT_DIR / "churn_model.joblib"
PRIORITY_PATH = OUTPUT_DIR / "retention_priority.csv"
SEGMENTS_PATH = OUTPUT_DIR / "segments.csv"
OUTPUT_PATH = OUTPUT_DIR / "retention_briefs.jsonl"

POLICY_FILE = "retention_offers_policy.txt"


# ---------------------------------------------------------
# PYDANTIC RESPONSE SCHEMA
# ---------------------------------------------------------

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# ---------------------------------------------------------
# LOAD SHARED DATA AND MODELS
# ---------------------------------------------------------

subscribers = pd.read_sql_query(
    "SELECT * FROM subscribers",
    sqlite3.connect(DB_PATH)
)

recharges = pd.read_sql_query(
    "SELECT * FROM recharges",
    sqlite3.connect(DB_PATH)
)

model_artifact = joblib.load(MODEL_PATH)
model = model_artifact["model"]

priority_data = pd.read_csv(PRIORITY_PATH)
segments = pd.read_csv(SEGMENTS_PATH)

policy_chunks = load_policy_documents()
policy_collection = create_vector_store(policy_chunks)


# ---------------------------------------------------------
# SQL LOOKUP
# ---------------------------------------------------------

def get_subscriber_facts(subscriber_id):
    connection = sqlite3.connect(DB_PATH)

    query = """
        SELECT
            s.tenure_months,
            COUNT(
                CASE WHEN LOWER(TRIM(r.status)) = 'failed'
                THEN 1 END
            ) AS n_failed_6m
        FROM subscribers s
        LEFT JOIN recharges r
            ON s.subscriber_id = r.subscriber_id
            AND DATE(r.recharge_date) >= '2025-10-01'
            AND DATE(r.recharge_date) <= '2026-03-31'
        WHERE s.subscriber_id = ?
        GROUP BY s.subscriber_id, s.tenure_months
    """

    result = pd.read_sql_query(
        query,
        connection,
        params=(subscriber_id,)
    )

    connection.close()

    if result.empty:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    return (
        int(result.iloc[0]["tenure_months"]),
        int(result.iloc[0]["n_failed_6m"])
    )


# ---------------------------------------------------------
# RISK BAND AND BUSINESS RULES
# ---------------------------------------------------------

def get_risk_band(probability):
    if probability >= 0.40:
        return "High"
    elif probability >= 0.20:
        return "Medium"
    return "Low"


def expected_action(risk_band, tenure_months, n_failed):
    if risk_band == "High" and n_failed >= 3:
        return "auto-renew setup call and grace extension"

    if risk_band == "High" and tenure_months >= 12:
        return "15 percent loyalty discount"

    if risk_band == "High":
        return "free add-on pack for 2 months"

    return "No retention offer applies"


# ---------------------------------------------------------
# RETENTION COPILOT
# ---------------------------------------------------------

def build_brief(subscriber_id):

    # 1. Read SQL facts
    tenure_months, n_failed = get_subscriber_facts(subscriber_id)

    # 2. Build the shared feature row
    subscriber_row = subscribers[
        subscribers["subscriber_id"] == subscriber_id
    ].copy()

    feature_table = build_feature_table(
        subscriber_row,
        recharges
    )

    X = feature_table[FEATURE_COLUMNS].copy()

    for column in X.columns:
        if column in X.select_dtypes(include="object").columns:
            continue
        X[column] = pd.to_numeric(X[column], errors="coerce")

    # 3. Re-score with the saved Part B model
    rescored_probability = float(model.predict_proba(X)[:, 1][0])

    saved_row = priority_data[
        priority_data["subscriber_id"] == subscriber_id
    ]

    if saved_row.empty:
        raise ValueError(f"Missing priority record: {subscriber_id}")

    saved_probability = float(
        saved_row.iloc[0]["churn_probability"]
    )

    assert round(rescored_probability, 4) == round(saved_probability, 4), (
        f"Probability mismatch for {subscriber_id}: "
        f"saved={saved_probability}, rescored={rescored_probability}"
    )

    risk_band = get_risk_band(rescored_probability)

    # 4. Get segment
    segment_row = segments[
        segments["subscriber_id"] == subscriber_id
    ]

    if segment_row.empty:
        raise ValueError(f"Missing segment for {subscriber_id}")

    segment = segment_row.iloc[0]["segment_name"]

    # 5. Retrieve policy context using the exact required query
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{int(tenure_months)} months tenure and "
        f"{int(n_failed)} failed recharges"
    )
    
    retrieved = retrieve_policy_chunks(
    policy_collection,
    query,
    k=3)

    # Preserve the exact top 3 retrieved policy chunks
    if len(retrieved) != 3:
      raise ValueError(
        f"Expected 3 retrieved policy chunks for {subscriber_id}, "
        f"got {len(retrieved)}"
       )

    retrieved = retrieved[:3]

    # 6. Construct exact user prompt format
    facts_text = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {int(tenure_months)}\n"
        f"failed_recharges_6m: {int(n_failed)}\n"
        f"segment: {segment}\n\n"
        "POLICY CONTEXT:\n"
    )

    policy_text = ""

    for chunk in retrieved:
        policy_text += (
            f"[{Path(chunk['source']).name}]\n"
            f"{chunk['text']}\n"
        )

    user_message = facts_text + policy_text

    system_message = (
        "RETENTION BRIEF\n"
        "You are a TataPlay retention assistant. "
        "Reply with one JSON object only, with fields "
        "subscriber_id, risk_band, recommended_action, policy_source. "
        "Use only the supplied policy context. "
        "Do not invent offers or policy details."
    )

    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=user_message)
    ]

    # 7. Parse and retry validation
    last_error = None
    brief = None

    for attempt in range(3):
        response = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300
        )

        try:
            response_text = response.strip()

            if response_text.startswith("```"):
                response_text = (
                    response_text
                    .replace("```json", "")
                    .replace("```", "")
                    .strip()
                )

            parsed = json.loads(response_text)
            brief = RetentionBrief(**parsed)

            if brief.subscriber_id != subscriber_id:
                raise ValueError("Subscriber ID mismatch")

            if brief.risk_band != risk_band:
                raise ValueError("Risk band mismatch")

            if brief.policy_source != POLICY_FILE:
                raise ValueError("Incorrect policy source")

            expected = expected_action(
                risk_band,
                tenure_months,
                n_failed
            )

            if expected.lower() not in brief.recommended_action.lower():
                raise ValueError(
                    f"Action does not follow required rule: {expected}"
                )

            break

        except Exception as error:
            last_error = str(error)

            messages.append(
                HumanMessage(
                    content=(
                        "Your previous response failed validation: "
                        f"{last_error}. Return one corrected JSON object "
                        "only. Follow the facts and policy context."
                    )
                )
            )

    if brief is None:
        raise ValueError(
            f"Could not generate valid brief for {subscriber_id}: "
            f"{last_error}"
        )

    return {
        "subscriber_id": subscriber_id,
        "risk_band": risk_band,
        "tenure_months": int(tenure_months),
        "failed_recharges_6m": int(n_failed),
        "segment": segment,
        "churn_probability": round(rescored_probability, 6),
        "brief": brief.model_dump()
        if hasattr(brief, "model_dump")
        else brief.dict()
    }


# ---------------------------------------------------------
# RUN FOR ALL 15 PRIORITY SUBSCRIBERS
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(exist_ok=True)

    results = []

    for index, row in priority_data.iterrows():
        subscriber_id = row["subscriber_id"]

        print(
            f"Generating brief {len(results) + 1}/15: "
            f"{subscriber_id}"
        )

        result = build_brief(subscriber_id)
        results.append(result)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print("\n========== RETENTION COPILOT SUMMARY ==========")
    print("Valid briefs:", len(results))

    risk_counts = pd.Series(
        [item["brief"]["risk_band"] for item in results]
    ).value_counts()

    print("\nRisk band counts:")
    print(risk_counts.to_string())

    print("\nRecommended action counts:")
    action_counts = pd.Series(
        [
            item["brief"]["recommended_action"]
            for item in results
        ]
    ).value_counts()

    print(action_counts.to_string())

    print("\nOutput:", OUTPUT_PATH)
    print("Retention Copilot completed successfully!")


if __name__ == "__main__":
    main()
