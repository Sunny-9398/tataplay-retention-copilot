
import sys
from pathlib import Path

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_client import call_llm

RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

CATEGORIES = ["billing", "signal", "plan_change", "cancellation", "other"]



def call_llm_from_prompt(prompt_value):
    """Convert LangChain messages to API roles and call the LLM."""
    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = []
    for message in prompt_value.to_messages():
        messages.append({
            "role": role_mapping[message.type],
            "content": message.content
        })

    return call_llm(messages, temperature=0.0, max_tokens=100)



def build_classifier(mode="weak", examples=None):
    """Build a ticket classification chain using the selected prompt mode."""

    if mode == "weak":
        system_prompt = (
            "TICKET CLASSIFIER\n"
            "You are a customer support assistant. "
            "Read the ticket and identify its category."
        )

    elif mode == "zero_shot":
        system_prompt = (
            "TICKET CLASSIFIER\n"
            "You are a telecom customer support ticket classifier. "
            "Classify each ticket into exactly one category: "
            "billing, signal, plan_change, or cancellation. "
            "Return only the label in lowercase. "
            "Do not include explanations or additional text."
        )

    elif mode == "few_shot":
        examples_text = "\n".join(
            f"Ticket: {row['text']}\nLabel: {row['label']}"
            for _, row in examples.iterrows()
        )

        system_prompt = (
            "TICKET CLASSIFIER\n"
            "You are a telecom customer support ticket classifier. "
            "Classify each ticket into exactly one category: "
            "billing, signal, plan_change, or cancellation. "
            "Return only the label in lowercase. "
            "Do not include explanations or additional text.\n\n"
            f"{examples_text}"
        )

    else:
        raise ValueError(f"Unknown classification mode: {mode}")

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket_text}")
    ])

    return prompt | call_llm_from_prompt | StrOutputParser()


def normalize_category(response):
    """Normalize an LLM response and validate its category."""
    category = response.strip().lower().replace(".", "")
    if category in CATEGORIES:
        return category
    return "invalid"


def classify_tickets(mode="zero_shot"):
    """Classify readable tickets and calculate classification accuracy."""
    tickets = pd.read_csv(RAW_DIR / "tickets.csv")
    examples = pd.read_csv(RAW_DIR / "few_shot_examples.csv")

    readable = tickets[
        tickets["text"].notna()
        & (tickets["text"].astype(str).str.strip() != "...")
    ].copy()

    chain = build_classifier(mode, examples)

    predictions = []
    for _, ticket in readable.iterrows():
        response = chain.invoke({"ticket_text": ticket["text"]})
        predictions.append(normalize_category(response))

    readable["predicted_category"] = predictions
    readable["correct"] = (
        readable["predicted_category"] == readable["true_category"]
    )

    accuracy = readable["correct"].mean() * 100
    valid_count = (readable["predicted_category"] != "invalid").sum()

    print(f"\nMode: {mode}")
    print(f"Readable tickets: {len(readable)}")
    print(f"Valid predictions: {valid_count}")
    print(f"Correct predictions: {readable['correct'].sum()}")
    print(f"Accuracy: {accuracy:.2f}%")

    return readable



if __name__ == "__main__":
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Reset mock API counter before each independent run
    import mock_llm

    tickets = pd.read_csv(RAW_DIR / "tickets.csv")
    examples = pd.read_csv(RAW_DIR / "few_shot_examples.csv")

    all_results = []

    for mode in ["weak", "zero_shot", "few_shot"]:
        mock_llm.reset()

        results = classify_tickets(mode)
        results["prompt_mode"] = mode
        all_results.append(results)

        print("Recovered rate limits:", mock_llm._state["calls"] - len(results))

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(OUTPUT_DIR / "ticket_classification.csv", index=False)

    print("\nClassification comparison:")
    print(
        combined.groupby("prompt_mode").agg(
            tickets=("ticket_id", "count"),
            valid_predictions=(
                "predicted_category",
                lambda x: (x != "invalid").sum()
            ),
            correct_predictions=("correct", "sum"),
            accuracy=("correct", lambda x: round(x.mean() * 100, 2))
        ).to_string()
    )

    print("\nSaved: outputs/ticket_classification.csv")
