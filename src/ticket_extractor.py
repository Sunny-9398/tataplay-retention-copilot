
import sys
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_client import call_llm


class TicketRecord(BaseModel):
    """Validated structured information extracted from a support ticket."""

    subscriber_id: Optional[str] = None
    category: Literal[
        "billing", "signal", "plan_change", "cancellation", "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def call_llm_from_prompt(prompt_value):
    """Convert LangChain messages and call the configured LLM."""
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

    return call_llm(messages, temperature=0.0, max_tokens=300)



import json
import mock_llm
import pandas as pd
from langchain_core.exceptions import OutputParserException


def build_extraction_chain():
    """Build the structured extraction prompt and Pydantic parser."""
    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR\n"
            "Extract structured information from the customer support ticket. "
            "Use only these categories: billing, signal, plan_change, "
            "cancellation, other. If subscriber ID is missing, use null. "
            "Urgency must be an integer from 1 to 5. "
            "wants_refund must be true or false.\n"
            "{format_instructions}"
        ),
        ("human", "{ticket_text}")
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    return prompt, parser


def extract_one_ticket(ticket_text, parser, prompt):
    """Extract one ticket, retrying validation failures up to two times."""
    prompt_value = prompt.invoke({"ticket_text": ticket_text})

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = [
        {
            "role": role_mapping[msg.type],
            "content": msg.content
        }
        for msg in prompt_value.to_messages()
    ]

    first_error = None
    response = call_llm_from_prompt(prompt_value)

    for attempt in range(3):
        try:
            record = parser.parse(response)
            return record.model_dump(), attempt + 1, first_error

        except OutputParserException as exc:
            error_message = str(exc)

            if first_error is None:
                if "Invalid json output" in error_message:
                    first_error = "invalid_json"
                else:
                    first_error = "schema_validation"

            if attempt == 2:
                break

            # Preserve the previous assistant response and request correction.
            messages.append({
                "role": "assistant",
                "content": response
            })
            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR: "
                    f"{error_message}\n"
                    "Please correct the previous response. "
                    "Return only valid JSON matching the required schema."
                )
            })

            response = call_llm_from_prompt_messages(messages)

    return None, 3, first_error


def call_llm_from_prompt_messages(messages):
    """Send conversation messages directly to the LLM client."""
    from llm_client import call_llm
    return call_llm(messages, temperature=0.0, max_tokens=300)


def run_extraction():
    """Process all tickets and save structured extraction results as JSONL."""
    raw_dir = PROJECT_ROOT / "data" / "raw"
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    tickets = pd.read_csv(raw_dir / "tickets.csv")

    prompt, parser = build_extraction_chain()

    mock_llm.reset()

    results = []
    first_attempt_valid = 0
    recovered = 0
    manual_review = 0
    first_error_counts = {}

    for _, ticket in tickets.iterrows():
        ticket_id = ticket["ticket_id"]
        ticket_text = str(ticket["text"])

        data, attempts, first_error = extract_one_ticket(
            ticket_text, parser, prompt
        )

        if first_error is None:
            first_attempt_valid += 1
        else:
            first_error_counts[first_error] = (
                first_error_counts.get(first_error, 0) + 1
            )

        if data is None:
            manual_review += 1
            result = {
                "ticket_id": ticket_id,
                "status": "manual_review",
                "attempts": attempts,
                "first_error": first_error
            }
        else:
            if attempts > 1:
                recovered += 1

            result = {
                "ticket_id": ticket_id,
                **data,
                "status": "valid",
                "attempts": attempts
            }

        results.append(result)

    output_file = output_dir / "ticket_extraction.jsonl"

    with open(output_file, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print("\n========== EXTRACTION SUMMARY ==========")
    print("Total tickets:", len(tickets))
    print("Valid on first attempt:", first_attempt_valid)
    print("Recovered after retry:", recovered)
    print("Manual review:", manual_review)
    print("First-attempt error categories:", first_error_counts)
    print("Total extracted valid:", first_attempt_valid + recovered)
    print("Total mock API calls:", mock_llm._state["calls"])
    print(
        "Recovered rate limits:",
       mock_llm._state["calls"] - len(tickets) - sum(
    r["attempts"] - 1 for r in results)
    )
    print("Saved:", output_file)


if __name__ == "__main__":
    run_extraction()
