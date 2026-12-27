import csv
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id, text, max_attempts):
    feedback = ""
    prompt_chars = 0
    last_reason = ""

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            obj = parse(raw)
        except ValueError as exc:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: {exc}"
            continue

        problems = check(obj)
        if problems:
            last_reason = "validation"
            feedback = f"Your previous response was invalid: {'; '.join(problems)}"
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": obj["issue_type"],
            "urgency": obj["urgency"],
            "prompt_chars": prompt_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": prompt_chars,
    }


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = (
        pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
        .sort_values("ticket_id")
        .head(300)
        .reset_index(drop=True)
    )

    raw_texts = tickets["text"].tolist()
    cleaned_texts = [clean_for_prompt(t) for t in raw_texts]
    chars_before = sum(len(t) for t in raw_texts)
    chars_after = sum(len(t) for t in cleaned_texts)
    reduction_pct = round(((chars_before - chars_after) / chars_before) * 100.0, 2)

    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "chars_before": int(chars_before),
                "chars_after": int(chars_after),
                "reduction_pct": float(reduction_pct),
            },
            f,
            indent=2,
        )

    tradeoff_rows = []
    results_for_2 = []
    for k in (1, 2, 3):
        run_rows = [
            extract(row["ticket_id"], cleaned_texts[i], k)
            for i, row in tickets.iterrows()
        ]
        accepted = sum(1 for r in run_rows if r["status"] == "accepted")
        rejected = sum(1 for r in run_rows if r["status"] == "rejected")
        total_calls = sum(r["attempts"] for r in run_rows)
        total_chars = sum(r["prompt_chars"] for r in run_rows)
        tradeoff_rows.append(
            {
                "max_attempts": k,
                "accepted": accepted,
                "rejected": rejected,
                "mean_attempts": round(total_calls / 300.0, 4),
                "prompt_chars": total_chars,
            }
        )
        if k == 2:
            results_for_2 = run_rows

    with open("outputs/extraction_tradeoff.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "max_attempts",
                "accepted",
                "rejected",
                "mean_attempts",
                "prompt_chars",
            ],
        )
        writer.writeheader()
        writer.writerows(tradeoff_rows)

    with open("outputs/extraction_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "ticket_id",
                "status",
                "attempts",
                "failure_reason",
                "issue_type",
                "urgency",
            ],
        )
        writer.writeheader()
        for r in results_for_2:
            writer.writerow(
                {
                    "ticket_id": r["ticket_id"],
                    "status": r["status"],
                    "attempts": r["attempts"],
                    "failure_reason": r["failure_reason"],
                    "issue_type": r["issue_type"],
                    "urgency": r["urgency"],
                }
            )

    accepted_rows = [
        (r, tickets.loc[i, "category"])
        for i, r in enumerate(results_for_2)
        if r["status"] == "accepted"
    ]
    matches = sum(
        1 for r, cat in accepted_rows if r["issue_type"] == CATEGORY_MAP[cat]
    )
    agreement = round(matches / len(accepted_rows), 4) if accepted_rows else 0.0

    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "accepted": len(accepted_rows),
                "issue_type_agreement": float(agreement),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
