import json
import os

import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
BAND_RANK = {"High": 0, "Medium": 1, "Low": 2}


def main():
    os.makedirs("outputs", exist_ok=True)
    ext = pd.read_csv("outputs/extraction_results.csv", dtype=str, keep_default_na=False)
    ext = ext[ext["status"] == "accepted"].copy()

    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)[
        ["ticket_id", "subscriber_id", "created_at"]
    ]
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]

    merged = (
        ext.merge(tickets, on="ticket_id", how="inner")
        .merge(scores, on="subscriber_id", how="inner")
        .merge(features, on="subscriber_id", how="inner")
    )

    records = merged.to_dict(orient="records")

    urgency_only = sorted(
        records,
        key=lambda r: (URGENCY_RANK[r["urgency"]], r["created_at"], r["ticket_id"]),
    )[:25]

    risk_aware = sorted(
        records,
        key=lambda r: (
            URGENCY_RANK[r["urgency"]],
            BAND_RANK[r["risk_band"]],
            r["created_at"],
            r["ticket_id"],
        ),
    )[:25]

    pq_df = pd.DataFrame(
        [
            {
                "ticket_id": r["ticket_id"],
                "subscriber_id": r["subscriber_id"],
                "urgency": r["urgency"],
                "issue_type": r["issue_type"],
                "risk_band": r["risk_band"],
                "churn_probability": r["churn_probability"],
            }
            for r in risk_aware
        ]
    )
    pq_df.to_csv("outputs/priority_queue.csv", index=False)

    churn_lookup = dict(zip(features["subscriber_id"], features["churned"].astype(int)))
    base_churn_rate = round(float(features["churned"].astype(int).mean()), 4)

    urg_subs = {r["subscriber_id"] for r in urgency_only}
    risk_subs = {r["subscriber_id"] for r in risk_aware}

    urg_churn_rate = round(
        sum(churn_lookup[s] for s in urg_subs) / len(urg_subs), 4
    )
    risk_churn_rate = round(
        sum(churn_lookup[s] for s in risk_subs) / len(risk_subs), 4
    )
    lift = round(risk_churn_rate / base_churn_rate, 2)
    urg_low_tickets = sum(1 for r in urgency_only if r["risk_band"] == "Low")

    evaluation = {
        "base_churn_rate": base_churn_rate,
        "urgency_only_distinct_subscribers": len(urg_subs),
        "urgency_only_churn_rate": urg_churn_rate,
        "risk_aware_distinct_subscribers": len(risk_subs),
        "risk_aware_churn_rate": risk_churn_rate,
        "risk_aware_lift": lift,
        "urgency_only_low_band_tickets": urg_low_tickets,
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)


if __name__ == "__main__":
    main()
