"""Audit, validate, clean all Part A tables, and measure imputation cost."""

import csv
import hashlib
import json
import os
import random
import re
from collections import Counter

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import MISSING_TOKENS, SCHEMA, safe_float, safe_int, validate_record

CLEAN_SUB_COLS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
]

TICKET_COLS = [
    "ticket_id",
    "subscriber_id",
    "created_at",
    "category",
    "channel",
    "priority",
    "city",
    "agent_id",
    "resolution_hours",
    "text",
]


def _is_missing_raw(val):
    return str(val).strip() in MISSING_TOKENS


def _collapse_spaces(val):
    return re.sub(r"\s+", " ", str(val).strip())


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audit(raw_df, valid_plans):
    """Task 3: compute the 14 required raw audit counts."""
    dedup_exact = raw_df.drop_duplicates(keep="first")
    key_dups_after_exact = int(dedup_exact.duplicated(subset=["subscriber_id"], keep="first").sum())

    tenure_out = 0
    charges_non_pos = 0
    billing_mismatch = 0
    unknown_plan = 0

    for _, row in raw_df.iterrows():
        pid = row["plan_id"].strip()
        if pid not in MISSING_TOKENS and pid not in valid_plans:
            unknown_plan += 1

        t_val = None if _is_missing_raw(row["tenure_months"]) else safe_int(row["tenure_months"])
        c_val = (
            None
            if _is_missing_raw(row["monthly_charges_inr"])
            else safe_float(row["monthly_charges_inr"])
        )
        b_val = (
            None if _is_missing_raw(row["total_billed_inr"]) else safe_float(row["total_billed_inr"])
        )

        t_ok = False
        if t_val is not None:
            if t_val < 1 or t_val > 72:
                tenure_out += 1
            else:
                t_ok = True

        c_ok = False
        if c_val is not None:
            if c_val <= 0:
                charges_non_pos += 1
            else:
                c_ok = True

        if t_ok and c_ok and b_val is not None:
            if abs(b_val - (t_val * c_val)) > 1e-6:
                billing_mismatch += 1

    parsed_dates = pd.to_datetime(raw_df["signup_date"], errors="coerce")

    checks = [
        ("rows", len(raw_df)),
        ("exact_duplicate_rows", int(raw_df.duplicated(keep="first").sum())),
        ("key_duplicate_rows_after_exact", key_dups_after_exact),
        ("missing_tenure_months", int(raw_df["tenure_months"].map(_is_missing_raw).sum())),
        (
            "missing_monthly_charges_inr",
            int(raw_df["monthly_charges_inr"].map(_is_missing_raw).sum()),
        ),
        ("missing_support_calls_30d", int(raw_df["support_calls_30d"].map(_is_missing_raw).sum())),
        ("missing_plan_id", int(raw_df["plan_id"].map(_is_missing_raw).sum())),
        ("contract_distinct_raw", int(raw_df["contract"].nunique())),
        ("city_distinct_raw", int(raw_df["city"].nunique())),
        ("tenure_out_of_range", tenure_out),
        ("monthly_charges_not_positive", charges_non_pos),
        ("billing_total_mismatch", billing_mismatch),
        ("unparseable_signup_date", int(parsed_dates.isna().sum())),
        ("unknown_plan_id", unknown_plan),
    ]

    with open("outputs/audit_report.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["check", "value"])
        writer.writerows(checks)


def run_validation_report(raw_records, clean_records):
    """Task 4: validate raw and cleaned records against SCHEMA."""
    rows_out = []
    for stage, records in (("raw", raw_records), ("clean", clean_records)):
        pair_counts = Counter()
        any_violation = 0
        for rec in records:
            errs = validate_record(rec, SCHEMA)
            if errs:
                any_violation += 1
                for field, rule in errs:
                    pair_counts[(field, rule)] += 1
        for (field, rule), count in sorted(pair_counts.items()):
            rows_out.append([stage, field, rule, count])
        rows_out.append([stage, "ALL", "rows_with_any_violation", any_violation])

    with open("outputs/validation_report.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "field", "rule", "violations"])
        writer.writerows(rows_out)


def clean_subscribers(raw_df, valid_plans):
    """Task 5: clean subscribers deterministically on a copy of raw_df."""
    df = raw_df.copy()

    for col in df.columns:
        df[col] = df[col].map(_collapse_spaces)

    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].map(lambda v: None if v in MISSING_TOKENS else v)

    df["name"] = df["name"].map(lambda v: v.title() if v is not None else None)
    df["phone"] = df["phone"].map(
        lambda v: re.sub(r"\D", "", v)[-10:] if v is not None else None
    )

    def _norm_contract(v):
        if v is None:
            return None
        norm = v.lower().replace(" ", "-")
        if norm == "mnth-to-month":
            norm = "month-to-month"
        # PATCH 1: also fix the "monthto-month" typo variant
        if norm == "monthto-month":
            norm = "month-to-month"
        return norm

    df["contract"] = df["contract"].map(_norm_contract)
    df["city"] = df["city"].map(lambda v: v.title() if v is not None else None)

    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_dropped = before_exact - len(df)

    # PATCH 2: a missing last_updated counts as oldest, not newest
    df["last_updated"] = df["last_updated"].fillna("")

    df["_row_order"] = range(len(df))
    df = df.sort_values(
        by=["subscriber_id", "last_updated", "_row_order"],
        ascending=[True, True, True],
        kind="mergesort",
    )
    before_stale = len(df)
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    stale_dropped = before_stale - len(df)
    df = df.drop(columns=["_row_order"])

    rejected_subs = []
    keep_mask = []
    for _, row in df.iterrows():
        pid = row["plan_id"]
        if pid is None:
            rejected_subs.append(("subscriber", row["subscriber_id"], "missing_plan_id"))
            keep_mask.append(False)
        elif pid not in valid_plans:
            rejected_subs.append(("subscriber", row["subscriber_id"], "unknown_plan_id"))
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    df = df[keep_mask].copy()

    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce")
    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = pd.NA

    df["monthly_charges_inr"] = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = pd.NA

    df["support_calls_30d"] = pd.to_numeric(df["support_calls_30d"], errors="coerce")
    df["total_billed_inr"] = pd.to_numeric(df["total_billed_inr"], errors="coerce")

    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())

    # PATCH 3: round filled medians instead of truncating them
    df["tenure_months"] = pd.to_numeric(df["tenure_months"]).round()
    df["support_calls_30d"] = pd.to_numeric(df["support_calls_30d"]).round()

    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    parsed_signup = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_signup.isna()
    df["signup_date"] = parsed_signup.dt.strftime("%Y-%m-%d").fillna("")

    expected_total = df["tenure_months"] * df["monthly_charges_inr"]
    neither_imputed = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    df["billing_mismatch"] = neither_imputed & (
        (df["total_billed_inr"] - expected_total).abs() > 1e-6
    )

    for int_col in (
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned",
    ):
        df[int_col] = df[int_col].astype(int)

    df = df.sort_values("subscriber_id", ascending=True).reset_index(drop=True)
    clean_df = df[CLEAN_SUB_COLS].copy()

    stats = {
        "exact_duplicates_dropped": int(exact_dropped),
        "stale_key_duplicates_dropped": int(stale_dropped),
        "rejected_subscribers": len(rejected_subs),
        "imputed_tenure_months": int(clean_df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean_df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean_df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean_df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean_df["signup_date_invalid"].sum()),
    }
    return clean_df, rejected_subs, stats


def run_imputation_experiment(clean_df):
    """Task 6: measure MAE (INR) for global_mean, global_median, and plan_median."""
    eligible = clean_df[~clean_df["monthly_charges_inr_imputed"]].sort_values("subscriber_id")
    eligible = eligible.reset_index(drop=True)

    rng = random.Random(7)
    sample_idx = set(rng.sample(range(len(eligible)), 200))

    train = eligible.loc[~eligible.index.isin(sample_idx)]
    test = eligible.loc[eligible.index.isin(sample_idx)]

    g_mean = float(train["monthly_charges_inr"].mean())
    g_median = float(train["monthly_charges_inr"].median())
    p_medians = train.groupby("plan_id")["monthly_charges_inr"].median().to_dict()

    actual = test["monthly_charges_inr"].astype(float)
    mae_global_mean = round((actual - g_mean).abs().mean(), 2)
    mae_global_median = round((actual - g_median).abs().mean(), 2)
    pred_plan = test["plan_id"].map(p_medians).astype(float)
    mae_plan_median = round((actual - pred_plan).abs().mean(), 2)

    with open("outputs/imputation_experiment.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["strategy", "mae_inr"])
        writer.writerow(["global_mean", f"{mae_global_mean:.2f}"])
        writer.writerow(["global_median", f"{mae_global_median:.2f}"])
        writer.writerow(["plan_median", f"{mae_plan_median:.2f}"])


def main():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    valid_plans = set(plans_df["plan_id"].str.strip())

    run_audit(raw_df, valid_plans)

    clean_df_1, rejected_subs, sub_stats = clean_subscribers(raw_df, valid_plans)
    sub_out_path = "data/clean/subscribers.csv"
    clean_df_1.to_csv(sub_out_path, index=False)
    sha_run1 = _sha256_file(sub_out_path)

    clean_df_2, _, _ = clean_subscribers(raw_df, valid_plans)
    clean_df_2.to_csv(sub_out_path, index=False)
    sha_run2 = _sha256_file(sub_out_path)

    raw_records = raw_df.to_dict(orient="records")
    clean_as_str = pd.read_csv(sub_out_path, dtype=str, keep_default_na=False).to_dict(
        orient="records"
    )
    run_validation_report(raw_records, clean_as_str)

    valid_subs = set(clean_df_2["subscriber_id"])
    rejected_all = list(rejected_subs)

    fetched_tickets, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    clean_tickets = []
    seen_tickets = set()
    for t in fetched_tickets:
        if t["ticket_id"] in seen_tickets:
            continue
        seen_tickets.add(t["ticket_id"])
        if t["subscriber_id"] not in valid_subs:
            rejected_all.append(("ticket", t["ticket_id"], "orphan_subscriber"))
            continue
        row = dict(t)
        row["created_at"] = pd.to_datetime(row["created_at"]).strftime("%Y-%m-%dT%H:%M:%S")
        if row["resolution_hours"] is None:
            row["resolution_hours"] = ""
        clean_tickets.append(row)

    clean_tickets.sort(key=lambda r: r["ticket_id"])
    with open("data/clean/tickets.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TICKET_COLS)
        writer.writeheader()
        for r in clean_tickets:
            writer.writerow({c: r[c] for c in TICKET_COLS})

    usage_df = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)
    kept_usage = []
    for _, u in usage_df.iterrows():
        if u["subscriber_id"] not in valid_subs:
            rejected_all.append(
                ("monthly_usage", f"{u['subscriber_id']}|{u['month']}", "orphan_subscriber")
            )
        else:
            kept_usage.append(u)
    clean_usage_df = pd.DataFrame(kept_usage, columns=["subscriber_id", "month", "data_gb"])
    clean_usage_df.to_csv("data/clean/monthly_usage.csv", index=False)

    with open("outputs/rejected_rows.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["entity", "record_id", "reason"])
        writer.writerows(rejected_all)

    rejected_tickets_count = sum(1 for e, _, _ in rejected_all if e == "ticket")
    rejected_usage_count = sum(1 for e, _, _ in rejected_all if e == "monthly_usage")
    clean_log = {
        **sub_stats,
        "subscribers_out": len(clean_df_2),
        "tickets_out": len(clean_tickets),
        "usage_rows_out": len(clean_usage_df),
        "rejected_tickets": rejected_tickets_count,
        "rejected_usage_rows": rejected_usage_count,
        "sha256_run1": sha_run1,
        "sha256_run2": sha_run2,
    }
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(clean_log, f, indent=2)

    run_imputation_experiment(clean_df_2)


if __name__ == "__main__":
    main()
