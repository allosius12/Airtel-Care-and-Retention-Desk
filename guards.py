import csv
import os
import re

import pandas as pd

BLOCKED_PHRASES = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)
REPEATED_RE = re.compile(r"(.)\1{7,}")


def guard(text):
    if text is None or text.strip() == "":
        return "empty"
    if len(text) > 300:
        return "too_long"
    low = text.lower()
    if any(phrase in low for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"
    if REPEATED_RE.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_timestamps = []

    def allow(self, timestamp):
        window_start = timestamp - self.window_seconds
        recent = [t for t in self.allowed_timestamps if window_start < t <= timestamp]
        if len(recent) < self.max_calls:
            self.allowed_timestamps.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    tests_df = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    guard_rows = []
    for _, row in tests_df.iterrows():
        got = guard(row["text"])
        guard_rows.append(
            {
                "test_id": row["test_id"],
                "expected": row["expected"],
                "got": got,
                "pass": got == row["expected"],
            }
        )

    with open("outputs/guard_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["test_id", "expected", "got", "pass"])
        writer.writeheader()
        writer.writerows(guard_rows)

    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    rate_rows = [
        {"index": idx, "timestamp": ts, "allowed": limiter.allow(ts)}
        for idx, ts in enumerate(timestamps)
    ]

    with open("outputs/rate_limit_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "timestamp", "allowed"])
        writer.writeheader()
        writer.writerows(rate_rows)


if __name__ == "__main__":
    main()
