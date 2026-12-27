"""Part D - churn model, leakage check and outreach threshold.

Run from the project root:  python part_d_model.py
Reads  outputs/subscriber_features.csv (file order, never sorted/shuffled)
Writes everything else into outputs/.  Every random choice uses seed 42.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
OUT = "outputs"
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
           "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
           "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
CANDIDATES = NUMERIC + CATEGORICAL
LEAKS = ["retention_offer_declined", "cancellation_reason"]
TARGET = "churned"

# fixed economics
CONTACT_COST, RETAIN_RATE, RETAIN_VALUE = 500, 0.35, 4800


def save_json(obj, name):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=2)


def as_binary(s):
    """0/1 version of a leak column (handles 0/1, True/False, yes/no)."""
    if s.dtype == object:
        s = s.astype(str).str.strip().str.lower().map(
            {"1": 1, "true": 1, "yes": 1, "y": 1, "0": 0, "false": 0, "no": 0, "n": 0, "nan": 0, "": 0})
    return s.fillna(0).astype(float)


def lr():
    return LogisticRegression(max_iter=1000, random_state=SEED)


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def net_value(tp, fp, cost=CONTACT_COST):
    return tp * RETAIN_RATE * RETAIN_VALUE - (tp + fp) * cost


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(os.path.join(OUT, "subscriber_features.csv"))  # file order kept
    for c in ["tickets_90d", "high_priority_tickets"]:
        df[c] = df[c].fillna(0)

    X = pd.get_dummies(df[CANDIDATES], columns=CATEGORICAL, drop_first=True).astype(float)
    y = df[TARGET].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)

    # ---- Task 1: split and baseline
    summary = {
        "train_rows": int(len(X_tr)), "test_rows": int(len(X_te)),
        "train_churners": int(y_tr.sum()), "test_churners": int(y_te.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_te, np.zeros(len(y_te)))), 4),
        "lazy_recall": float(recall_score(y_te, np.zeros(len(y_te)), zero_division=0)),
    }

    # ---- Task 2: leakage scan
    scan_df = df[NUMERIC + LEAKS].copy()
    scan_df["avg_resolution_hours"] = scan_df["avg_resolution_hours"].fillna(
        scan_df["avg_resolution_hours"].median())
    scan_df["retention_offer_declined"] = as_binary(df["retention_offer_declined"])
    scan_df["cancellation_reason"] = (
        df["cancellation_reason"].notna()
        & (df["cancellation_reason"].astype(str).str.strip() != "")).astype(float)
    rows = []
    for col in NUMERIC + LEAKS:
        a = roc_auc_score(y, scan_df[col])
        auc = max(a, 1 - a)
        rows.append({"feature": col, "single_feature_auc": round(auc, 4),
                     "flagged": bool(auc >= 0.90)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "leakage_scan.csv"), index=False)

    leak_cols = scan_df[LEAKS]
    comp = []
    for variant, Xa, Xb in [
        ("clean", X_tr, X_te),
        ("with_leaks", pd.concat([X_tr, leak_cols.loc[X_tr.index]], axis=1),
         pd.concat([X_te, leak_cols.loc[X_te.index]], axis=1)),
    ]:
        p = pipe(lr()).fit(Xa, y_tr)
        coefs = np.abs(p[-1].coef_[0])
        top = int(np.argmax(coefs))
        others = np.delete(coefs, top)
        comp.append({
            "variant": variant,
            "test_auc": round(roc_auc_score(y_te, p.predict_proba(Xb)[:, 1]), 4),
            "largest_abs_coefficient": round(float(coefs[top]), 4),
            "median_abs_other_coefficients": round(float(np.median(others)), 4)})
    pd.DataFrame(comp).to_csv(os.path.join(OUT, "leakage_model_comparison.csv"), index=False)

    # ---- Task 3: sixteen model families, 5-fold CV on training rows
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    models = {
        "lr": lr(),
        **{f"knn_k{k}": KNeighborsClassifier(n_neighbors=k) for k in (3, 5, 7, 9, 11)},
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=SEED),
        "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
        **{f"rf_{n}": RandomForestClassifier(n_estimators=n, random_state=SEED) for n in (10, 20, 50, 100)},
        "gb_lr0.1": GradientBoostingClassifier(learning_rate=0.1, max_depth=3,
                                               n_estimators=100, random_state=SEED),
        "gb_lr0.5": GradientBoostingClassifier(learning_rate=0.5, max_depth=3,
                                               n_estimators=100, random_state=SEED),
    }
    mrows = []
    for name, m in models.items():
        r = cross_validate(pipe(m), X_tr, y_tr, cv=cv,
                           scoring={"f1": "f1", "auc": "roc_auc", "acc": "accuracy"},
                           return_train_score=True)
        auc_m, auc_s = r["test_auc"].mean(), r["test_auc"].std(ddof=1)
        mrows.append({
            "model": name,
            "cv_f1_mean": r["test_f1"].mean(), "cv_f1_std": r["test_f1"].std(ddof=1),
            "cv_auc_mean": auc_m, "cv_auc_std": auc_s,
            "cv_auc_low": auc_m - 2 * auc_s, "cv_auc_high": auc_m + 2 * auc_s,
            "cv_accuracy_mean": r["test_acc"].mean(),
            "train_accuracy_mean": r["train_acc"].mean(),
            "fit_seconds_mean": r["fit_time"].mean()})
    pd.DataFrame(mrows).round(4).to_csv(os.path.join(OUT, "model_comparison.csv"), index=False)

    # ---- Task 4: imbalance, three ways (scaler/imputer fitted on train only)
    imp, sc = SimpleImputer(strategy="median"), StandardScaler()
    Z_tr = sc.fit_transform(imp.fit_transform(X_tr))
    Z_te = sc.transform(imp.transform(X_te))
    Z_sm, y_sm = SMOTE(random_state=SEED).fit_resample(Z_tr, y_tr)
    summary["smote_train_rows"] = int(len(y_sm))
    summary["smote_train_churners"] = int(np.sum(y_sm))
    save_json(summary, "split_and_baseline.json")

    strategies = {
        "none": (LogisticRegression(max_iter=1000, random_state=SEED), Z_tr, y_tr),
        "class_weight_balanced": (LogisticRegression(max_iter=1000, random_state=SEED,
                                                     class_weight="balanced"), Z_tr, y_tr),
        "smote": (LogisticRegression(max_iter=1000, random_state=SEED), Z_sm, y_sm),
    }
    irows = []
    for name, (m, Za, ya) in strategies.items():
        m.fit(Za, ya)
        prob = m.predict_proba(Z_te)[:, 1]
        pred = (prob >= 0.5).astype(int)
        irows.append({"strategy": name,
                      "accuracy": accuracy_score(y_te, pred),
                      "precision": precision_score(y_te, pred, zero_division=0),
                      "recall": recall_score(y_te, pred),
                      "f1": f1_score(y_te, pred),
                      "roc_auc": roc_auc_score(y_te, prob)})
    pd.DataFrame(irows).round(4).to_csv(os.path.join(OUT, "imbalance_comparison.csv"), index=False)

    # ---- Task 5: threshold by money (plain logistic regression, training split)
    plain = pipe(lr()).fit(X_tr, y_tr)
    prob_te = plain.predict_proba(X_te)[:, 1]
    yt = y_te.to_numpy()
    trows = []
    for t in np.round(np.arange(0.10, 0.7001, 0.05), 2):
        pred = prob_te >= t
        tp = int((pred & (yt == 1)).sum())
        fp = int((pred & (yt == 0)).sum())
        fn = int((~pred & (yt == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        trows.append({"threshold": float(t), "tp": tp, "fp": fp, "fn": fn,
                      "precision": round(prec, 4), "recall": round(rec, 4),
                      "f1": round(f1, 4), "net_value_inr": round(net_value(tp, fp), 2)})
    tt = pd.DataFrame(trows)
    tt.to_csv(os.path.join(OUT, "threshold_table.csv"), index=False)

    best = tt.loc[tt["net_value_inr"].idxmax()]            # first (lowest) on a tie
    f1_best = tt.loc[tt["f1"].round(3).idxmax()]           # ties at 3 d.p. -> lower threshold
    chosen = {"threshold": float(best["threshold"]),
              "net_value_inr": float(best["net_value_inr"]),
              "f1_optimal_threshold": float(f1_best["threshold"]),
              "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"])}
    save_json(chosen, "chosen_threshold.json")

    # D-4 helper: same table with the contact cost doubled to INR 1,000
    d = tt[["threshold", "tp", "fp"]].copy()
    d["net_value_inr_cost1000"] = [net_value(a, b, 1000) for a, b in zip(d["tp"], d["fp"])]
    d.to_csv(os.path.join(OUT, "threshold_table_cost1000.csv"), index=False)

    # ---- Task 6: coefficients and out-of-fold scores
    pd.DataFrame({"feature": X.columns, "coefficient": plain[-1].coef_[0].round(4)}
                 ).to_csv(os.path.join(OUT, "lr_coefficients.csv"), index=False)

    oof = cross_val_predict(pipe(lr()), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                            method="predict_proba")[:, 1].round(4)
    T = chosen["threshold"]
    band = np.where(oof >= T, "High", np.where(oof >= T / 2, "Medium", "Low"))
    pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof,
                  "risk_band": band}).to_csv(os.path.join(OUT, "churn_scores.csv"), index=False)
    order = ["High", "Medium", "Low"]
    save_json({
        "oof_roc_auc": round(float(roc_auc_score(y, oof)), 4),
        "threshold": T,
        "rows_per_band": {b: int((band == b).sum()) for b in order},
        "churn_rate_per_band": {b: round(float(y[band == b].mean()), 4) if (band == b).any() else None
                                for b in order}}, "churn_scores_summary.json")
    print("Part D complete. Files written to", OUT)


if __name__ == "__main__":
    main()
