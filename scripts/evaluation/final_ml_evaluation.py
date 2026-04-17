"""
EKYCense v3 — Final ML Evaluation Report Generator

Produces publication-grade metrics, curves, and plots from the
collision_audit_results.json (150 queries, 3 buckets).

All outputs saved to reports/final_ml_evaluation/
"""

import json, os, sys, csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from sklearn.metrics import (
    precision_recall_curve, average_precision_score,
    roc_curve, roc_auc_score, confusion_matrix as sk_confusion_matrix,
    classification_report, matthews_corrcoef, cohen_kappa_score,
    f1_score, precision_score, recall_score, accuracy_score
)

# ──────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────
RESULTS_PATH = sys.argv[1]
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "reports/final_ml_evaluation"
os.makedirs(OUT_DIR, exist_ok=True)

with open(RESULTS_PATH) as f:
    data = json.load(f)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
COLORS = {"TRUE_MATCH": "#2ecc71", "HARD_NEGATIVE": "#e74c3c", "ABSENT": "#3498db"}

# ──────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────
def save_fig(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [Plot] {name}")
    return path

# ──────────────────────────────────────────────────────────────
# 0. PREPARE DATA ARRAYS
# ──────────────────────────────────────────────────────────────
records = []
for bucket, label_val in [("true_match", 1), ("hard_negative", 0), ("absent", 0)]:
    for item in data[bucket]:
        top = item.get("top_metrics") or {}
        records.append({
            "query": item["query"],
            "bucket": bucket,
            "label": label_val,
            "label_name": item["label"],
            "sub_type": item.get("sub_type", ""),
            "decision": item["decision"],
            "reason_code": item.get("reason_code", ""),
            "ce_score": top.get("ce_score"),
            "combined_score": top.get("combined_score"),
            "semantic_score": top.get("semantic_score"),
            "lexical_score": top.get("lexical_score"),
            "confidence_gap": item.get("confidence_gap"),
            "found_rank": item.get("found_rank", -1),
            "canonical_count": (item.get("flags") or {}).get("canonical_count", 0),
            "global_freq": (item.get("flags") or {}).get("global_freq", 0),
        })
df = pd.DataFrame(records)

# Binary predictions
# Task 1: AUTO_MATCH → Positive, else Negative
df["pred_t1"] = (df["decision"] == "AUTO_MATCH").astype(int)
# Task 2: AUTO_MATCH|REVIEW → Positive, NO_MATCH → Negative
df["pred_t2"] = (df["decision"].isin(["AUTO_MATCH", "REVIEW"])).astype(int)

y_true = df["label"].values
y_pred_t1 = df["pred_t1"].values
y_pred_t2 = df["pred_t2"].values

# Score arrays (CE as primary ranking signal)
ce_scores = df["ce_score"].fillna(0).values
comb_scores = df["combined_score"].fillna(0).values

print(f"Dataset: {len(df)} queries loaded")
print(f"  TRUE_MATCH={len(df[df.bucket=='true_match'])}, " +
      f"HARD_NEGATIVE={len(df[df.bucket=='hard_negative'])}, " +
      f"ABSENT={len(df[df.bucket=='absent'])}")

# ══════════════════════════════════════════════════════════════
# 1. CONFUSION MATRICES
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("1. CONFUSION MATRICES")
print("=" * 60)

# Task 1
cm_t1 = sk_confusion_matrix(y_true, y_pred_t1, labels=[1, 0])
print("\nTask 1 (AUTO_MATCH = Positive):")
print(f"  {'':15s} Pred POS  Pred NEG")
print(f"  {'TRUE MATCH':15s} {cm_t1[0,0]:>8d}  {cm_t1[0,1]:>8d}")
print(f"  {'NON-MATCH':15s}  {cm_t1[1,0]:>8d}  {cm_t1[1,1]:>8d}")

# Task 2
cm_t2 = sk_confusion_matrix(y_true, y_pred_t2, labels=[1, 0])
print("\nTask 2 (AUTO_MATCH|REVIEW = Positive):")
print(f"  {'':15s} Pred POS  Pred NEG")
print(f"  {'TRUE MATCH':15s} {cm_t2[0,0]:>8d}  {cm_t2[0,1]:>8d}")
print(f"  {'NON-MATCH':15s}  {cm_t2[1,0]:>8d}  {cm_t2[1,1]:>8d}")

# Save
pd.DataFrame(cm_t1, index=["TRUE_MATCH", "NON_MATCH"], columns=["Pred_POS", "Pred_NEG"]).to_csv(
    os.path.join(OUT_DIR, "confusion_matrix_task1.csv"))
pd.DataFrame(cm_t2, index=["TRUE_MATCH", "NON_MATCH"], columns=["Pred_POS", "Pred_NEG"]).to_csv(
    os.path.join(OUT_DIR, "confusion_matrix_task2.csv"))

# Plot heatmaps
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
sns.heatmap(cm_t1, annot=True, fmt="d", cmap="Blues", xticklabels=["Pred POS", "Pred NEG"],
            yticklabels=["TRUE MATCH", "NON-MATCH"], ax=ax1, cbar=False, annot_kws={"size": 18})
ax1.set_title("Task 1: Match Detection\n(AUTO_MATCH = Positive)", fontsize=13, fontweight="bold")
sns.heatmap(cm_t2, annot=True, fmt="d", cmap="Greens", xticklabels=["Pred POS", "Pred NEG"],
            yticklabels=["TRUE MATCH", "NON-MATCH"], ax=ax2, cbar=False, annot_kws={"size": 18})
ax2.set_title("Task 2: Detection + Review\n(AUTO_MATCH|REVIEW = Positive)", fontsize=13, fontweight="bold")
fig.suptitle("EKYCense v3 — Confusion Matrices", fontsize=15, fontweight="bold", y=1.02)
save_fig(fig, "confusion_matrices.png")

# ══════════════════════════════════════════════════════════════
# 2. CORE METRICS
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("2. CORE METRICS")
print("=" * 60)

metrics = {}
for task_name, y_pred in [("Task1_MatchDetection", y_pred_t1), ("Task2_DetectionReview", y_pred_t2)]:
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    
    # Specificity (TNR)
    tn = ((y_true == 0) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    metrics[task_name] = {
        "Precision": float(p), "Recall": float(r), "F1": float(f1),
        "Accuracy": float(acc), "MCC": float(mcc), "Cohen_Kappa": float(kappa),
        "Specificity": float(spec), "FPR": float(1 - spec)
    }
    print(f"\n{task_name}:")
    for k, v in metrics[task_name].items():
        print(f"  {k:20s}: {v:.4f}")

# ══════════════════════════════════════════════════════════════
# 3. PR-AUC (Primary — CE Score)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("3. PR-AUC & ROC-AUC")
print("=" * 60)

# PR curve with CE score
pr_prec_ce, pr_rec_ce, pr_thresh_ce = precision_recall_curve(y_true, ce_scores)
pr_auc_ce = average_precision_score(y_true, ce_scores)
print(f"\n  PR-AUC (CE score):       {pr_auc_ce:.4f}")

# PR curve with Combined score
pr_prec_comb, pr_rec_comb, pr_thresh_comb = precision_recall_curve(y_true, comb_scores)
pr_auc_comb = average_precision_score(y_true, comb_scores)
print(f"  PR-AUC (Combined score): {pr_auc_comb:.4f}")

# ROC
roc_fpr_ce, roc_tpr_ce, _ = roc_curve(y_true, ce_scores)
roc_auc_ce = roc_auc_score(y_true, ce_scores)
roc_fpr_comb, roc_tpr_comb, _ = roc_curve(y_true, comb_scores)
roc_auc_comb = roc_auc_score(y_true, comb_scores)
print(f"  ROC-AUC (CE score):      {roc_auc_ce:.4f}")
print(f"  ROC-AUC (Combined):      {roc_auc_comb:.4f}")

metrics["AUC"] = {
    "PR_AUC_CE": float(pr_auc_ce), "PR_AUC_Combined": float(pr_auc_comb),
    "ROC_AUC_CE": float(roc_auc_ce), "ROC_AUC_Combined": float(roc_auc_comb)
}

# Plot PR Curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

ax1.plot(pr_rec_ce, pr_prec_ce, color="#e74c3c", lw=2, label=f"CE Score (AP={pr_auc_ce:.3f})")
ax1.plot(pr_rec_comb, pr_prec_comb, color="#3498db", lw=2, label=f"Combined Score (AP={pr_auc_comb:.3f})")
ax1.set_xlabel("Recall", fontsize=12)
ax1.set_ylabel("Precision", fontsize=12)
ax1.set_title("Precision-Recall Curves", fontsize=13, fontweight="bold")
ax1.legend(fontsize=10)
ax1.set_xlim([0, 1.05])
ax1.set_ylim([0, 1.05])
ax1.axhline(y=50/150, color="gray", linestyle="--", alpha=0.5, label="No-Skill Baseline")

ax2.plot(roc_fpr_ce, roc_tpr_ce, color="#e74c3c", lw=2, label=f"CE Score (AUC={roc_auc_ce:.3f})")
ax2.plot(roc_fpr_comb, roc_tpr_comb, color="#3498db", lw=2, label=f"Combined Score (AUC={roc_auc_comb:.3f})")
ax2.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
ax2.set_xlabel("False Positive Rate", fontsize=12)
ax2.set_ylabel("True Positive Rate", fontsize=12)
ax2.set_title("ROC Curves", fontsize=13, fontweight="bold")
ax2.legend(fontsize=10)

fig.suptitle("EKYCense v3 — AUC Analysis", fontsize=15, fontweight="bold", y=1.02)
save_fig(fig, "pr_roc_curves.png")

# ══════════════════════════════════════════════════════════════
# 4. THRESHOLD CURVE ANALYSIS
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("4. THRESHOLD ANALYSIS")
print("=" * 60)

thresholds = np.arange(0.0, 1.01, 0.02)
thresh_rows = []
for t in thresholds:
    y_p = (ce_scores >= t).astype(int)
    p = precision_score(y_true, y_p, zero_division=1)
    r = recall_score(y_true, y_p, zero_division=0)
    f = f1_score(y_true, y_p, zero_division=0)
    fp_count = ((y_true == 0) & (y_p == 1)).sum()
    fpr = fp_count / (y_true == 0).sum()
    thresh_rows.append({"threshold": round(t, 2), "precision": p, "recall": r, "f1": f, "fpr": fpr})

thresh_df = pd.DataFrame(thresh_rows)
thresh_df.to_csv(os.path.join(OUT_DIR, "threshold_metrics.csv"), index=False)

# Print key thresholds
print("\nCE Score Threshold Analysis (selected):")
for t in [0.40, 0.60, 0.80, 0.90, 0.95, 0.99]:
    row = thresh_df[thresh_df.threshold == t]
    if not row.empty:
        r = row.iloc[0]
        print(f"  t={r.threshold:.2f}: P={r.precision:.3f} R={r.recall:.3f} F1={r.f1:.3f} FPR={r.fpr:.3f}")

# Plot threshold curves
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(thresh_df.threshold, thresh_df.precision, color="#2ecc71", lw=2, label="Precision")
ax.plot(thresh_df.threshold, thresh_df.recall, color="#e74c3c", lw=2, label="Recall")
ax.plot(thresh_df.threshold, thresh_df.f1, color="#9b59b6", lw=2.5, label="F1 Score")
ax.plot(thresh_df.threshold, thresh_df.fpr, color="#e67e22", lw=2, linestyle="--", label="FPR")
ax.axvline(x=0.99, color="gray", linestyle=":", alpha=0.7, label="Active Threshold (0.99)")
ax.set_xlabel("CE Score Threshold", fontsize=12)
ax.set_ylabel("Metric Value", fontsize=12)
ax.set_title("Threshold vs Metrics (CE Score)", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
save_fig(fig, "threshold_curves.png")

# ══════════════════════════════════════════════════════════════
# 5. REVIEW RATE ANALYSIS
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("5. REVIEW & AUTOMATION RATE ANALYSIS")
print("=" * 60)

review_rates = {}
for bucket in ["true_match", "hard_negative", "absent"]:
    items = [r for _, r in df[df.bucket == bucket].iterrows()]
    total = len(items)
    auto = sum(1 for r in items if r.decision == "AUTO_MATCH")
    review = sum(1 for r in items if r.decision == "REVIEW")
    nomatch = sum(1 for r in items if r.decision == "NO_MATCH")
    review_rates[bucket] = {
        "total": total, "auto_match": auto, "review": review, "no_match": nomatch,
        "auto_rate": auto / total, "review_rate": review / total, "nomatch_rate": nomatch / total
    }
    print(f"\n{bucket}:")
    print(f"  AUTO_MATCH: {auto}/{total} ({auto/total:.1%})")
    print(f"  REVIEW:     {review}/{total} ({review/total:.1%})")
    print(f"  NO_MATCH:   {nomatch}/{total} ({nomatch/total:.1%})")

automation_rate = review_rates["true_match"]["auto_rate"]
print(f"\nAutomation Rate = AUTO_MATCH / TRUE_MATCH = {review_rates['true_match']['auto_match']}/{review_rates['true_match']['total']} = {automation_rate:.2%}")

metrics["Automation"] = {
    "automation_rate": automation_rate,
    "review_rates": {k: v["review_rate"] for k, v in review_rates.items()},
    "auto_rates": {k: v["auto_rate"] for k, v in review_rates.items()}
}

# Plot
fig, ax = plt.subplots(figsize=(10, 6))
buckets_names = ["TRUE MATCH", "HARD NEGATIVE", "ABSENT"]
auto_vals = [review_rates[b]["auto_rate"] for b in ["true_match", "hard_negative", "absent"]]
review_vals = [review_rates[b]["review_rate"] for b in ["true_match", "hard_negative", "absent"]]
nomatch_vals = [review_rates[b]["nomatch_rate"] for b in ["true_match", "hard_negative", "absent"]]

x = np.arange(len(buckets_names))
w = 0.25
ax.bar(x - w, auto_vals, w, label="AUTO_MATCH", color="#2ecc71")
ax.bar(x, review_vals, w, label="REVIEW", color="#f39c12")
ax.bar(x + w, nomatch_vals, w, label="NO_MATCH", color="#e74c3c")
ax.set_xticks(x)
ax.set_xticklabels(buckets_names, fontsize=11)
ax.set_ylabel("Rate", fontsize=12)
ax.set_title("Decision Distribution by Bucket", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
for i, v in enumerate(auto_vals):
    ax.text(i - w, v + 0.02, f"{v:.0%}", ha="center", fontsize=9, fontweight="bold")
for i, v in enumerate(review_vals):
    ax.text(i, v + 0.02, f"{v:.0%}", ha="center", fontsize=9, fontweight="bold")
for i, v in enumerate(nomatch_vals):
    ax.text(i + w, v + 0.02, f"{v:.0%}", ha="center", fontsize=9, fontweight="bold")
save_fig(fig, "decision_distribution.png")

# ══════════════════════════════════════════════════════════════
# 6. SAFETY METRICS (RECONFIRM)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("6. SAFETY METRICS (RECONFIRM)")
print("=" * 60)

hn_auto = sum(1 for _, r in df[df.bucket == "hard_negative"].iterrows() if r.decision == "AUTO_MATCH")
abs_auto = sum(1 for _, r in df[df.bucket == "absent"].iterrows() if r.decision == "AUTO_MATCH")
print(f"\n  AUTO_MATCH_FP_RATE (HARD_NEG) = {hn_auto}/50 = {hn_auto/50:.4f}")
print(f"  AUTO_MATCH on ABSENT         = {abs_auto}/50 = {abs_auto/50:.4f}")
print(f"  {' PASS' if hn_auto == 0 and abs_auto == 0 else '❌ FAIL'}")

metrics["Safety"] = {
    "AUTO_MATCH_FP_RATE_HN": hn_auto / 50,
    "AUTO_MATCH_on_ABSENT": abs_auto / 50,
    "verdict": "PASS" if hn_auto == 0 and abs_auto == 0 else "FAIL"
}

# ══════════════════════════════════════════════════════════════
# 7. RANK-BASED METRICS (RETRIEVAL)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("7. RANK-BASED RETRIEVAL METRICS (TRUE MATCH only)")
print("=" * 60)

tm_df = df[df.bucket == "true_match"]
total_tm = len(tm_df)

for k in [1, 3, 5, 10, 25]:
    found = sum(1 for _, r in tm_df.iterrows() if 1 <= r.found_rank <= k)
    recall_at_k = found / total_tm
    print(f"  Recall@{k:2d} = {found}/{total_tm} = {recall_at_k:.2%}")
    metrics[f"Recall@{k}"] = float(recall_at_k)

# MRR
mrr_vals = []
for _, r in tm_df.iterrows():
    if r.found_rank >= 1:
        mrr_vals.append(1.0 / r.found_rank)
    else:
        mrr_vals.append(0.0)
mrr = np.mean(mrr_vals)
print(f"  MRR = {mrr:.4f}")
metrics["MRR"] = float(mrr)

# Plot rank distribution
fig, ax = plt.subplots(figsize=(10, 5))
ranks = tm_df["found_rank"].values
rank_bins = [0, 1, 2, 3, 5, 10, 25, 50]
rank_labels = ["Not Found", "Rank 1", "Rank 2", "Rank 3", "Rank 4-5", "Rank 6-10", "Rank 11-25", "Rank 26-50"]
counts = []
counts.append(sum(r == -1 for r in ranks))
counts.append(sum(r == 1 for r in ranks))
counts.append(sum(r == 2 for r in ranks))
counts.append(sum(r == 3 for r in ranks))
counts.append(sum(4 <= r <= 5 for r in ranks))
counts.append(sum(6 <= r <= 10 for r in ranks))
counts.append(sum(11 <= r <= 25 for r in ranks))
counts.append(sum(26 <= r <= 50 for r in ranks))
colors = ["#e74c3c"] + ["#2ecc71"] * 3 + ["#f39c12"] * 2 + ["#3498db"] * 2
ax.bar(rank_labels, counts, color=colors)
ax.set_ylabel("Count", fontsize=12)
ax.set_title("TRUE MATCH — Target Rank Distribution", fontsize=13, fontweight="bold")
plt.xticks(rotation=30, ha="right")
for i, v in enumerate(counts):
    ax.text(i, v + 0.3, str(v), ha="center", fontsize=10, fontweight="bold")
save_fig(fig, "rank_distribution.png")

# ══════════════════════════════════════════════════════════════
# 8. SCORE DISTRIBUTIONS
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("8. SCORE DISTRIBUTIONS")
print("=" * 60)

score_dist = {}
for bucket in ["true_match", "hard_negative", "absent"]:
    bdf = df[df.bucket == bucket]
    score_dist[bucket] = {}
    for col in ["ce_score", "combined_score", "semantic_score", "lexical_score"]:
        vals = bdf[col].dropna().values
        if len(vals) > 0:
            score_dist[bucket][col] = {
                "mean": float(np.mean(vals)), "median": float(np.median(vals)),
                "std": float(np.std(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)),
                "count": int(len(vals))
            }
            print(f"  {bucket:15s} {col:15s}: mean={np.mean(vals):.4f} med={np.median(vals):.4f} std={np.std(vals):.4f}")

with open(os.path.join(OUT_DIR, "score_distributions.json"), "w") as f:
    json.dump(score_dist, f, indent=2)

# Score distribution plots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for idx, score_col in enumerate(["ce_score", "combined_score", "semantic_score", "lexical_score"]):
    ax = axes[idx // 2, idx % 2]
    for bucket, color in [("true_match", "#2ecc71"), ("hard_negative", "#e74c3c"), ("absent", "#3498db")]:
        vals = df[df.bucket == bucket][score_col].dropna().values
        if len(vals) > 0:
            ax.hist(vals, bins=20, alpha=0.5, color=color, label=bucket.replace("_", " ").title(),
                    edgecolor="white", linewidth=0.5)
    ax.set_title(score_col.replace("_", " ").title(), fontsize=12, fontweight="bold")
    ax.set_xlabel("Score")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
fig.suptitle("Score Distributions by Bucket", fontsize=14, fontweight="bold")
plt.tight_layout()
save_fig(fig, "score_distributions.png")

# Violin plots
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for idx, col in enumerate(["ce_score", "combined_score"]):
    ax = axes[idx]
    plot_data = []
    for bucket in ["true_match", "hard_negative", "absent"]:
        vals = df[df.bucket == bucket][col].dropna().values
        for v in vals:
            plot_data.append({"Bucket": bucket.replace("_", " ").title(), "Score": v})
    pdf = pd.DataFrame(plot_data)
    sns.violinplot(data=pdf, x="Bucket", y="Score", ax=ax, palette=[COLORS["TRUE_MATCH"], COLORS["HARD_NEGATIVE"], COLORS["ABSENT"]], inner="quartile")
    ax.set_title(col.replace("_", " ").title(), fontsize=12, fontweight="bold")
save_fig(fig, "score_violins.png")

# ══════════════════════════════════════════════════════════════
# 9. CONFIDENCE GAP
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("9. CONFIDENCE GAP ANALYSIS")
print("=" * 60)

gap_stats = {}
for bucket in ["true_match", "hard_negative", "absent"]:
    gaps = df[df.bucket == bucket]["confidence_gap"].dropna().values
    if len(gaps) > 0:
        gap_stats[bucket] = {
            "mean": float(np.mean(gaps)), "median": float(np.median(gaps)),
            "std": float(np.std(gaps)), "min": float(np.min(gaps)), "max": float(np.max(gaps))
        }
        print(f"  {bucket:15s}: mean={np.mean(gaps):.4f} med={np.median(gaps):.4f} std={np.std(gaps):.4f}")

with open(os.path.join(OUT_DIR, "confidence_gap.json"), "w") as f:
    json.dump(gap_stats, f, indent=2)

# Gap boxplot
fig, ax = plt.subplots(figsize=(8, 6))
gap_data = []
for bucket in ["true_match", "hard_negative", "absent"]:
    gaps = df[df.bucket == bucket]["confidence_gap"].dropna().values
    for g in gaps:
        gap_data.append({"Bucket": bucket.replace("_", " ").title(), "Gap": g})
gdf = pd.DataFrame(gap_data)
sns.boxplot(data=gdf, x="Bucket", y="Gap", ax=ax, 
            palette=[COLORS["TRUE_MATCH"], COLORS["HARD_NEGATIVE"], COLORS["ABSENT"]])
ax.set_title("Confidence Gap (CE top1 − top2)", fontsize=13, fontweight="bold")
ax.set_ylabel("Gap (CE Score)")
save_fig(fig, "confidence_gap.png")

# ══════════════════════════════════════════════════════════════
# 10. ERROR ANALYSIS
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("10. ERROR ANALYSIS")
print("=" * 60)

# False negatives (TRUE_MATCH predicted NO_MATCH in Task 1)
fn_cases = df[(df.bucket == "true_match") & (df.decision == "NO_MATCH")]
print(f"\nFalse Negatives (TRUE_MATCH → NO_MATCH): {len(fn_cases)}")

# REVIEW cases for TRUE_MATCH (missed automation)
review_tm = df[(df.bucket == "true_match") & (df.decision == "REVIEW")]
print(f"REVIEW cases for TRUE_MATCH: {len(review_tm)}")

# Low-gap TRUE_MATCH cases (borderline)
borderline = df[(df.bucket == "true_match") & (df.confidence_gap.notna())].nsmallest(10, "confidence_gap")
print(f"\nTop 10 Borderline TRUE_MATCH (lowest confidence gap):")
for _, r in borderline.iterrows():
    print(f"  Query: '{r.query}', Decision: {r.decision}, CE: {r.ce_score:.4f}, " +
          f"Gap: {r.confidence_gap:.4f}, Rank: {r.found_rank}, Reason: {r.reason_code}")

# Low CE TRUE_MATCH cases
low_ce_tm = df[(df.bucket == "true_match") & (df.ce_score.notna())].nsmallest(10, "ce_score")
print(f"\nTop 10 Lowest-CE TRUE_MATCH cases:")
for _, r in low_ce_tm.iterrows():
    print(f"  Query: '{r.query}', Decision: {r.decision}, CE: {r.ce_score:.4f}, " +
          f"Combined: {r.combined_score:.4f}, Rank: {r.found_rank}, Sub: {r.sub_type}")

# Highest-score HARD_NEGATIVE
high_hn = df[(df.bucket == "hard_negative") & (df.ce_score.notna())].nlargest(10, "ce_score")
print(f"\nTop 10 Highest-CE HARD_NEGATIVE (most dangerous cases):")
for _, r in high_hn.iterrows():
    print(f"  Query: '{r.query}', Decision: {r.decision}, CE: {r.ce_score:.4f}, " +
          f"cc={r.canonical_count}, Reason: {r.reason_code}")

# ══════════════════════════════════════════════════════════════
# 11. PER-SUBTYPE BREAKDOWN
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("11. SUB-TYPE BREAKDOWN")
print("=" * 60)

for bucket in ["true_match", "hard_negative"]:
    bdf = df[df.bucket == bucket]
    for st in bdf.sub_type.unique():
        sdf = bdf[bdf.sub_type == st]
        auto = sum(sdf.decision == "AUTO_MATCH")
        review = sum(sdf.decision == "REVIEW")
        nomatch = sum(sdf.decision == "NO_MATCH")
        found = sum(sdf.found_rank >= 1)
        print(f"  {bucket}/{st} ({len(sdf)}): AUTO={auto} REVIEW={review} NO_MATCH={nomatch} Found={found}/{len(sdf)}")

# ══════════════════════════════════════════════════════════════
# 12. SAVE ALL METRICS & FINAL RESULTS
# ══════════════════════════════════════════════════════════════
final_results = {
    "dataset": {
        "total": len(df),
        "true_match": len(df[df.bucket == "true_match"]),
        "hard_negative": len(df[df.bucket == "hard_negative"]),
        "absent": len(df[df.bucket == "absent"])
    },
    "metrics": metrics,
    "score_distributions": score_dist,
    "confidence_gap": gap_stats,
    "review_rates": review_rates,
    "confusion_matrix_task1": cm_t1.tolist(),
    "confusion_matrix_task2": cm_t2.tolist()
}

with open(os.path.join(OUT_DIR, "final_eval_results.json"), "w") as f:
    json.dump(final_results, f, indent=2)

# Also save per-query results
df.to_csv(os.path.join(OUT_DIR, "per_query_results.csv"), index=False)

# ══════════════════════════════════════════════════════════════
# FINAL VERDICT
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("FINAL VERDICT")
print("=" * 60)

safe = (hn_auto == 0 and abs_auto == 0)
high_recall_t2 = metrics["Task2_DetectionReview"]["Recall"] >= 0.90

if safe and automation_rate >= 0.30:
    verdict = "PRODUCTION READY"
elif safe and high_recall_t2:
    verdict = "SAFE BUT CONSERVATIVE"
elif safe:
    verdict = "SAFE BUT CONSERVATIVE"
else:
    verdict = "NEEDS OPTIMIZATION"

print(f"\n  Verdict: {verdict}")
print(f"\n  Justification:")
print(f"    AUTO_MATCH_FP_RATE = {hn_auto/50:.4f} (target: 0)")
print(f"    Task 1 Precision  = {metrics['Task1_MatchDetection']['Precision']:.4f}")
print(f"    Task 1 Recall     = {metrics['Task1_MatchDetection']['Recall']:.4f}")
print(f"    Task 1 F1         = {metrics['Task1_MatchDetection']['F1']:.4f}")
print(f"    Task 2 Recall     = {metrics['Task2_DetectionReview']['Recall']:.4f}")
print(f"    PR-AUC (CE)       = {pr_auc_ce:.4f}")
print(f"    ROC-AUC (CE)      = {roc_auc_ce:.4f}")
print(f"    Automation Rate   = {automation_rate:.2%}")
print(f"    MRR               = {mrr:.4f}")

print(f"\n  All artifacts saved to: {OUT_DIR}")
print(f"  Files created:")
for f_name in sorted(os.listdir(OUT_DIR)):
    f_path = os.path.join(OUT_DIR, f_name)
    size_kb = os.path.getsize(f_path) / 1024
    print(f"    {f_name} ({size_kb:.1f} KB)")
