"""
Before/After Comparison for Automation Bottleneck Fix.
Reads BEFORE and AFTER collision_audit_results.json and produces all comparison metrics.
"""

import json, os, sys
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, matthews_corrcoef, cohen_kappa_score

BEFORE_PATH = sys.argv[1]
AFTER_PATH = sys.argv[2]
OUT_DIR = sys.argv[3] if len(sys.argv) > 3 else "reports/final_ml_evaluation/fix_comparison"
os.makedirs(OUT_DIR, exist_ok=True)

with open(BEFORE_PATH) as f:
    before = json.load(f)
with open(AFTER_PATH) as f:
    after = json.load(f)

def extract_metrics(data, tag):
    """Extract all metrics from a results file."""
    all_items = []
    for bucket in ["true_match", "hard_negative", "absent"]:
        for item in data[bucket]:
            item["_bucket"] = bucket
            all_items.append(item)
    
    y_true = [1 if item["_bucket"] == "true_match" else 0 for item in all_items]
    y_pred_t1 = [1 if item["decision"] == "AUTO_MATCH" else 0 for item in all_items]
    y_pred_t2 = [1 if item["decision"] in ["AUTO_MATCH", "REVIEW"] else 0 for item in all_items]
    
    m = {}
    for task, y_pred in [("t1", y_pred_t1), ("t2", y_pred_t2)]:
        m[f"{task}_precision"] = precision_score(y_true, y_pred, zero_division=0)
        m[f"{task}_recall"] = recall_score(y_true, y_pred, zero_division=0)
        m[f"{task}_f1"] = f1_score(y_true, y_pred, zero_division=0)
        m[f"{task}_accuracy"] = accuracy_score(y_true, y_pred)
        m[f"{task}_mcc"] = matthews_corrcoef(y_true, y_pred)
        m[f"{task}_kappa"] = cohen_kappa_score(y_true, y_pred)
        tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
        m[f"{task}_specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0
        m[f"{task}_fpr"] = fp / (tn + fp) if (tn + fp) > 0 else 0
    
    # Per-bucket counts
    for bucket in ["true_match", "hard_negative", "absent"]:
        items = [i for i in all_items if i["_bucket"] == bucket]
        m[f"{bucket}_auto"] = sum(1 for i in items if i["decision"] == "AUTO_MATCH")
        m[f"{bucket}_review"] = sum(1 for i in items if i["decision"] == "REVIEW")
        m[f"{bucket}_nomatch"] = sum(1 for i in items if i["decision"] == "NO_MATCH")
    
    # Reason codes
    reason_dist = {}
    for item in all_items:
        bucket = item["_bucket"]
        rc = item.get("reason_code", "UNKNOWN")
        key = f"{bucket}/{rc}"
        reason_dist[key] = reason_dist.get(key, 0) + 1
    m["reason_dist"] = reason_dist
    
    # Sub-type analysis
    for bucket in ["true_match", "hard_negative"]:
        items = [i for i in all_items if i["_bucket"] == bucket]
        subtypes = set(i.get("sub_type", "") for i in items)
        for st in subtypes:
            st_items = [i for i in items if i.get("sub_type") == st]
            m[f"{bucket}_{st}_auto"] = sum(1 for i in st_items if i["decision"] == "AUTO_MATCH")
            m[f"{bucket}_{st}_review"] = sum(1 for i in st_items if i["decision"] == "REVIEW")
            m[f"{bucket}_{st}_nomatch"] = sum(1 for i in st_items if i["decision"] == "NO_MATCH")
            m[f"{bucket}_{st}_total"] = len(st_items)
    
    # Retrieval
    tm_items = [i for i in all_items if i["_bucket"] == "true_match"]
    for k in [1, 3, 5, 10, 25]:
        m[f"recall_at_{k}"] = sum(1 for i in tm_items if 1 <= i.get("found_rank", -1) <= k) / len(tm_items)
    mrr_vals = [1.0/i["found_rank"] if i.get("found_rank", -1) >= 1 else 0 for i in tm_items]
    m["mrr"] = np.mean(mrr_vals)
    
    return m

bm = extract_metrics(before, "BEFORE")
am = extract_metrics(after, "AFTER")

# ══════════════════════════════════════════════════════════════
# COMPARISON TABLE
# ══════════════════════════════════════════════════════════════
print("=" * 80)
print("BEFORE vs AFTER COMPARISON")
print("=" * 80)

# Task 1
print("\n--- Task 1: AUTO_MATCH = Positive ---")
for metric in ["precision", "recall", "f1", "accuracy", "specificity", "fpr", "mcc", "kappa"]:
    bv = bm[f"t1_{metric}"]
    av = am[f"t1_{metric}"]
    delta = av - bv
    print(f"  {metric:15s}: {bv:.4f} → {av:.4f}  (Δ {delta:+.4f})")

# Task 2
print("\n--- Task 2: AUTO_MATCH|REVIEW = Positive ---")
for metric in ["precision", "recall", "f1", "accuracy", "specificity", "fpr", "mcc", "kappa"]:
    bv = bm[f"t2_{metric}"]
    av = am[f"t2_{metric}"]
    delta = av - bv
    print(f"  {metric:15s}: {bv:.4f} → {av:.4f}  (Δ {delta:+.4f})")

# Safety invariants
print("\n--- SAFETY INVARIANTS ---")
print(f"  AUTO_MATCH on HARD_NEGATIVE: {bm['hard_negative_auto']}/50 → {am['hard_negative_auto']}/50  {' SAFE' if am['hard_negative_auto'] == 0 else '❌ VIOLATION'}")
print(f"  AUTO_MATCH on ABSENT:        {bm['absent_auto']}/50 → {am['absent_auto']}/50  {' SAFE' if am['absent_auto'] == 0 else '❌ VIOLATION'}")

# Automation improvement
print("\n--- AUTOMATION IMPROVEMENT ---")
print(f"  TRUE_MATCH AUTO_MATCH: {bm['true_match_auto']}/50 → {am['true_match_auto']}/50")
print(f"  TRUE_MATCH REVIEW:     {bm['true_match_review']}/50 → {am['true_match_review']}/50")
print(f"  TRUE_MATCH NO_MATCH:   {bm['true_match_nomatch']}/50 → {am['true_match_nomatch']}/50")
print(f"  Automation Rate:       {bm['true_match_auto']/50:.0%} → {am['true_match_auto']/50:.0%}")

# Review rates
print("\n--- REVIEW RATES ---")
total_review_b = bm['true_match_review'] + bm['hard_negative_review'] + bm['absent_review']
total_review_a = am['true_match_review'] + am['hard_negative_review'] + am['absent_review']
print(f"  Overall review: {total_review_b}/150 → {total_review_a}/150")
print(f"  TRUE_MATCH:     {bm['true_match_review']}/50 → {am['true_match_review']}/50")
print(f"  HARD_NEGATIVE:  {bm['hard_negative_review']}/50 → {am['hard_negative_review']}/50")
print(f"  ABSENT:         {bm['absent_review']}/50 → {am['absent_review']}/50")

# Reason code distribution
print("\n--- REASON CODE DISTRIBUTION ---")
all_keys = sorted(set(list(bm["reason_dist"].keys()) + list(am["reason_dist"].keys())))
for key in all_keys:
    bv = bm["reason_dist"].get(key, 0)
    av = am["reason_dist"].get(key, 0)
    delta = av - bv
    marker = " ←" if delta != 0 else ""
    print(f"  {key:50s}: {bv:3d} → {av:3d}  (Δ {delta:+d}){marker}")

# Sub-type analysis
print("\n--- SUB-TYPE ANALYSIS ---")
for st_key in ["true_match_canonical_exact", "true_match_alias_variant", 
               "hard_negative_exact_collision", "hard_negative_semantic_confusion"]:
    auto_b = bm.get(f"{st_key}_auto", 0)
    auto_a = am.get(f"{st_key}_auto", 0)
    rev_b = bm.get(f"{st_key}_review", 0)
    rev_a = am.get(f"{st_key}_review", 0)
    nm_b = bm.get(f"{st_key}_nomatch", 0)
    nm_a = am.get(f"{st_key}_nomatch", 0)
    total = bm.get(f"{st_key}_total", "?")
    print(f"  {st_key} ({total}):")
    print(f"    AUTO:    {auto_b} → {auto_a}")
    print(f"    REVIEW:  {rev_b} → {rev_a}")
    print(f"    NOMATCH: {nm_b} → {nm_a}")

# Retrieval
print("\n--- RETRIEVAL METRICS (sanity check) ---")
for k in [1, 3, 5, 10, 25]:
    bv = bm[f"recall_at_{k}"]
    av = am[f"recall_at_{k}"]
    print(f"  Recall@{k:2d}: {bv:.2%} → {av:.2%}")
print(f"  MRR:      {bm['mrr']:.4f} → {am['mrr']:.4f}")

# Save
comparison = {
    "before": {k: v for k, v in bm.items() if k != "reason_dist"},
    "after": {k: v for k, v in am.items() if k != "reason_dist"},
    "before_reason_dist": bm["reason_dist"],
    "after_reason_dist": am["reason_dist"]
}
with open(os.path.join(OUT_DIR, "before_after_comparison.json"), "w") as f:
    json.dump(comparison, f, indent=2)

print(f"\nComparison saved to {OUT_DIR}/before_after_comparison.json")
