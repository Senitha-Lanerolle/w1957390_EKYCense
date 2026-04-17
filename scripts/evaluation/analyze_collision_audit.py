"""
Collision Policy Forensic Audit — Full Analysis (Phases 3-10)

Reads collision_audit_results.json and produces all deliverables:
  - confusion_matrix.csv
  - sample_fp_cases.json
  - score_distributions.json
  - confidence_gap.json
  - collision_gate_invariant.json
  - threshold_sweep_ce.csv
  - threshold_sweep_combined.csv
"""

import json
import os
import sys
import numpy as np
import pandas as pd

RESULTS_PATH = sys.argv[1]
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(RESULTS_PATH)

with open(RESULTS_PATH) as f:
    data = json.load(f)

# ===================================================================
# PHASE 3: CONFUSION MATRIX + AUTO_MATCH_FP_RATE
# ===================================================================
print("=" * 60)
print("PHASE 3: CONFUSION MATRIX")
print("=" * 60)

buckets = {
    "TRUE_MATCH": data["true_match"],
    "HARD_NEGATIVE": data["hard_negative"],
    "ABSENT": data["absent"]
}

# Build confusion matrix
matrix = {}
for label in ["TRUE_MATCH", "HARD_NEGATIVE", "ABSENT"]:
    matrix[label] = {"AUTO_MATCH": 0, "REVIEW": 0, "NO_MATCH": 0}
    for item in buckets[label]:
        d = item["decision"]
        if d == "AUTO_MATCH":
            matrix[label]["AUTO_MATCH"] += 1
        elif d == "REVIEW":
            matrix[label]["REVIEW"] += 1
        else:
            matrix[label]["NO_MATCH"] += 1

# Print
print(f"\n{'':20s} | {'AUTO_MATCH':>12s} | {'REVIEW':>12s} | {'NO_MATCH':>12s} | {'TOTAL':>8s}")
print("-" * 74)
for label in ["TRUE_MATCH", "HARD_NEGATIVE", "ABSENT"]:
    row = matrix[label]
    total = sum(row.values())
    print(f"{label:20s} | {row['AUTO_MATCH']:>12d} | {row['REVIEW']:>12d} | {row['NO_MATCH']:>12d} | {total:>8d}")

# Key metrics
total_hn = len(buckets["HARD_NEGATIVE"])
auto_match_on_hn = matrix["HARD_NEGATIVE"]["AUTO_MATCH"]
auto_match_fp_rate = auto_match_on_hn / total_hn if total_hn > 0 else 0

total_tm = len(buckets["TRUE_MATCH"])
no_match_on_tm = matrix["TRUE_MATCH"]["NO_MATCH"]
fnr = no_match_on_tm / total_tm if total_tm > 0 else 0

auto_match_on_absent = matrix["ABSENT"]["AUTO_MATCH"]

print(f"\n--- BANK-GRADE INVARIANT ---")
print(f"AUTO_MATCH_FP_RATE = {auto_match_on_hn} / {total_hn} = {auto_match_fp_rate:.4f}")
print(f"{'PASS ' if auto_match_fp_rate == 0 else 'FAIL ❌ CRITICAL VIOLATION'}")
print(f"\nAUTO_MATCH on ABSENT = {auto_match_on_absent}")
print(f"False Negative Rate (NO_MATCH on TRUE_MATCH) = {no_match_on_tm} / {total_tm} = {fnr:.4f}")

# Review rates
for label in ["TRUE_MATCH", "HARD_NEGATIVE", "ABSENT"]:
    total = len(buckets[label])
    review = matrix[label]["REVIEW"]
    print(f"Review Rate ({label}) = {review}/{total} = {review/total:.2%}")

# Save
cm_df = pd.DataFrame(matrix).T
cm_df.index.name = "actual_label"
cm_df.to_csv(os.path.join(OUT_DIR, "confusion_matrix.csv"))

# ===================================================================
# PHASE 4: AUTO-MATCH RISK AUDIT
# ===================================================================
print("\n" + "=" * 60)
print("PHASE 4: AUTO-MATCH RISK AUDIT")
print("=" * 60)

fp_cases = []
for item in data["hard_negative"]:
    if item["decision"] == "AUTO_MATCH":
        fp_cases.append(item)

for item in data["absent"]:
    if item["decision"] == "AUTO_MATCH":
        fp_cases.append(item)

print(f"\nTotal AUTO_MATCH violations on HARD_NEGATIVE: {auto_match_on_hn}")
print(f"Total AUTO_MATCH violations on ABSENT: {auto_match_on_absent}")
print(f"Total FP cases: {len(fp_cases)}")

if fp_cases:
    print("\nTop FP cases:")
    for c in fp_cases[:10]:
        top = c.get("top_metrics", {})
        print(f"  Query: '{c['query']}', Decision: {c['decision']}, CE: {top.get('ce_score')}, Reason: {c['reason_code']}")

# Highest scoring HARD_NEGATIVE cases (regardless of decision)
hn_by_score = sorted(data["hard_negative"], 
                     key=lambda x: (x.get("top_metrics") or {}).get("ce_score") or 0, 
                     reverse=True)

print("\nTop 10 highest-CE HARD_NEGATIVE cases:")
for c in hn_by_score[:10]:
    top = c.get("top_metrics", {})
    print(f"  Query: '{c['query']}', Decision: {c['decision']}, CE: {top.get('ce_score', 'N/A'):.4f}, " + 
          f"cc={c['flags'].get('canonical_count')}, Reason: {c['reason_code']}")

with open(os.path.join(OUT_DIR, "sample_fp_cases.json"), "w") as f:
    json.dump({"violations": fp_cases, "top_hn_scores": [
        {"query": c["query"], "decision": c["decision"], "reason_code": c["reason_code"],
         "ce_score": (c.get("top_metrics") or {}).get("ce_score"),
         "canonical_count": c["flags"].get("canonical_count")}
        for c in hn_by_score[:10]
    ]}, f, indent=2)

# ===================================================================
# PHASE 5: SCORE DISTRIBUTIONS
# ===================================================================
print("\n" + "=" * 60)
print("PHASE 5: SCORE DISTRIBUTIONS")
print("=" * 60)

distributions = {}
for label, items in buckets.items():
    scores = {"semantic": [], "lexical": [], "combined": [], "ce": []}
    for item in items:
        top = item.get("top_metrics")
        if top:
            scores["semantic"].append(top["semantic_score"])
            scores["lexical"].append(top["lexical_score"])
            scores["combined"].append(top["combined_score"])
            if top.get("ce_score") is not None:
                scores["ce"].append(top["ce_score"])
    
    distributions[label] = {}
    for score_type, vals in scores.items():
        if vals:
            distributions[label][score_type] = {
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "std": float(np.std(vals)),
                "count": len(vals)
            }
    
    print(f"\n{label}:")
    for score_type in ["semantic", "lexical", "combined", "ce"]:
        d = distributions[label].get(score_type, {})
        if d:
            print(f"  {score_type:10s}: min={d['min']:.4f} max={d['max']:.4f} mean={d['mean']:.4f} median={d['median']:.4f} std={d['std']:.4f}")

# Overlap analysis
print("\n--- OVERLAP ANALYSIS (TRUE_MATCH vs HARD_NEGATIVE) ---")
for score_type in ["ce", "combined", "lexical"]:
    tm_d = distributions["TRUE_MATCH"].get(score_type, {})
    hn_d = distributions["HARD_NEGATIVE"].get(score_type, {})
    if tm_d and hn_d:
        overlap_low = max(tm_d["min"], hn_d["min"])
        overlap_high = min(tm_d["max"], hn_d["max"])
        if overlap_low <= overlap_high:
            print(f"  {score_type:10s}: OVERLAP zone [{overlap_low:.4f}, {overlap_high:.4f}]")
        else:
            print(f"  {score_type:10s}: NO overlap")

with open(os.path.join(OUT_DIR, "score_distributions.json"), "w") as f:
    json.dump(distributions, f, indent=2)

# ===================================================================
# PHASE 6: CONFIDENCE GAP ANALYSIS
# ===================================================================
print("\n" + "=" * 60)
print("PHASE 6: CONFIDENCE GAP ANALYSIS")
print("=" * 60)

gap_data = {}
for label, items in buckets.items():
    gaps = [item["confidence_gap"] for item in items if item.get("confidence_gap") is not None]
    if gaps:
        gap_data[label] = {
            "min": float(np.min(gaps)),
            "max": float(np.max(gaps)),
            "mean": float(np.mean(gaps)),
            "median": float(np.median(gaps)),
            "std": float(np.std(gaps)),
            "count": len(gaps)
        }
        print(f"{label}: min={gap_data[label]['min']:.4f} max={gap_data[label]['max']:.4f} " +
              f"mean={gap_data[label]['mean']:.4f} median={gap_data[label]['median']:.4f}")

with open(os.path.join(OUT_DIR, "confidence_gap.json"), "w") as f:
    json.dump(gap_data, f, indent=2)

# ===================================================================
# PHASE 7: COLLISION GATE INVARIANT
# ===================================================================
print("\n" + "=" * 60)
print("PHASE 7: COLLISION GATE INVARIANT ASSERTION")
print("=" * 60)

invariant_results = []
violations = 0
for item in data["hard_negative"]:
    cc = item["flags"].get("canonical_count", 0)
    decision = item["decision"]
    passed = not (cc >= 2 and decision == "AUTO_MATCH")
    if not passed:
        violations += 1
    invariant_results.append({
        "query": item["query"],
        "canonical_count": cc,
        "decision": decision,
        "invariant_pass": passed
    })

print(f"\nTotal HARD NEGATIVE queries tested: {len(invariant_results)}")
print(f"Queries with canonical_count >= 2: {sum(1 for r in invariant_results if r['canonical_count'] >= 2)}")
print(f"Invariant violations: {violations}")
print(f"{'PASS ' if violations == 0 else 'FAIL ❌ CRITICAL VIOLATION'}")

with open(os.path.join(OUT_DIR, "collision_gate_invariant.json"), "w") as f:
    json.dump({
        "total_tested": len(invariant_results),
        "violations": violations,
        "verdict": "PASS" if violations == 0 else "FAIL",
        "details": invariant_results
    }, f, indent=2)

# ===================================================================
# PHASE 8: THRESHOLD SWEEPS (CE + Combined, independent)
# ===================================================================
print("\n" + "=" * 60)
print("PHASE 8: THRESHOLD SWEEPS")
print("=" * 60)

def sweep_threshold(data, score_key, thresholds):
    """Simulate threshold sweep for AUTO_MATCH decision."""
    rows = []
    for thresh in thresholds:
        tp = 0  # TRUE_MATCH correctly auto-matched
        fp_hn = 0  # HARD_NEGATIVE incorrectly auto-matched
        fp_abs = 0  # ABSENT incorrectly auto-matched
        fn = 0  # TRUE_MATCH missed (NO_MATCH)
        review_tm = 0
        review_hn = 0
        review_abs = 0
        
        for item in data["true_match"]:
            score = (item.get("top_metrics") or {}).get(score_key)
            cc = item["flags"].get("canonical_count", 0)
            # Simulate: would this be AUTO_MATCH if threshold were `thresh`?
            # Gate 2 (collision) still applies
            if cc >= 2:
                review_tm += 1
            elif score is not None and score >= thresh:
                tp += 1
            elif score is not None and score >= 0.40:
                review_tm += 1
            else:
                fn += 1
        
        for item in data["hard_negative"]:
            score = (item.get("top_metrics") or {}).get(score_key)
            cc = item["flags"].get("canonical_count", 0)
            if cc >= 2:
                review_hn += 1
            elif score is not None and score >= thresh:
                fp_hn += 1
            elif score is not None and score >= 0.40:
                review_hn += 1
            else:
                pass
        
        for item in data["absent"]:
            score = (item.get("top_metrics") or {}).get(score_key)
            cc = item["flags"].get("canonical_count", 0)
            if cc >= 2:
                review_abs += 1
            elif score is not None and score >= thresh:
                fp_abs += 1
            elif score is not None and score >= 0.40:
                review_abs += 1
        
        total_match = tp + fp_hn + fp_abs
        precision = tp / total_match if total_match > 0 else 1.0
        recall = tp / len(data["true_match"]) if data["true_match"] else 0
        fpr_hn = fp_hn / len(data["hard_negative"]) if data["hard_negative"] else 0
        
        rows.append({
            "threshold": thresh,
            "TP": tp,
            "FP_HN": fp_hn,
            "FP_ABS": fp_abs,
            "FN": fn,
            "precision": precision,
            "recall": recall,
            "FPR_HN": fpr_hn,
            "review_tm": review_tm,
            "review_hn": review_hn,
            "review_abs": review_abs
        })
    return pd.DataFrame(rows)

thresholds = [round(x, 2) for x in np.arange(0.60, 1.01, 0.02)]

# CE sweep
ce_df = sweep_threshold(data, "ce_score", thresholds)
ce_df.to_csv(os.path.join(OUT_DIR, "threshold_sweep_ce.csv"), index=False)

# Combined sweep
comb_df = sweep_threshold(data, "combined_score", thresholds)
comb_df.to_csv(os.path.join(OUT_DIR, "threshold_sweep_combined.csv"), index=False)

print("\nCE Threshold Sweep (selected):")
print(ce_df[ce_df["threshold"].isin([0.80, 0.85, 0.90, 0.95, 0.99, 1.00])].to_string(index=False))

print("\nCombined Threshold Sweep (selected):")
print(comb_df[comb_df["threshold"].isin([0.80, 0.85, 0.90, 0.95, 0.99, 1.00])].to_string(index=False))

# ===================================================================
# PHASE 9: POLICY GAP DIAGNOSIS
# ===================================================================
print("\n" + "=" * 60)
print("PHASE 9: POLICY GAP DIAGNOSIS")
print("=" * 60)

# Check 1: Are there HARD_NEGATIVE queries that bypass collision gate?
bypass_cases = [item for item in data["hard_negative"] 
                if item["flags"].get("canonical_count", 0) < 2]
print(f"\nHARD_NEGATIVE queries with canonical_count < 2 (gate bypass risk): {len(bypass_cases)}")
for c in bypass_cases[:5]:
    print(f"  Query: '{c['query']}', cc={c['flags'].get('canonical_count')}, Decision: {c['decision']}, sub_type: {c.get('sub_type')}")

# Check 2: Lexical fast-path bypass
lex_path_hn = [item for item in data["hard_negative"]
               if (item.get("top_metrics") or {}).get("semantic_score") == 0.99]
print(f"\nHARD_NEGATIVE with lexical fast-path score (0.99): {len(lex_path_hn)}")

# Check 3: Reason code distribution
print("\nReason code distribution:")
for label, items in buckets.items():
    reasons = {}
    for item in items:
        rc = item.get("reason_code", "UNKNOWN")
        reasons[rc] = reasons.get(rc, 0) + 1
    print(f"  {label}:")
    for rc, count in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"    {rc}: {count}")

# ===================================================================
# PHASE 10: FINAL VERDICT
# ===================================================================
print("\n" + "=" * 60)
print("PHASE 10: FINAL VERDICT")
print("=" * 60)

if auto_match_fp_rate == 0 and auto_match_on_absent == 0 and violations == 0:
    if fnr <= 0.20:
        verdict = "SAFE (bank-grade)"
    else:
        verdict = "SAFE (conditional) — high FNR"
else:
    verdict = "NOT SAFE (FAIL)"

print(f"\n  AUTO_MATCH_FP_RATE:              {auto_match_fp_rate:.4f}")
print(f"  AUTO_MATCH on ABSENT:            {auto_match_on_absent}")
print(f"  Collision Gate Violations:       {violations}")
print(f"  False Negative Rate:             {fnr:.4f}")
print(f"  TRUE_MATCH Auto-Match Rate:      {matrix['TRUE_MATCH']['AUTO_MATCH']}/{total_tm}")
print(f"  TRUE_MATCH Review Rate:          {matrix['TRUE_MATCH']['REVIEW']}/{total_tm}")
print(f"\n  VERDICT: {verdict}")

# Save summary
summary = {
    "auto_match_fp_rate": auto_match_fp_rate,
    "auto_match_on_absent": auto_match_on_absent,
    "collision_gate_violations": violations,
    "false_negative_rate": fnr,
    "true_match_auto_rate": matrix["TRUE_MATCH"]["AUTO_MATCH"] / total_tm,
    "true_match_review_rate": matrix["TRUE_MATCH"]["REVIEW"] / total_tm,
    "verdict": verdict,
    "confusion_matrix": matrix
}
with open(os.path.join(OUT_DIR, "audit_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print(f"\nAll artifacts saved to {OUT_DIR}")
