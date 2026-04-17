import json
import csv
import os
from collections import Counter, defaultdict
import random

# Inputs
SHADOW_RESULTS = "reports/stage1_task6_validation/shadow_eval_results_full.jsonl"
GOLD_RESULTS = "reports/stage1_task6_validation/gold_eval_results_v7.jsonl"
GOLD_SOURCE = "reports/stage1_task6_validation/evaluation_set_expanded.json"

# Outputs
OUTPUT_DIR = "reports/stage1_task6_validation/analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CSV_GOLD_SUMMARY = f"{OUTPUT_DIR}/gold_metrics_summary.csv"
CSV_CONFUSION_MATRIX = f"{OUTPUT_DIR}/confusion_matrix.csv"
CSV_THRESHOLD_METRICS = f"{OUTPUT_DIR}/threshold_metrics.csv"
CSV_SHADOW_DECISION = f"{OUTPUT_DIR}/shadow_decision_distribution.csv"
CSV_SHADOW_REASON = f"{OUTPUT_DIR}/shadow_reason_code_distribution.csv"
CSV_SHADOW_SCORE = f"{OUTPUT_DIR}/shadow_score_distribution.csv"
CSV_AUDIT_PACK = f"{OUTPUT_DIR}/manual_audit_pack.csv"

def analyze():
    print(f"Loading Gold Metadata: {GOLD_SOURCE}")
    with open(GOLD_SOURCE, 'r') as f:
        gold_meta = json.load(f)
    
    # Map query -> label (Normalize to lowercase strip)
    target_map = {}
    for bucket in ["true_match", "hard_negative", "absent"]:
        for item in gold_meta.get(bucket, []):
            target_map[item["query"].strip().lower()] = {
                "label": bucket.upper(),
                "target_id": item.get("target_entity_id")
            }

    print(f"Loading Gold Results: {GOLD_RESULTS}")
    gold_results = []
    with open(GOLD_RESULTS, 'r') as f:
        for line in f:
            res = json.loads(line)
            q_norm = res["query"].strip().lower()
            if q_norm in target_map:
                res["gold_label"] = target_map[q_norm]["label"]
                res["gold_target"] = target_map[q_norm]["target_id"]
                gold_results.append(res)

    print(f"Loading Shadow Results: {SHADOW_RESULTS}")
    shadow_results = []
    with open(SHADOW_RESULTS, 'r') as f:
        for line in f:
            shadow_results.append(json.loads(line))

    # --- 1. Labeled Gold Set Analysis ---
    print("Computing Supervised ML Metrics (Gold Set)...")
    conf_matrix = defaultdict(Counter)
    stats = defaultdict(lambda: {"count": 0, "auto_match": 0, "review": 0, "no_match": 0})
    
    for r in gold_results:
        label = r["gold_label"]
        decision = r["decision"]
        conf_matrix[label][decision] += 1
        stats[label]["count"] += 1
        stats[label][decision.lower()] += 1

    # Precision/Recall Logic (Match = AUTO_MATCH)
    tp = conf_matrix["TRUE_MATCH"]["AUTO_MATCH"]
    fp = conf_matrix["HARD_NEGATIVE"]["AUTO_MATCH"] + conf_matrix["ABSENT"]["AUTO_MATCH"]
    fn = conf_matrix["TRUE_MATCH"]["REVIEW"] + conf_matrix["TRUE_MATCH"]["NO_MATCH"]
    tn = sum(conf_matrix[l][d] for l in ["HARD_NEGATIVE", "ABSENT"] for d in ["REVIEW", "NO_MATCH"])

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / len(gold_results) if gold_results else 0

    with open(CSV_GOLD_SUMMARY, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["Metric", "Value"])
        w.writerow(["Total Labeled Samples", len(gold_results)])
        w.writerow(["Accuracy", round(accuracy, 4)])
        w.writerow(["Precision (Match)", round(precision, 4)])
        w.writerow(["Recall (Match)", round(recall, 4)])
        w.writerow(["F1 Score", round(f1, 4)])
        w.writerow(["False Positives (Leaks)", fp])
        w.writerow(["False Negatives (Misses)", fn])
        w.writerow(["Automation Rate", round((tp + fp) / len(gold_results), 4)])

    with open(CSV_CONFUSION_MATRIX, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["Label", "AUTO_MATCH", "REVIEW", "NO_MATCH"])
        for label in ["TRUE_MATCH", "HARD_NEGATIVE", "ABSENT"]:
            w.writerow([label, conf_matrix[label]["AUTO_MATCH"], conf_matrix[label]["REVIEW"], conf_matrix[label]["NO_MATCH"]])

    # --- 2. Unlabeled Shadow Run Analysis ---
    print("Computing Unsupervised Scale Metrics (Shadow Run)...")
    total_shadow = len(shadow_results)
    decision_dist = Counter(r["decision"] for r in shadow_results)
    reason_dist = Counter(r["reason_code"] for r in shadow_results)
    
    score_bins = defaultdict(int)
    for r in shadow_results:
        s = r.get("ce_score", 0)
        bin_idx = int(s * 10) / 10.0
        score_bins[f"{bin_idx:.1f}-{bin_idx+0.1:.1f}"] += 1

    with open(CSV_SHADOW_DECISION, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["Decision", "Count", "Percentage"])
        for d, count in decision_dist.items():
            w.writerow([d, count, round(count / total_shadow * 100, 2)])

    with open(CSV_SHADOW_REASON, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["Reason Code", "Count", "Percentage"])
        for rc, cnt in sorted(reason_dist.items(), key=lambda x: x[1], reverse=True):
            w.writerow([rc, cnt, round(cnt / total_shadow * 100, 2)])

    with open(CSV_SHADOW_SCORE, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["Score Range", "Count"])
        for b in sorted(score_bins.keys()):
            w.writerow([b, score_bins[b]])

    # --- 3. Audit Sampling (100 Cases) ---
    print("Generating Risk-Weighted Stratified Audit Pack...")
    # 30% Hard Negatives/Collisions
    # 20% High-score REVIEW (0.8+)
    # 15% High-score NO_MATCH (0.5+)
    # 20% Stratified AUTO_MATCH
    # 15% Random
    
    audit = []
    
    # 1. 100% true hard negatives from gold set results
    hn_gold = [r for r in gold_results if r["gold_label"] == "HARD_NEGATIVE"]
    audit.extend(random.sample(hn_gold, min(len(hn_gold), 30)))
    
    # 2. High-score REVIEW
    hs_review = [r for r in shadow_results if r["decision"] == "REVIEW" and r.get("ce_score", 0) >= 0.8]
    audit.extend(random.sample(hs_review, min(len(hs_review), 20)))
    
    # 3. High-score NO_MATCH
    hs_no = [r for r in shadow_results if r["decision"] == "NO_MATCH" and r.get("ce_score", 0) >= 0.5]
    audit.extend(random.sample(hs_no, min(len(hs_no), 15)))
    
    # 4. Stratified AUTO_MATCH
    am_by_reason = defaultdict(list)
    for r in shadow_results:
        if r["decision"] == "AUTO_MATCH":
            am_by_reason[r["reason_code"]].append(r)
    
    for rc, items in am_by_reason.items():
        take = max(1, 20 // len(am_by_reason))
        audit.extend(random.sample(items, min(len(items), take)))
        
    # 5. Fill with random
    if len(audit) < 100:
        rem = 100 - len(audit)
        audit.extend(random.sample(shadow_results, rem))

    with open(CSV_AUDIT_PACK, 'w', newline='') as f:
        headers = ["query", "decision", "reason_code", "ce_score", "top_entity", "gold_label"]
        w = csv.DictWriter(f, fieldnames=headers, extrasaction='ignore')
        w.writeheader()
        for r in audit[:100]:
            w.writerow(r)

    print(f"Reports exported to: {OUTPUT_DIR}")

if __name__ == "__main__":
    analyze()
