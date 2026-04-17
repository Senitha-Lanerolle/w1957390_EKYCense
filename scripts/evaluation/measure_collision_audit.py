"""
Collision Policy Forensic Audit — Measurement Harness

Runs the full production pipeline on the collision_eval_set.json (150 queries).
Captures ALL decision-layer signals for every query.

Output: collision_audit_results.json
"""

import json
import os
import sys
import time
import numpy as np
from tqdm import tqdm

# Must be run with PYTHONPATH=.
from src.screening.baseline_engine import EkycenseBaselineEngine

def main():
    eval_path = sys.argv[1] if len(sys.argv) > 1 else "collision_eval_set.json"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "collision_audit_results.json"
    
    with open(eval_path) as f:
        eval_set = json.load(f)
    
    print("\n[Harness] Initializing EkycenseBaselineEngine...")
    engine = EkycenseBaselineEngine()
    
    results = {
        "metadata": eval_set["metadata"],
        "true_match": [],
        "hard_negative": [],
        "absent": []
    }
    
    for bucket_name in ["true_match", "hard_negative", "absent"]:
        items = eval_set[bucket_name]
        print(f"\n[Harness] Measuring bucket: {bucket_name} ({len(items)} queries)...")
        
        for item in tqdm(items):
            query = item["query"]
            target_id = item.get("target_entity_id")
            
            start = time.time()
            res = engine.run_screening(query, "Person", "LAT")
            elapsed = time.time() - start
            
            candidates = res.get("candidates", [])
            decision = res.get("decision", "ERROR")
            reason_code = res.get("reason_code", "UNKNOWN")
            flags = res.get("flags", {})
            
            # Find target rank
            found_rank = -1
            target_metrics = None
            if target_id:
                for i, c in enumerate(candidates, 1):
                    if c["entity_id"] == target_id:
                        found_rank = i
                        target_metrics = {
                            "rank": i,
                            "semantic_score": c["semantic_score"],
                            "lexical_score": c["lexical_score"],
                            "combined_score": c["combined_score"],
                            "ce_score": c.get("ce_score"),
                            "is_alias": c.get("is_alias", False)
                        }
                        break
            
            # Top candidate metrics
            top_metrics = None
            if candidates:
                top = candidates[0]
                top_metrics = {
                    "entity_id": top["entity_id"],
                    "text": top["text"],
                    "semantic_score": top["semantic_score"],
                    "lexical_score": top["lexical_score"],
                    "combined_score": top["combined_score"],
                    "ce_score": top.get("ce_score"),
                    "is_alias": top.get("is_alias", False)
                }
            
            # Confidence gap (top1 - top2 ce_score)
            confidence_gap = None
            if len(candidates) >= 2:
                ce1 = candidates[0].get("ce_score")
                ce2 = candidates[1].get("ce_score")
                if ce1 is not None and ce2 is not None:
                    confidence_gap = float(ce1) - float(ce2)
            
            results[bucket_name].append({
                "query": query,
                "label": item["label"],
                "sub_type": item.get("sub_type"),
                "target_entity_id": target_id,
                "decision": decision,
                "reason_code": reason_code,
                "found_rank": found_rank,
                "target_metrics": target_metrics,
                "top_metrics": top_metrics,
                "confidence_gap": confidence_gap,
                "flags": {
                    "global_freq": flags.get("global_freq"),
                    "canonical_count": flags.get("canonical_count"),
                    "identity_match_fail": flags.get("identity_match_fail"),
                    "chi_requires_review": flags.get("chi_requires_review"),
                },
                "elapsed_s": elapsed
            })
    
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n[Harness] COMPLETE. Results saved to {out_path}")

if __name__ == "__main__":
    main()
