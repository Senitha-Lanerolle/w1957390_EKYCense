"""
Manual Audit Sampler & Forensic Extractor.

Samples 200 cases (100 AUTO_MATCH, 100 REVIEW) from a shadow evaluation run
and performs a full forensic trace for human verification.
"""

import json
import os
import sys
import pandas as pd
import random
from tqdm import tqdm

# Ensure PYTHONPATH is correct
sys.path.append(os.getcwd())

from src.screening.baseline_engine import EkycenseBaselineEngine

def main():
    if len(sys.argv) < 3:
        print("Usage: python scripts/evaluation/perform_manual_audit.py <shadow_results.jsonl> <output_csv>")
        sys.exit(1)
        
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    # Load shadow results
    records = []
    with open(input_path, 'r') as f:
        for line in f:
            records.append(json.loads(line))
            
    df = pd.DataFrame(records)
    
    # 1. Sampling Strategy
    auto_matches = df[df['decision'] == 'AUTO_MATCH']
    reviews = df[df['decision'] == 'REVIEW']
    
    sample_size = 100
    auto_sample = auto_matches.sample(n=min(len(auto_matches), sample_size), random_state=42)
    review_sample = reviews.sample(n=min(len(reviews), sample_size), random_state=42)
    
    audit_indices = list(auto_sample.index) + list(review_sample.index)
    audit_queries = [df.iloc[idx]['query'] for idx in audit_indices]
    
    print(f"\n[Audit] Performing forensic trace for {len(audit_queries)} samples...")
    engine = EkycenseBaselineEngine()
    
    audit_results = []
    for query in tqdm(audit_queries, desc="Forensic Trace"):
        try:
            res = engine.run_screening(query, "Person", "LAT")
            flags = res.get("flags", {})
            candidates = res.get("candidates", [])
            
            # Extract top 3 candidates for the table
            top_cands_str = ""
            for i, c in enumerate(candidates[:3]):
                top_cands_str += f"[{i+1}] {c['text']} (ID: {c['entity_id']}, CE: {c.get('ce_score', 'N/A')}) | "
            
            audit_results.append({
                "query": query,
                "decision": res.get("decision"),
                "reason_code": res.get("reason_code"),
                "top_candidates": top_cands_str,
                "promotion_applied": flags.get("promotion_applied"),
                "ce_gap": flags.get("ce_gap"),
                "original_decision": df[df['query'] == query]['decision'].iloc[0],
                "finding": "", # For human Auditor
                "audit_category": "Needs Review"
            })
        except Exception as e:
            audit_results.append({"query": query, "error": str(e), "audit_category": "Error"})
            
    # Save as CSV
    out_df = pd.DataFrame(audit_results)
    out_df.to_csv(output_path, index=False)
    print(f"\n[Audit] Forensic sample export complete: {output_path}")

if __name__ == "__main__":
    main()
