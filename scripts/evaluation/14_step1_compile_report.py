import argparse
import polars as pl
import os
import sys
import logging
import json
from datetime import datetime

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args()

    out_dir = os.path.join(args.run_dir, "tables")
    if not os.path.exists(out_dir):
        print(f"Error: Run directory {out_dir} not found.")
        sys.exit(1)

    print("Phase D: Compiling Bank-Grade Retrieval Report & GO/NO-GO")

    # Load All Requisite Files
    try:
        df_recall_g = pl.read_csv(os.path.join(out_dir, "recall_at_k_summary.csv"))
        df_recall_ambig = pl.read_csv(os.path.join(out_dir, "recall_by_ambiguity.csv"))
        df_recall_schema = pl.read_csv(os.path.join(out_dir, "recall_by_schema.csv"))
        df_recall_script = pl.read_csv(os.path.join(out_dir, "recall_by_script.csv"))
        df_miss_reasons = pl.read_csv(os.path.join(out_dir, "miss_reasons_summary.csv"))
    except Exception as e:
        print(f"Failed loading CSV metrics: {e}")
        sys.exit(1)

    # Calculate Gates
    c_global_100 = df_recall_g["Recall@100"][0]

    # Unambiguous
    df_unamb = df_recall_ambig.filter(pl.col("is_ambiguous") == False)
    c_unamb_10 = df_unamb["Recall@10"][0] if df_unamb.height > 0 else 0.0
    c_unamb_100 = df_unamb["Recall@100"][0] if df_unamb.height > 0 else 0.0

    # Ambiguous
    df_amb = df_recall_ambig.filter(pl.col("is_ambiguous") == True)
    c_amb_100 = df_amb["Recall@100"][0] if df_amb.height > 0 else 0.0

    MIN_GATE_N = 200

    # Weakest Schema (Excluding LegalEntity natively as Out-of-Scope)
    df_schema_filtered = df_recall_schema.filter(pl.col("schema") != "LegalEntity")
    weak_schema_row = df_schema_filtered.sort("Recall@100").head(1)
    weak_schema = weak_schema_row["schema"][0] if weak_schema_row.height > 0 else "N/A"
    weak_schema_val = weak_schema_row["Recall@100"][0] if weak_schema_row.height > 0 else 0.0

    # Weakest Script (Gated strictly >= MIN_GATE_N)
    df_script_gated = df_recall_script.filter(pl.col("Total") >= MIN_GATE_N)
    df_script_low_n = df_recall_script.filter(pl.col("Total") < MIN_GATE_N)
    
    weak_script_row = df_script_gated.sort("Recall@100").head(1)
    weak_script = weak_script_row["script_type"][0] if weak_script_row.height > 0 else "N/A"
    weak_script_val = weak_script_row["Recall@100"][0] if weak_script_row.height > 0 else 1.0

    # 1. Unambiguous Gate
    passed_unambiguous = c_unamb_10 > 0.85 and c_unamb_100 >= 0.90
    
    # 2. Ambiguous Safety Checks
    passed_weak_script = weak_script_val >= 0.70

    is_go = passed_unambiguous and passed_weak_script

    mitigations = []
    if not passed_unambiguous:
        mitigations.append("FAIL: Unambiguous queries did not meet the 0.90 Recall@100 baseline. Requires adjusting token hygiene limitations or enhancing embedding representations.")
    if not passed_weak_script and weak_script != "N/A":
        mitigations.append(f"FAIL: Critical script ({weak_script}) fell below the 0.70 safety baseline. Requires transliteration augmentation prior to indexing.")
        
    mitigations.append("RECOMMEND: Ambiguous slice explicitly marked as requiring downstream Reranking + Metadata Checks (e.g., Cross-Encoders).")
    mitigations.append("INFO: LegalEntity schema explicitly excluded from baseline gating. Treat as out-of-scope for screening or configure dedicated route.")
    
    for row in df_script_low_n.iter_rows(named=True):
        if row["Recall@100"] < 0.70:
            mitigations.append(f"INFO: Script {row['script_type']} scored {row['Recall@100']:.4f}, but was safely excluded from gating due to LOW_N ({row['Total']} < {MIN_GATE_N}).")

    go_no_go = {
        "status": "GO" if is_go else "NO-GO",
        "key_metrics": {
            "global_recall_100": c_global_100,
            "unambiguous_recall_10": c_unamb_10,
            "unambiguous_recall_100": c_unamb_100,
            "ambiguous_recall_100": c_amb_100
        },
        "weakest_slices": {
            "schema": {weak_schema: weak_schema_val},
            "script": {weak_script: weak_script_val}
        },
        "recommended_next_step": "Proceed to Stage 0 Baseline end-to-end evaluation (screening)" if is_go else "Remediate retrieval architecture baseline before staging candidate screening.",
        "mitigations": mitigations
    }

    report_path = os.path.join(args.run_dir, "GO_NO_GO_STEP1_RETRIEVAL.json")
    with open(report_path, "w") as f:
        json.dump(go_no_go, f, indent=4)

    # Dump the explicit top-k policy constraints for runtime routing observability
    from src.screening.schema_routing import SCHEMA_TOP_K_DEFAULTS, BLOCKED_SCHEMAS
    topk_data = []
    for schema, limit in SCHEMA_TOP_K_DEFAULTS.items():
        if schema not in BLOCKED_SCHEMAS:
            topk_data.append({"schema": schema, "top_k_limit": limit})
            
    df_topk = pl.DataFrame(topk_data)
    df_topk.write_csv(os.path.join(out_dir, "schema_topk_policy.csv"))
    
    md_legal = "# LegalEntity Runtime Routing Policy\n\nThe `LegalEntity` target type is strictly excluded from candidate generation during standard search routines. Any runtime attempts to process it via the standard screening pipeline will dynamically raise a schema blocker validation exception. Ensure this schema is only processed under independent, dedicated evaluation mechanisms.\n"
    with open(os.path.join(out_dir, "legalentity_routing_policy.md"), "w") as f:
        f.write(md_legal)

    # Build Markdown string rows efficiently using Python String formatting (Polars native iter)
    def fmt_md_tbl(df, cols, title):
        md = f"### {title}\n| " + " | ".join(cols) + " |\n|" + "|".join(["---"]*len(cols)) + "|\n"
        for row in df.iter_rows():
            md += "| " + " | ".join([f"{x:.4f}" if isinstance(x, float) else str(x) for x in row]) + " |\n"
        return md

    md_content = f"""# Retrieval Correctness Step 1 Audit Report
**Date/Time:** {datetime.now().isoformat()}

## Executive Summary
**Status:** **{"GO" if is_go else "NO-GO"}**

The True Vector Retrieval pipeline achieved an overall Recall@100 of **{c_global_100*100:.2f}%** on `{df_recall_g["Total_Queries"][0]}` uniquely isolated subset checks securely cross-validating the multi-lingual embedding distribution representation in Qdrant.

## Operational Decision Gates
* **Unambiguous Primary Target (Recall@100 >= 0.90):** {" Passed" if c_unamb_100 >= 0.90 else "❌ Failed"} ({c_unamb_100:.4f})
* **Script Robustness Minimum Floor (Recall@100 >= 0.70):** {" Passed" if passed_weak_script else "❌ Failed"} ({weak_script_val:.4f} on {weak_script})

## Sliced Distributions

{fmt_md_tbl(df_recall_ambig, df_recall_ambig.columns, "Ambiguity Metrics")}

{fmt_md_tbl(df_recall_schema, df_recall_schema.columns, "Schema Specific Metrics")}

{fmt_md_tbl(df_recall_script, df_recall_script.columns, "Script Specific Metrics")}

## Failure Analysis Profiling
Target misses were quantified and explicitly constrained. 

{fmt_md_tbl(df_miss_reasons, df_miss_reasons.columns, "Miss Characteristics")}

## Next Directives
**{go_no_go["recommended_next_step"]}**

*Mitigations/Requirements:*
"""
    for m in mitigations:
        md_content += f"- {m}\n"

    with open(os.path.join(args.run_dir, "RETRIEVAL_STEP1_REPORT.md"), "w") as f:
        f.write(md_content)

    print(f"Compilation Complete: {'GO' if is_go else 'NO-GO'}")

if __name__ == "__main__":
    main()
