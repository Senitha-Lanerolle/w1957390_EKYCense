import argparse
import polars as pl
import os
import sys
import logging
import json

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "13_failure_analysis.log")
    logging.basicConfig(level=logging.INFO, 
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args()

    out_dir = os.path.join(args.run_dir, "tables")
    os.makedirs(out_dir, exist_ok=True)

    logger = setup_logging(args.run_dir)
    logger.info("Starting Phase C: Failure Analysis")

    wc_file = os.path.join(out_dir, "worst_case_queries.csv")
    if not os.path.exists(wc_file):
        logger.error(f"FAIL: Expected worst case file {wc_file} not found.")
        sys.exit(1)

    df_wc = pl.read_csv(wc_file)
    total_misses = df_wc.height
    logger.info(f"Loaded {total_misses} Worst-Case Misses (Not in Top 100)")

    if total_misses == 0:
        logger.info("No misses! Creating empty miss reason document.")
        pl.DataFrame({"query_text": [], "reason": []}).write_csv(os.path.join(out_dir, "miss_reason_samples.csv"))
        return

    # Categorize based on measurable cues
    # 1. Very short query (len <= 4)
    # 2. Highly Ambiguous (num_ids_for_text > 5)
    # 3. Cyrillic/Arabic script mismatch risk (if query is LAT but target is expected CYR... not available here unless we check target native)
    # 4. Out of vocabulary / transliteration gap (general fallback)
    
    reasons = []
    
    from collections import Counter
    reason_counter = Counter()

    for row in df_wc.to_dicts():
        qt = row["query_text"]
        ambig = row["num_ids_for_text"]
        script = row["script_type"]
        
        reason = "Semantic/Transliteration Gap"
        if len(qt) <= 4:
            reason = "Short/Noisy Query (len <= 4)"
        elif ambig and int(ambig) > 3:
            reason = "High Ambiguity (Common Name > 3 collisions)"
        elif script in ["CYR", "ARA", "CHI"]:
            reason = f"Non-Latin Transliteration Complexity ({script})"
            
        reason_counter[reason] += 1
        
        reasons.append({
            "query_text": qt,
            "target_id": row["target_id"],
            "schema_filter": row["schema_filter"],
            "script": script,
            "reason_category": reason,
            "top5_retrieved": row["top5_results"]
        })

    logger.info("Miss Categorization Summary:")
    for k, v in reason_counter.most_common():
        logger.info(f"- {k}: {v} queries ({(v/total_misses)*100:.1f}%)")

    # Save a stratified sample for human auditing (up to 100)
    df_reasons = pl.DataFrame(reasons)
    
    # Stratified logic
    sample_size = min(100, total_misses)
    
    sampled_df = df_reasons.sample(n=sample_size, seed=42)
    sampled_df.write_csv(os.path.join(out_dir, "miss_reason_samples.csv"))

    # Aggregated breakdown
    pl.DataFrame([{"reason": k, "count": v} for k, v in reason_counter.items()]).write_csv(os.path.join(out_dir, "miss_reasons_summary.csv"))

    logger.info("Saved Failure Analysis reports successfully.")

if __name__ == "__main__":
    main()
