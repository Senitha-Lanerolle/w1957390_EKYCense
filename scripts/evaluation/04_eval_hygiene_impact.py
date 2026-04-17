import argparse
import polars as pl
import os
import sys
import logging

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "04_hygiene_impact.log")
    logging.basicConfig(level=logging.INFO, 
                        format='%(asctime)s - %(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args()

    out_dir = os.path.join(args.run_dir, "retrieval_correctness")
    os.makedirs(out_dir, exist_ok=True)
    logger = setup_logging(out_dir)

    logger.info("Evaluating Hygiene Pipeline Dropped Values")

    # We evaluate against the native aliases and entities
    def process_hygiene(df, text_col):
        total = df.height
        logger.info(f"Loaded {total} records from {text_col}")
        
        # We check what gets dropped
        df = df.with_columns([
            (pl.col(text_col).str.len_chars() <= 2).alias("issue_len_2"),
            (pl.col(text_col).str.starts_with("http") | pl.col(text_col).str.starts_with("www")).alias("issue_url"),
            (pl.col(text_col).str.contains(r"^[a-f0-9]{26,}$")).alias("issue_hex_hash"),
            (pl.col(text_col).str.contains(r"^bc1[a-zA-Z0-9]{25,}$")).alias("issue_bc1_hash")
        ])
        
        return df

    try:
        entities = pl.read_parquet("data/preprocessed/train/entities_preprocessed.parquet")
        aliases = pl.read_parquet("data/preprocessed/train/aliases_preprocessed.parquet")
    except Exception as e:
        logger.error(f"Failed to read parquet: {e}")
        sys.exit(1)
        
    e_df = process_hygiene(entities.filter(pl.col("name_cleaned_strict").is_not_null()), "name_cleaned_strict")
    a_df = process_hygiene(aliases.filter(pl.col("alias_cleaned_strict").is_not_null()), "alias_cleaned_strict")

    # Add text column identically
    e_df = e_df.with_columns(pl.col("name_cleaned_strict").alias("text"))
    a_df = a_df.with_columns(pl.col("alias_cleaned_strict").alias("text"))

    cols = ["id", "schema", "script_type", "text", "issue_len_2", "issue_url", "issue_hex_hash", "issue_bc1_hash"]
    combined = pl.concat([e_df.select(cols), a_df.select(cols)])
    
    # Aggregation
    rules = ["issue_len_2", "issue_url", "issue_hex_hash", "issue_bc1_hash"]
    
    impact_stats = []
    top_dropped = []
    
    for r in rules:
        dropped = combined.filter(pl.col(r) == True)
        count = dropped.height
        impact_stats.append({
            "rule": r,
            "dropped_count": count,
            "percentage": round(count / combined.height * 100, 4)
        })
        
        if count > 0:
            # Grab top 20
            sample = dropped.head(20).select(["id", "schema", "script_type", "text"])
            for row in sample.to_dicts():
                row["rule"] = r
                top_dropped.append(row)

    pl.DataFrame(impact_stats).write_csv(os.path.join(out_dir, "hygiene_exclusion_impact.csv"))
    pl.DataFrame(top_dropped).write_csv(os.path.join(out_dir, "hygiene_dropped_examples.csv"))

    logger.info("Saved hygiene drop summaries.")

if __name__ == "__main__":
    main()
