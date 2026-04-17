
import polars as pl
import argparse
import sys
import os
import logging

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "logs", "08_fuzzy_explain.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(level=logging.INFO, 
                        format='%(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def check_dob_precision_consistency(df, logger, run_dir):
    logger.info("Checking DOB Precision Consistency (G1)...")
    
    # Logic: If precision is Day, then Year/Month/Day should be non-null.
    # If precision is Year, only Year must be non-null.
    
    stats = []
    precisions = df["dob_precision"].unique().to_list()
    
    for p in precisions:
        sub = df.filter(pl.col("dob_precision") == p)
        if p == "Day":
            inconsistent = sub.filter(pl.col("dob_year").is_null() | pl.col("dob_month").is_null() | pl.col("dob_day").is_null()).height
        elif p == "Month":
            inconsistent = sub.filter(pl.col("dob_year").is_null() | pl.col("dob_month").is_null()).height
        elif p == "Year":
            inconsistent = sub.filter(pl.col("dob_year").is_null()).height
        else:
            inconsistent = 0
            
        stats.append({"precision": p, "total": sub.height, "inconsistent": inconsistent})
        if inconsistent > 0:
            logger.error(f"❌ {p}: {inconsistent} rows are inconsistent with precision label!")
            
    df_stats = pl.DataFrame(stats)
    logger.info(f"DOB Precision Consistency:\n{df_stats}")
    df_stats.write_csv(os.path.join(run_dir, "checks", "dob_precision_inconsistencies.csv"))
    
    return all(s["inconsistent"] == 0 for s in stats)

def check_source_traceability(df, logger):
    logger.info("Checking Source Traceability (G3)...")
    required = ["dataset", "dataset_raw"]
    missing = [c for c in required if c not in df.columns]
    
    if missing:
        logger.error(f"❌ Traceability columns missing: {missing}")
        return False
    
    # Check if they are non-null
    null_dataset = df["dataset"].null_count()
    if null_dataset > 0:
        logger.warning(f" {null_dataset} rows missing 'dataset' label.")
        
    logger.info(" Traceability columns present.")
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--preprocessed_base", required=True)
    args = parser.parse_args()
    
    logger = setup_logging(args.run_dir)
    logger.info("Starting Script 08: Fuzzy & Explainability Checks...")
    
    df_train = pl.read_parquet(os.path.join(args.preprocessed_base, "train", "entities_preprocessed.parquet"))
    
    success = True
    if not check_dob_precision_consistency(df_train, logger, args.run_dir):
        success = False
        
    if not check_source_traceability(df_train, logger):
        success = False
        
    if success:
        logger.info(" Script 08 PASSED.")
    else:
        logger.info("❌ Script 08 FAILED.")

if __name__ == "__main__":
    main()
