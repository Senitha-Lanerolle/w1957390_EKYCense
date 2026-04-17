
import polars as pl
import argparse
import sys
import os
import logging

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "logs", "02_hygiene.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(level=logging.INFO, 
                        format='%(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def check_hygiene(df, name, logger, run_dir):
    logger.info(f"Checking Hygiene for {name}...")
    success = True
    
    # 1. Text Columns to check
    # name_norm, name_cleaned, name_cleaned_strict
    cols = ["name_norm", "name_cleaned", "name_cleaned_strict"]
    
    stats = []
    
    for c in cols:
        # Check Nulls
        nulls = df[c].null_count()
        if nulls > 0:
            logger.error(f"❌ {name}.{c} has {nulls} NULLS!")
            success = False
            
        # Check Empty Strings (Allowable for normalized if input was all noise? Maybe not.)
        # If name_norm is "", that's bad.
        # If name_cleaned is "", that might happen if name was just "Mr."?
        # Let's count them.
        empties = df.filter(pl.col(c) == "").height
        
        # Check Newlines
        newlines = df.filter(pl.col(c).str.contains(r"[\n\r]")).height
        
        # Check Leading/Trailing Spaces
        spaces = df.filter(pl.col(c).str.contains(r"^\s|\s$")).height
        
        stats.append({
            "column": c,
            "nulls": nulls,
            "empty": empties,
            "newlines": newlines,
            "untrimmed": spaces
        })
        
        if newlines > 0:
            logger.error(f"❌ {name}.{c} has {newlines} rows with newlines!")
            success = False
        if spaces > 0:
            logger.error(f"❌ {name}.{c} has {spaces} untrimmed rows!")
            success = False
            
    # 2. Placeholder Check
    if "is_placeholder_name" in df.columns:
        placeholders = df.filter(pl.col("is_placeholder_name") == True).height
        logger.info(f"[{name}] Placeholder Flag Analysis:")
        logger.info(f"  Flagged Entities: {placeholders} ({placeholders/df.height:.2%})")
        
        # Log Top 10 flagged
        if placeholders > 0:
            tops = df.filter(pl.col("is_placeholder_name") == True).group_by("name_cleaned_strict").len().sort("len", descending=True).head(10)
            logger.info(f"  Top Flagged Names:\n{tops}")
    else:
        logger.error(f"❌ {name}: Missing 'is_placeholder_name' column!")
        success = False
            
    # Save Report
    hygiene_df = pl.DataFrame(stats)
    logger.info(f"Hygiene Stats for {name}:\n{hygiene_df}")
    
    out_csv = os.path.join(run_dir, "tables", f"token_hygiene_{name}.csv")
    hygiene_df.write_csv(out_csv)
    
    return success

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--preprocessed_base", required=True)
    args = parser.parse_args()
    
    logger = setup_logging(args.run_dir)
    logger.info("Starting Script 02: Token Hygiene...")
    
    success = True
    splits = ["train", "val", "test"]
    
    for s in splits:
        path = os.path.join(args.preprocessed_base, s, "entities_preprocessed.parquet")
        try:
            df = pl.read_parquet(path)
            if not check_hygiene(df, s, logger, args.run_dir):
                success = False
        except Exception as e:
            logger.error(f"Failed {s}: {e}")
            success = False
            
    if not success:
        logger.error("❌ Script 02 FAILED.")
        sys.exit(1)
    else:
        logger.info(" Script 02 PASSED.")

if __name__ == "__main__":
    main()
