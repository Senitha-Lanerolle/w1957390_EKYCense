
import polars as pl
import argparse
import sys
import os
import logging
import numpy as np

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "logs", "05_distribution.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(level=logging.INFO, 
                        format='%(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def get_dist(df, col):
    return df.group_by(col).len().with_columns((pl.col("len") / df.height).alias("pct")).sort(col)

def check_drift(df_train, df_test, col, logger):
    logger.info(f"Checking Drift for {col}...")
    d_train = get_dist(df_train, col).rename({"pct": "train_pct"}).select([col, "train_pct"])
    d_test = get_dist(df_test, col).rename({"pct": "test_pct"}).select([col, "test_pct"])
    
    joined = d_train.join(d_test, on=col, how="outer")
    joined = joined.with_columns(
        pl.col("train_pct").fill_null(0),
        pl.col("test_pct").fill_null(0)
    ).with_columns(
        (pl.col("train_pct") - pl.col("test_pct")).abs().alias("diff")
    )
    
    max_diff = joined["diff"].max()
    logger.info(f"Distribution Drift for {col}:\n{joined}")
    logger.info(f"Max Drift for {col}: {max_diff:.4f}")
    
    if max_diff > 0.05:
        logger.warning(f" Drift > 5% detected in {col} ({max_diff:.2%})")
        
    return joined

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--preprocessed_base", required=True)
    args = parser.parse_args()
    
    logger = setup_logging(args.run_dir)
    logger.info("Starting Script 05: Distribution & Drift...")
    
    df_train = pl.read_parquet(os.path.join(args.preprocessed_base, "train", "entities_preprocessed.parquet"))
    df_test = pl.read_parquet(os.path.join(args.preprocessed_base, "test", "entities_preprocessed.parquet"))
    
    drift_res = []
    
    for c in ["schema", "script_type", "dob_precision"]:
        if c in df_train.columns:
            res = check_drift(df_train, df_test, c, logger)
            res.write_csv(os.path.join(args.run_dir, "tables", f"drift_{c}.csv"))
            
    # Name Length Distribution
    logger.info("Checking Name Length Distribution...")
    len_train = df_train["name_cleaned"].str.len_chars().alias("len")
    len_test = df_test["name_cleaned"].str.len_chars().alias("len")
    
    stats_train = len_train.describe()
    stats_test = len_test.describe()
    
    logger.info(f"Train Name Length Stats:\n{stats_train}")
    logger.info(f"Test Name Length Stats:\n{stats_test}")
    
    logger.info(" Script 05 PASSED.")

if __name__ == "__main__":
    main()
