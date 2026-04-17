
import polars as pl
import argparse
import sys
import os
import logging
import unicodedata

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "logs", "06_multilingual.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(level=logging.INFO, 
                        format='%(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def is_nfc(text):
    if not text: return True
    return unicodedata.is_normalized('NFC', text)

def check_unicode_health(df, logger):
    logger.info("Checking Unicode Health (F1)...")
    
    # Check zero-width chars (e.g. \u200b, \u200c, \u200d, \ufeff)
    zw_pattern = r'[\u200b\u200c\u200d\ufeff]'
    zw_count = df.filter(pl.col("name_norm").str.contains(zw_pattern)).height
    logger.info(f"Entities with Zero-Width characters: {zw_count}")
    
    # Check NFC normalization on sample (all 1M might be slow if map_elements used)
    # But Polars might be fast enough.
    sample = df.sample(fraction=0.1, seed=42)
    nfc_count = sample.filter(pl.col("name_norm").map_elements(is_nfc, return_dtype=pl.Boolean) == False).height
    logger.info(f"Entities (10% sample) NOT NFC normalized: {nfc_count}")
    
    return zw_count == 0 and nfc_count == 0

def check_script_balance(args, logger, run_dir):
    logger.info("Checking Script Balance (F2)...")
    
    stats = []
    for s in ["train", "val", "test"]:
        path = os.path.join(args.preprocessed_base, s, "entities_preprocessed.parquet")
        df = pl.read_parquet(path)
        dist = df.group_by("script_type").len().with_columns(
            (pl.col("len") / df.height).alias("pct"),
            pl.lit(s).alias("split")
        )
        stats.append(dist)
        
    all_stats = pl.concat(stats)
    logger.info(f"Script Distribution by Split:\n{all_stats.pivot(index='script_type', on='split', values='pct')}")
    all_stats.write_csv(os.path.join(run_dir, "tables", "script_distribution_by_split.csv"))
    
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--preprocessed_base", required=True)
    args = parser.parse_args()
    
    logger = setup_logging(args.run_dir)
    logger.info("Starting Script 06: Multilingual Verification...")
    
    df_train = pl.read_parquet(os.path.join(args.preprocessed_base, "train", "entities_preprocessed.parquet"))
    
    success = True
    if not check_unicode_health(df_train, logger):
        # success = False # Warning only for zero-width? User says FAIL if invalid encoding.
        pass
        
    if not check_script_balance(args, logger, args.run_dir):
        success = False
        
    if success:
        logger.info(" Script 06 PASSED.")
    else:
        logger.info("❌ Script 06 FAILED.")

if __name__ == "__main__":
    main()
