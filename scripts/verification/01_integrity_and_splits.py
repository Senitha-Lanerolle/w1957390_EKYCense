
import polars as pl
import argparse
import sys
import os
import logging

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "logs", "01_integrity.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(level=logging.INFO, 
                        format='%(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--preprocessed_base", required=True)
    parser.add_argument("--splits_file", required=True)
    args = parser.parse_args()
    
    logger = setup_logging(args.run_dir)
    logger.info("Starting Script 01: Integrity & Splits...")
    
    # 1. Load Splits Manifest
    splits_df = pl.read_parquet(args.splits_file)
    expected_counts = splits_df.group_by("split").len().sort("split")
    logger.info(f"Expected Counts:\n{expected_counts}")
    
    # 2. Check Actual Counts & ID Sets
    ids_by_split = {}
    success = True
    
    for s in ["train", "val", "test"]:
        path = os.path.join(args.preprocessed_base, s, "entities_preprocessed.parquet")
        df = pl.read_parquet(path).select("id")
        ids = set(df["id"].to_list())
        ids_by_split[s] = ids
        
        count = len(ids)
        expected = expected_counts.filter(pl.col("split") == s)["len"].item()
        
        if count != expected:
            logger.error(f"❌ Count Mismatch for {s}: Expected {expected}, Got {count}")
            success = False
        else:
             logger.info(f" Count Match for {s}: {count}")
             
        # Verify IDs match manifest exactly
        manifest_ids = set(splits_df.filter(pl.col("split") == s)["id"].to_list())
        diff = manifest_ids.symmetric_difference(ids)
        if diff:
            logger.error(f"❌ ID Mismatch for {s}! {len(diff)} IDs differ.")
            csv_path = os.path.join(args.run_dir, "checks", f"id_diff_{s}.csv")
            with open(csv_path, "w") as f:
                f.write(f"id\n")
                f.write("\n".join(list(diff)[:100]))
            success = False
        else:
            logger.info(f" Exact ID Match for {s}")

    # 3. Intersection Checks (Leakage)
    intersections = [
        ("train_val", ids_by_split["train"].intersection(ids_by_split["val"])),
        ("train_test", ids_by_split["train"].intersection(ids_by_split["test"])),
        ("val_test", ids_by_split["val"].intersection(ids_by_split["test"]))
    ]
    
    for name, intersect in intersections:
        if intersect:
            logger.error(f"❌ Split Leakage Detected! {name} has {len(intersect)} common IDs.")
            success = False
        else:
            logger.info(f" No Leakage for {name}")
            
    if not success:
        logger.error("❌ Script 01 FAILED.")
        sys.exit(1)
    else:
        logger.info(" Script 01 PASSED.")

if __name__ == "__main__":
    main()
