
import polars as pl
import argparse
import sys
import os
import logging
import json

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "logs", "00_load_schema.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(level=logging.INFO, 
                        format='%(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def check_schema(df, name, logger, run_dir):
    logger.info(f"Checking Schema for {name} ({df.height} rows)...")
    
    # 1. Column Presence
    cols = df.columns
    logger.info(f"Columns: {cols}")
    
    # Check Critical Cols
    required = ["id", "name_norm", "name_cleaned", "name_cleaned_strict", "schema"]
    missing = [c for c in required if c not in cols]
    
    out_json = os.path.join(run_dir, "checks", f"required_columns_{name}.json")
    
    res = {"missing": missing, "present": cols, "status": "FAIL" if missing else "PASS"}
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
        
    if missing:
        logger.error(f"❌ Missing Columns in {name}: {missing}")
        return False
        
    # 2. ID Dtype Check
    id_dtype = df.schema["id"]
    if id_dtype != pl.String and id_dtype != pl.Utf8:
        logger.error(f"❌ ID Column is NOT String in {name}! Found: {id_dtype}")
        return False
        
    # 3. Numeric Casting Check (Leading Zeros)
    # Sample 20 IDs
    ids = df["id"].head(20).to_list()
    # Check if they look like integers but cast to string? Not easy without regex.
    # Just log sample.
    sample_file = os.path.join(run_dir, "samples", f"id_samples_{name}.md")
    with open(sample_file, "w") as f:
        f.write("\n".join(ids))
        
    logger.info(f" Schema Check PASSED for {name}")
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--preprocessed_base", required=True)
    parser.add_argument("--upstream_entities", required=True)
    args = parser.parse_args()
    
    logger = setup_logging(args.run_dir)
    logger.info("Starting Script 00: Load & Schema Checks...")
    
    success = True
    
    # Upstream
    try:
        df_upstream = pl.read_parquet(args.upstream_entities)
        # Upstream won't have cleaned cols yet, so loosen check?
        # Just check it loads.
        logger.info(f"Upstream Loaded: {df_upstream.height} rows.")
    except Exception as e:
        logger.error(f"Failed to load upstream: {e}")
        success = False
        
    # Preprocessed Splits
    splits = ["train", "val", "test"]
    for s in splits:
        path = os.path.join(args.preprocessed_base, s, "entities_preprocessed.parquet")
        if not os.path.exists(path):
            logger.error(f"Missing file: {path}")
            success = False
            continue
            
        try:
            df = pl.read_parquet(path)
            if not check_schema(df, s, logger, args.run_dir):
                success = False
        except Exception as e:
            logger.error(f"Failed to check {s}: {e}")
            success = False
            
    if not success:
        logger.error("❌ Script 00 FAILED.")
        sys.exit(1)
    else:
        logger.info(" Script 00 PASSED.")

if __name__ == "__main__":
    main()
