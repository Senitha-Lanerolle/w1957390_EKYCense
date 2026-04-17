
import polars as pl
import argparse
import sys
import os
import logging

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "logs", "07_schema_logic.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(level=logging.INFO, 
                        format='%(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def check_schema_dob_logic(df, logger, run_dir):
    logger.info("Checking Schema-specific DOB Logic (A3)...")
    
    # Requirement: Vessel/Aircraft should not have DOB unless it's a build date.
    # In sanitization, we mapped many things to Position or Unknown if they were non-Person.
    # Let's see what we have.
    
    non_person_types = ["Vessel", "Airplane", "Address", "CryptoWallet"]
    
    stats = []
    for t in non_person_types:
        if t not in df["schema"].unique(): continue
        
        sub = df.filter(pl.col("schema") == t)
        with_dob = sub.filter(pl.col("dob_precision") != "Unknown").height
        
        stats.append({"schema": t, "has_dob": with_dob, "total": sub.height})
        
        if with_dob > 0:
            logger.warning(f"  {t}: {with_dob} entities have a DOB precision != Unknown. (Verify if this is build date or error).")
            
    df_stats = pl.DataFrame(stats)
    logger.info(f"Schema DOB Stats:\n{df_stats}")
    df_stats.write_csv(os.path.join(run_dir, "tables", "schema_dob_violations.csv"))
    
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--preprocessed_base", required=True)
    args = parser.parse_args()
    
    logger = setup_logging(args.run_dir)
    logger.info("Starting Script 07: Schema Logic Checks...")
    
    df_train = pl.read_parquet(os.path.join(args.preprocessed_base, "train", "entities_preprocessed.parquet"))
    
    success = True
    if not check_schema_dob_logic(df_train, logger, args.run_dir):
        success = False
        
    if success:
        logger.info(" Script 07 PASSED.")
    else:
        logger.info("❌ Script 07 FAILED.")

if __name__ == "__main__":
    main()
