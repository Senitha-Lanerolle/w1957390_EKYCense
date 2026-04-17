
import polars as pl
import argparse
import sys
import os
import logging

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "logs", "11_final_audit.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(level=logging.INFO, 
                        format='%(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def check_placeholder_leakage(ents, ali, logger):
    logger.info("Checking Placeholder Consistency...")
    
    # 1. Alias Positive Pairs
    # Join ents and ali to see pairs
    pairs = ali.join(ents.select(["id", "name_cleaned_strict", "is_placeholder_name"]), on="id", how="inner", suffix="_ent")
    
    # Garbage Pairs: Either Entity is placeholder OR Alias is placeholder
    garbage_mask = (pl.col("is_placeholder_name") | pl.col("is_placeholder_name_ent"))
    garbage_pairs = pairs.filter(garbage_mask).height
    total_pairs = pairs.height
    
    logger.info(f"  Flagged Garbage Positive Pairs: {garbage_pairs} ({garbage_pairs/total_pairs:.4%})")
    
    if garbage_pairs > 0:
        sample = pairs.filter(garbage_mask).head(5).select(["id", "name_cleaned_strict", "alias_cleaned_strict"])
        logger.info(f"  Sample Garbage Pairs:\n{sample}")
    
    # Check if any is_placeholder_name=False but name is in top collisions (undetected)
    # We already have a stoplist, but let's check for new ones.
    top_others = pairs.filter(~garbage_mask).group_by("alias_cleaned_strict").len().sort("len", descending=True).head(5)
    logger.info(f"  Top Non-Flagged Aliases (Freq):\n{top_others}")

def check_multilingual_integrity(ents, logger):
    logger.info("Checking Multilingual Integrity...")
    
    # Cyrillic Sample
    cyr = ents.filter(pl.col("script_type") == "CYR").head(5)
    for row in cyr.to_dicts():
        logger.info(f"  CYR: {row['name_norm']} -> {row['name_cleaned_strict']}")
        if len(row['name_cleaned_strict']) < 2:
            logger.warning(f"   Potential over-stripping for {row['name_norm']}")

def check_schema_integrity(ents, logger):
    logger.info("Checking Schema/DOB Integrity...")
    non_person = ents.filter(~pl.col("schema").is_in(["Person"]))
    has_dob = non_person.filter(pl.col("dob_precision") != "Unknown").height
    
    if has_dob > 0:
        logger.error(f"❌ Found {has_dob} non-person entities with DOB info!")
    else:
        logger.info("  Verified: 0 Vessel/Aircraft/Org entities have DOB info.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--preprocessed_base", required=True)
    args = parser.parse_args()
    
    logger = setup_logging(args.run_dir)
    logger.info("Starting Script 11: Final System Certification & Integrity Check...")
    
    # Load Train (Primary Audit Set)
    path_ents = os.path.join(args.preprocessed_base, "train", "entities_preprocessed.parquet")
    path_ali = os.path.join(args.preprocessed_base, "train", "aliases_preprocessed.parquet")
    
    ents = pl.read_parquet(path_ents)
    ali = pl.read_parquet(path_ali)
    
    check_placeholder_leakage(ents, ali, logger)
    check_multilingual_integrity(ents, logger)
    check_schema_integrity(ents, logger)
    
    logger.info(" Final Audit Complete.")

if __name__ == "__main__":
    main()
