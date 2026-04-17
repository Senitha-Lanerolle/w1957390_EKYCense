
import polars as pl
import argparse
import sys
import os
import logging
import time

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "logs", "09_worst_case.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(level=logging.INFO, 
                        format='%(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def check_worst_case(df, df_a, logger, run_dir):
    logger.info("Checking Worst Case Entities (H1)...")
    
    # 1. Longest Names
    longest_n2 = df.sort(pl.col("name_cleaned").str.len_chars(), descending=True).head(10).select(["id", "name_norm", "name_cleaned"])
    logger.info(f"Top 10 Longest Names (N2):\n{longest_n2}")
    
    # 2. Most Aliases
    if df_a is not None:
        most_aliases = df_a.group_by("id").len().sort("len", descending=True).head(10)
        logger.info(f"Top 10 Entities with Most Aliases:\n{most_aliases}")
        
    # Save as MD Sample
    with open(os.path.join(run_dir, "samples", "worst_case_entities.md"), "w") as f:
        f.write("# Worst Case Entities\n\n")
        f.write("## Longest Names\n\n")
        f.write(str(longest_n2))
        if df_a is not None:
             f.write("\n\n## Most Aliases\n\n")
             f.write(str(most_aliases))
             
    return True

def benchmark_throughput(path, logger, run_dir):
    logger.info("Benchmarking Throughput (H2)...")
    start = time.time()
    df = pl.scan_parquet(path).filter(pl.col("schema") == "Person").collect()
    duration = time.time() - start
    
    throughput = df.height / duration
    logger.info(f"Throughput: {throughput:.0f} rows/sec (Read + Filter Person)")
    
    pl.DataFrame([{"operation": "Scan+Filter Person", "rows": df.height, "duration": duration, "throughput": throughput}]).write_csv(os.path.join(run_dir, "tables", "perf_benchmark.csv"))
    
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--preprocessed_base", required=True)
    args = parser.parse_args()
    
    logger = setup_logging(args.run_dir)
    logger.info("Starting Script 09: Worst Case & Performance Checks...")
    
    path_train = os.path.join(args.preprocessed_base, "train", "entities_preprocessed.parquet")
    df_train = pl.read_parquet(path_train)
    
    path_aliases = os.path.join(args.preprocessed_base, "train", "aliases_preprocessed.parquet")
    df_aliases = pl.read_parquet(path_aliases) if os.path.exists(path_aliases) else None
    
    success = True
    if not check_worst_case(df_train, df_aliases, logger, args.run_dir):
        success = False
        
    if not benchmark_throughput(path_train, logger, args.run_dir):
        success = False
        
    if success:
        logger.info(" Script 09 PASSED.")
    else:
        logger.info("❌ Script 09 FAILED.")

if __name__ == "__main__":
    main()
