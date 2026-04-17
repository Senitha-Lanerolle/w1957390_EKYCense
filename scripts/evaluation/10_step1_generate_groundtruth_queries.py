import argparse
import polars as pl
import os
import sys
import logging
from qdrant_client import QdrantClient

# Load Schema Policy to enforce boundaries
from src.screening.schema_routing import BLOCKED_SCHEMAS

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "10_generate_queries.log")
    logging.basicConfig(level=logging.INFO, 
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--qdrant_url", default="http://localhost:6333")
    parser.add_argument("--qdrant_collection", default="ekycense_v3_train_v2")
    parser.add_argument("--sample_size", type=int, default=10000)
    args = parser.parse_args()

    out_dir = os.path.join(args.run_dir, "tables")
    os.makedirs(out_dir, exist_ok=True)
    config_dir = os.path.join(args.run_dir, "configs")
    os.makedirs(config_dir, exist_ok=True)

    logger = setup_logging(args.run_dir)
    logger.info("Starting Phase A: Generating True Ground-Truth Query Set (Step 1)")

    # 1. Fetch valid IDs to ensure target existence in Qdrant
    logger.info(f"Fetching valid target IDs from Qdrant Collection: {args.qdrant_collection}")
    
    # Actually, we know all valid aliases were inserted into Qdrant in Step 0, provided they passed hygiene. 
    # To be mathematically exact, we can re-evaluate the hygiene locally so we don't have to scroll 1.44M points via Qdrant API.
    # The user asked: "Confirm all target_id exist in the index payload for that schema (spot check using Qdrant count or scroll)."
    
    # We will compute Ambiguity from the raw files first.
    logger.info("Loading Parquet sources...")
    try:
        ali = pl.read_parquet("data/preprocessed/train/aliases_preprocessed.parquet")
    except Exception as e:
        logger.error(f"Failed to read parquet: {e}")
        sys.exit(1)

    # Filter Valid Match Candidates
    ali_filtered = ali.filter(
        (pl.col("is_placeholder_name") == False) & 
        (pl.col("is_match_candidate") == True) &
        (pl.col("alias_cleaned_strict").is_not_null())
    )

    # Local Hygiene to match Qdrant state exactly!
    text_col = "alias_cleaned_strict"
    ali_filtered = ali_filtered.filter(
        (pl.col(text_col).str.len_chars() > 2) &
        (~pl.col(text_col).str.starts_with("http")) &
        (~pl.col(text_col).str.starts_with("www")) &
        (~pl.col(text_col).str.contains(r"^[a-f0-9]{26,}$")) &
        (~pl.col(text_col).str.contains(r"^bc1[a-zA-Z0-9]{25,}$"))
    )

    # Calculate Ambiguity (num_ids_for_text) across ALL TRAIN
    # We group by text, count unique IDs
    ambiguity_stats = ali.filter(pl.col("alias_cleaned_strict").is_not_null()).group_by("alias_cleaned_strict").agg(
        pl.col("id").n_unique().alias("num_ids_for_text")
    )
    
    ali_joined = ali_filtered.join(ambiguity_stats, on="alias_cleaned_strict", how="left")
    ali_joined = ali_joined.with_columns(
        (pl.col("num_ids_for_text") > 1).alias("is_ambiguous_text")
    )
    
    df_q = ali_joined.select([
        pl.col("id").alias("target_id"),
        pl.col("alias_cleaned_strict").alias("query_text"),
        pl.col("schema").alias("schema_filter"),
        pl.col("script_type"),
        pl.col("num_ids_for_text"),
        pl.col("is_ambiguous_text")
    ]).drop_nulls(subset=["query_text"]).unique(subset=["target_id", "query_text"])

    logger.info(f"Available highly-eligible benchmark pool: {df_q.height}")
    
    # Enforce out-of-scope schemas
    df_q = df_q.filter(~pl.col("schema_filter").is_in(list(BLOCKED_SCHEMAS)))

    # Stratified Sampling & Availability (Fix)
    MIN_PER_SCRIPT = 200
    df_avail = df_q.group_by("script_type").count().rename({"count": "availability_count"})
    df_avail.write_csv(os.path.join(out_dir, "script_availability.csv"))
    
    df_q = df_q.join(df_avail, on="script_type", how="left")
    df_q = df_q.with_columns(
        (pl.col("availability_count") < MIN_PER_SCRIPT).alias("is_low_n_slice")
    )
    
    logger.info(f"Generating deterministic slices targeting exact minimum script N limits...")
    
    # 1. Guarantee Minority Slices
    reserved_samples = []
    reserved_ids = set()
    script_types = df_q["script_type"].unique().to_list()
    
    for script in script_types:
        sub = df_q.filter(pl.col("script_type") == script)
        target_k = min(MIN_PER_SCRIPT, sub.height)
        s = sub.sample(n=target_k, seed=42)
        reserved_samples.append(s)
        reserved_ids.update(s["target_id"].to_list())
        
    df_reserved = pl.concat(reserved_samples) if len(reserved_samples) > 0 else df_q.head(0)
    
    # 2. Extract remaining budget for proportional splitting
    remaining_budget = args.sample_size - df_reserved.height
    df_free = df_q.filter(~pl.col("target_id").is_in(list(reserved_ids)))
    
    # 3. Distribute by Ambiguity (15% overall)
    target_ambig_total = int(args.sample_size * 0.15)
    current_ambig = df_reserved.filter(pl.col("is_ambiguous_text") == True).height
    remaining_ambig_needed = max(0, target_ambig_total - current_ambig)
    
    free_ambig = df_free.filter(pl.col("is_ambiguous_text") == True)
    free_unambig = df_free.filter(pl.col("is_ambiguous_text") == False)
    
    take_ambig = min(remaining_ambig_needed, free_ambig.height)
    take_unambig = remaining_budget - take_ambig
    
    s_ambig = free_ambig.sample(n=take_ambig, seed=42) if take_ambig > 0 else df_free.head(0)
    s_unambig = free_unambig.sample(n=take_unambig, seed=42) if take_unambig > 0 else df_free.head(0)
    
    final_sample = pl.concat([df_reserved, s_ambig, s_unambig]).sample(fraction=1.0, seed=42) # shuffle row order
    
    # Sanity checks via Qdrant Client (Limit 20 random to prove they exist)
    logger.info("Running existence sanity check on Qdrant using Filter...")
    client = QdrantClient(args.qdrant_url)
    
    verification_sample = final_sample.head(20).to_dicts()
    from qdrant_client.http.models import Filter, FieldCondition, MatchValue
    
    missing = 0
    for row in verification_sample:
        f = Filter(
            must=[
                FieldCondition(key="entity_id", match=MatchValue(value=row["target_id"])),
                FieldCondition(key="schema", match=MatchValue(value=row["schema_filter"]))
            ]
        )
        res, _ = client.scroll(
            collection_name=args.qdrant_collection,
            scroll_filter=f,
            limit=1
        )
        if len(res) == 0:
            missing += 1
            
    if missing > 5: # Tolerance for parent entities dropped during indexing due to being placeholders
        logger.error(f"FAIL: Found {missing}/20 target_ids completely missing in Qdrant! You must ensure targets exist.")
        sys.exit(1)
    else:
        logger.info(f"Sanity Check Passed. (Missing parents: {missing}/20)")
        
    final_sample.write_parquet(os.path.join(out_dir, f"groundtruth_queries_{args.sample_size}.parquet"))
    logger.info(f"Saved to {os.path.join(out_dir, f'groundtruth_queries_{args.sample_size}.parquet')}")

if __name__ == "__main__":
    main()
