import argparse
import polars as pl
import os
import sys
import logging
from qdrant_client import QdrantClient
import os
import sys
import logging

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "01_groundtruth.log")
    logging.basicConfig(level=logging.INFO, 
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--qdrant_url", default="http://localhost:6333")
    parser.add_argument("--qdrant_collection", default="ekycense_v3_train_test10k")
    args = parser.parse_args()

    out_dir = os.path.join(args.run_dir, "retrieval_correctness")
    os.makedirs(out_dir, exist_ok=True)

    logger = setup_logging(out_dir)
    logger.info("Starting Phase B1: Generating Ground-Truth Queries")

    # Fetch Guaranteed Present IDs from Qdrant
    logger.info(f"Fetching valid target IDs from Qdrant Collection: {args.qdrant_collection}")
    client = QdrantClient(url=args.qdrant_url)
    valid_ids = set()
    offset = None
    while True:
        res, next_offset = client.scroll(
            collection_name=args.qdrant_collection,
            limit=5000,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )
        for p in res:
            valid_ids.add(p.payload.get("entity_id"))
        offset = next_offset
        if offset is None:
            break
            
    logger.info(f"Loaded {len(valid_ids)} Guaranteed Present Entities from Qdrant")

    # Load Aliases and Entities
    logger.info("Loading Parquet sources...")
    try:
        ali = pl.read_parquet("data/preprocessed/train/aliases_preprocessed.parquet")
        ents = pl.read_parquet("data/preprocessed/train/entities_preprocessed.parquet")
    except Exception as e:
        logger.error(f"Failed to load parquet data: {e}")
        sys.exit(1)

    # Filter Valid Match Candidates
    ali_filtered = ali.filter(
        (pl.col("is_placeholder_name") == False) & 
        (pl.col("is_match_candidate") == True) &
        (pl.col("id").is_in(list(valid_ids)))
    )

    # Select our baseline columns
    df_q = ali_filtered.select([
        pl.col("id").alias("target_id"),
        pl.col("alias_cleaned_strict").alias("query_text"),
        pl.col("schema").alias("schema_filter"),
        pl.col("script_type")
    ]).drop_nulls(subset=["query_text"])

    logger.info(f"Initial valid aliases count: {df_q.height}")

    # Ambiguity Analysis (Count target_ids sharing the identical query text)
    ambiguity_counts = df_q.group_by("query_text").agg(
        pl.col("target_id").n_unique().alias("num_ids_for_text")
    )
    
    df_q = df_q.join(ambiguity_counts, on="query_text", how="left")
    df_q = df_q.with_columns(
        (pl.col("num_ids_for_text") > 1).alias("is_ambiguous_text"),
        pl.lit("alias").alias("text_source")
    )

    logger.info(f"Ambiguity Stats - Unique Queries: {ambiguity_counts.height}, Ambiguous: {ambiguity_counts.filter(pl.col('num_ids_for_text') > 1).height}")

    # Stratified Sampling: 10k Target with ~10-20% ambiguity if possible
    target_k = 10000
    if df_q.height < target_k:
        logger.warning(f"Available queries ({df_q.height}) is less than target ({target_k}). Using all.")
        sampled = df_q
    else:
        # Separate Ambiguous vs Unambiguous
        df_ambig = df_q.filter(pl.col("is_ambiguous_text") == True)
        df_unamb = df_q.filter(pl.col("is_ambiguous_text") == False)
        
        ambig_target = int(target_k * 0.15)
        ambig_actual = min(df_ambig.height, ambig_target)
        unamb_target = target_k - ambig_actual
        
        # Sample stratifying roughly by schema if necessary, or just random
        if ambig_actual > 0:
            s_ambig = df_ambig.sample(n=ambig_actual, seed=42)
            s_unamb = df_unamb.sample(n=unamb_target, seed=42)
            sampled = pl.concat([s_ambig, s_unamb])
        else:
            sampled = df_q.sample(n=target_k, seed=42)

    logger.info(f"Final ground-truth query set size: {sampled.height}")
    
    out_file = os.path.join(out_dir, "groundtruth_queries_10k.parquet")
    sampled.write_parquet(out_file)
    logger.info(f"Saved to: {out_file}")

if __name__ == "__main__":
    main()
