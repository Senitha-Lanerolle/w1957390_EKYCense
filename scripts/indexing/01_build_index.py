
import polars as pl
import argparse
import sys
import os
import logging
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
import torch
import numpy as np
import regex as re
import warnings
import json
import time

# Suppress urllib3 Warning on MacOS
warnings.filterwarnings("ignore", category=UserWarning, module="urllib3")
warnings.filterwarnings("ignore", message="urllib3 v.* only supports OpenSSL.*")

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "indexing.log")
    logging.basicConfig(level=logging.INFO, 
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def detect_script(text):
    if not text: return "UNK"
    if re.search(r'\p{IsCyrillic}', text): return "CYR"
    if re.search(r'\p{IsArabic}', text): return "ARA"
    if re.search(r'\p{IsHan}', text): return "CHI"
    if re.search(r'\p{IsLatin}', text): return "LAT"
    return "OTH"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entities", required=True)
    parser.add_argument("--aliases_raw", required=True)
    parser.add_argument("--qdrant_url", default="http://localhost:6333", help="URL to Qdrant server")
    parser.add_argument("--collection", default="ekycense_v3_train_v2")
    parser.add_argument("--recreate", action="store_true", help="Force recreate the collection")
    parser.add_argument("--start_offset", type=int, default=0, help="Row index to resume from")
    parser.add_argument("--limit", type=int, default=None, help="Sample N rows for a small test collection")
    parser.add_argument("--log_dir", default="reports/indexing/logs")
    args = parser.parse_args()
    
    logger = setup_logging(args.log_dir)
    logger.info("Starting Phase 6: Indexing")
    
    try:
        # 1. Init Dependencies
        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading Model (Device: {device})...")
        model = SentenceTransformer('intfloat/multilingual-e5-base', device=device)
        
        logger.info(f"Initializing Qdrant at {args.qdrant_url}...")
        client = QdrantClient(url=args.qdrant_url, timeout=120)
        
        # 2. Recreate Collection
        if args.start_offset == 0:
            if client.collection_exists(args.collection):
                if args.recreate:
                    client.delete_collection(args.collection)
                    logger.info("Deleted existing collection (--recreate).")
                    client.create_collection(
                        collection_name=args.collection,
                        vectors_config=VectorParams(size=768, distance=Distance.COSINE)
                    )
                    logger.info("Created new collection.")
                else:
                    logger.info(f"Collection {args.collection} exists. Appending to it.")
            else:
                client.create_collection(
                    collection_name=args.collection,
                    vectors_config=VectorParams(size=768, distance=Distance.COSINE)
                )
                logger.info("Created new collection.")
        else:
            logger.info(f"Resuming upload from index {args.start_offset}. Skipping collection reset.")
        
        # 3. Load Data with V3 Schemas and Filters
        logger.info("Loading Data...")
        
        ents = pl.read_parquet(args.entities).filter(
            pl.col("is_placeholder_name") == False
        ).select(["id", "name_cleaned_strict", "schema", "script_type", "dataset"])
        
        ali = pl.read_parquet(args.aliases_raw).filter(
            (pl.col("is_placeholder_name") == False) & 
            (pl.col("is_match_candidate") == True)
        ).select(["id", "alias_cleaned_strict", "schema", "script_type"])
        
        # 4. Prepare Batches
        # Primary Names
        df_prim = ents.select([
            pl.col("id"),
            pl.col("name_cleaned_strict").alias("text"),
            pl.lit("primary").alias("type"),
            pl.col("schema"),
            pl.col("script_type"),
            pl.col("dataset")
        ]).filter(pl.col("text").is_not_null())
        
        # Aliases
        logger.info("Preparing Aliases...")
        ali_joined = ali.join(ents.select(["id", "dataset"]), on="id", how="left").select([
            pl.col("id"),
            pl.col("alias_cleaned_strict").alias("text"),
            pl.lit("alias").alias("type"),
            pl.col("schema"),
            pl.col("script_type"),
            pl.col("dataset")
        ]).filter(pl.col("text").is_not_null())
        
        # Combine
        combined = pl.concat([df_prim, ali_joined])
        
        # Index Hygiene
        logger.info("Applying Index Hygiene exclusions (URL/Hash drops)...")
        combined = combined.filter(
            (pl.col("text").str.len_chars() > 2) &
            (~pl.col("text").str.starts_with("http")) &
            (~pl.col("text").str.starts_with("www")) &
            (~pl.col("text").str.contains(r"^[a-f0-9]{26,}$")) &
            (~pl.col("text").str.contains(r"^bc1[a-zA-Z0-9]{25,}$"))
        )

        if args.limit and args.limit > 0:
            logger.info(f"Sampling {args.limit} rows for fast iteration...")
            # For a small test, sample across the distribution
            if combined.height > args.limit:
                combined = combined.sample(n=args.limit, seed=42)
                
        # E5 Prefix Appending
        combined = combined.with_columns(
            (pl.lit("passage: ") + pl.col("text")).alias("text")
        )
        
        # Unique check? 
        # A name can be both primary and alias? Yes.
        # Duplicate text vectors? Qdrant allows. 
        # But we want to avoid re-embedding same text if possible?
        # For simplicity in this script, we just embed all (row-based).
        
        total_rows = combined.height
        logger.info(f"Total Vectors to Index: {total_rows}")
        
        # 5. Batch Upsert
        batch_size = 2000 # Safe for MPS/Memory
        
        # Convert to python list for iteration (or use slice)
        # Polars iter_rows is slow. Use slice in loop.
        
        for i in range(args.start_offset, total_rows, batch_size):
            slice_df = combined.slice(i, batch_size)
            texts = slice_df["text"].to_list()
            ids = slice_df["id"].to_list()
            types = slice_df["type"].to_list()
            datasets = slice_df["dataset"].to_list()
            
            # Texts already prefixed with "passage: "
            # Embed
            embeddings = model.encode(texts, normalize_embeddings=True)
            
            # Prepare Points
            points = []
            for j, emb in enumerate(embeddings):
                # Script detection
                s_type = detect_script(texts[j])
                
                # Qdrant ID: Must be Int or UUID. 
                # Our entities are String IDs. Using UUID v5 based on (id + text)?
                # Or just let Qdrant assign UUID? 
                # If we let Qdrant assign, we lose easy dedupe.
                # Construct a UUID from (entity_id + text + type)
                import uuid
                # Namespace
                ns = uuid.NAMESPACE_DNS
                point_id = str(uuid.uuid5(ns, f"{ids[j]}_{texts[j]}_{types[j]}"))
                
                payload = {
                    "entity_id": ids[j],
                    "text": texts[j],
                    "type": types[j],
                    "text_source": types[j],
                    "schema": slice_df["schema"].to_list()[j],
                    "script": slice_df["script_type"].to_list()[j],
                    "script_type": slice_df["script_type"].to_list()[j],
                    "dataset": datasets[j][0] if datasets[j] else None
                }
                
                
                points.append(PointStruct(id=point_id, vector=emb.tolist(), payload=payload))
            
            # Robust Upsert with Exponential Backoff
            max_retries = 5
            for attempt in range(max_retries):
                try:
                    client.upsert(collection_name=args.collection, points=points)
                    break
                except Exception as e:
                    if attempt < max_retries - 1:
                        sleep_time = 2 ** attempt
                        logger.warning(f"Upsert timeout/error: {e}. Retrying batch in {sleep_time}s... (Attempt {attempt+1}/{max_retries})")
                        time.sleep(sleep_time)
                    else:
                        logger.error(f"FATAL: Failed to upsert batch at index {i} after {max_retries} attempts.")
                        raise e
            
            if i % 10000 == 0:
                logger.info(f"Indexed {i}/{total_rows} vectors...")
                
        logger.info(f" Indexing Complete. Total {total_rows} source text rows processed.")
        
        # END OF SCRIPT VERIFICATION
        logger.info("\n==================================================")
        logger.info("QDRANT VERIFICATION HOOK")
        logger.info("==================================================")
        collection_info = client.get_collection(args.collection)
        logger.info(f"Loaded Collection: {args.collection}")
        logger.info(f"Points Count: {collection_info.points_count}")
        logger.info(f"Vector Dimension: {collection_info.config.params.vectors.size}")
        
        sample_points = client.scroll(
            collection_name=args.collection,
            limit=3,
            with_payload=True,
            with_vectors=False
        )[0]
        
        logger.info("\n--- payload samples ---")
        for point in sample_points:
             logger.info(f"ID: {point.id}")
             logger.info(f"Payload: {json.dumps(point.payload, indent=2)}")
             logger.info("--------------------")

    except Exception as e:
        import traceback
        logger.error(f"Failed: {e}")
        logger.error(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    main()
