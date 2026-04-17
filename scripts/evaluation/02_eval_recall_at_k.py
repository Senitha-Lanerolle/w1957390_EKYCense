import argparse
import polars as pl
import os
import sys
import logging
import torch
import numpy as np
import time
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "02_eval_recall.log")
    logging.basicConfig(level=logging.INFO, 
                        format='%(asctime)s - %(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qdrant_url", default="http://localhost:6333")
    parser.add_argument("--collection", default="ekycense_v3_train_test10k")
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args()

    out_dir = os.path.join(args.run_dir, "retrieval_correctness")
    os.makedirs(out_dir, exist_ok=True)
    logger = setup_logging(out_dir)

    # Load Queries
    queries_path = os.path.join(out_dir, "groundtruth_queries_10k.parquet")
    if not os.path.exists(queries_path):
        logger.error(f"FAIL: {queries_path} not found.")
        sys.exit(1)
        
    df_q = pl.read_parquet(queries_path)
    logger.info(f"Loaded {df_q.height} Ground-Truth Queries")

    # Connect to Qdrant & Model
    client = QdrantClient(url=args.qdrant_url)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading Model (Device: {device})...")
    model = SentenceTransformer('intfloat/multilingual-e5-base', device=device)

    # Results Store
    results = []
    worst_cases = []

    # Prepare batch execution (MPS handles large batches, but we do 500 for safety)
    batch_size = 500
    texts = df_q["query_text"].to_list()
    target_ids = df_q["target_id"].to_list()
    schemas = df_q["schema_filter"].to_list()
    scripts = df_q["script_type"].to_list()
    is_ambig = df_q["is_ambiguous_text"].to_list()

    logger.info("Executing Qdrant Recall Evaluations...")
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Eval Batches"):
        batch_texts = texts[i:i+batch_size]
        batch_targets = target_ids[i:i+batch_size]
        batch_schemas = schemas[i:i+batch_size]
        batch_scripts = scripts[i:i+batch_size]
        batch_ambig = is_ambig[i:i+batch_size]

        # 1. Embed with E5 Query Prefix
        prefixed_texts = [f"query: {t}" for t in batch_texts]
        embs = model.encode(prefixed_texts, normalize_embeddings=True)

        # 2. Query Qdrant
        for j, emb in enumerate(embs):
            idx = i + j
            tschema = batch_schemas[j]
            t_id = batch_targets[j]
            
            # MANDATORY SCHEMA FILTER
            q_filter = models.Filter(
                must=[models.FieldCondition(key="schema", match=models.MatchValue(value=tschema))]
            )

            res = client.query_points(
                collection_name=args.collection,
                query=emb.tolist(),
                limit=100,
                with_payload=True, # We only need payload to fetch the mapped Entity ID
                query_filter=q_filter
            )

            # Hit evaluation
            returned_ids = [r.payload.get("entity_id") for r in res.points]
            
            hit_1 = 1 if returned_ids[:1] and t_id in returned_ids[:1] else 0
            hit_10 = 1 if returned_ids[:10] and t_id in returned_ids[:10] else 0
            hit_50 = 1 if returned_ids[:50] and t_id in returned_ids[:50] else 0
            hit_100 = 1 if returned_ids[:100] and t_id in returned_ids[:100] else 0

            results.append({
                "target_id": t_id,
                "schema": tschema,
                "script": batch_scripts[j],
                "is_ambiguous": batch_ambig[j],
                "hit_at_1": hit_1,
                "hit_at_10": hit_10,
                "hit_at_50": hit_50,
                "hit_at_100": hit_100
            })

            # Save worst cases
            if hit_100 == 0:
                top_3 = res.points[:3] if res.points else []
                top_contexts = [f"Rank{rank+1}({r.payload.get('entity_id')}|s={r.score:.3f})" for rank, r in enumerate(top_3)]
                
                worst_cases.append({
                    "query_text": batch_texts[j],
                    "target_id": t_id,
                    "schema": tschema,
                    "script": batch_scripts[j],
                    "top_returned": " | ".join(top_contexts)
                })

    df_res = pl.DataFrame(results)
    
    # Global Recall
    global_r1 = df_res["hit_at_1"].mean()
    global_r10 = df_res["hit_at_10"].mean()
    global_r50 = df_res["hit_at_50"].mean()
    global_r100 = df_res["hit_at_100"].mean()
    
    summ = pl.DataFrame([{
        "Slice": "Global",
        "Total_Queries": df_res.height,
        "Recall@1": global_r1,
        "Recall@10": global_r10,
        "Recall@50": global_r50,
        "Recall@100": global_r100
    }])
    summ.write_csv(os.path.join(out_dir, "recall_at_k_summary.csv"))
    
    # Slices
    def compute_slice(group_col, out_name):
        sliced = df_res.group_by(group_col).agg([
            pl.len().alias("Total_Queries"),
            pl.col("hit_at_1").mean().alias("Recall@1"),
            pl.col("hit_at_10").mean().alias("Recall@10"),
            pl.col("hit_at_50").mean().alias("Recall@50"),
            pl.col("hit_at_100").mean().alias("Recall@100")
        ]).sort("Total_Queries", descending=True)
        sliced.write_csv(os.path.join(out_dir, out_name))
        return sliced

    compute_slice("schema", "recall_slices_by_schema.csv")
    compute_slice("script", "recall_slices_by_script.csv")
    compute_slice("is_ambiguous", "recall_slices_by_ambiguity.csv")
    
    if worst_cases:
        pl.DataFrame(worst_cases).write_csv(os.path.join(out_dir, "worst_case_queries.csv"))
    else:
        # Dummy write so file exists
        pl.DataFrame(schema={"query_text": pl.Utf8, "target_id": pl.Utf8, "schema": pl.Utf8, "script": pl.Utf8, "top_returned": pl.Utf8}).write_csv(os.path.join(out_dir, "worst_case_queries.csv"))

    logger.info(f" Recall@100 (Global): {global_r100:.4f}")
    logger.info(f"Misses (Not in Top 100): {len(worst_cases)}")
    logger.info("Evaluation Complete. Results saved.")

if __name__ == "__main__":
    main()
