import argparse
import polars as pl
import os
import sys
import logging
from sentence_transformers import SentenceTransformer
import torch
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "11_eval_recall.log")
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
    parser.add_argument("--batch_size", type=int, default=500)
    args = parser.parse_args()

    out_dir = os.path.join(args.run_dir, "tables")
    os.makedirs(out_dir, exist_ok=True)
    logger = setup_logging(args.run_dir)

    # 1. Load Data
    query_file = os.path.join(out_dir, f"groundtruth_queries_{args.sample_size}.parquet")
    if not os.path.exists(query_file):
        logger.error(f"FAIL: Query file not found: {query_file}")
        sys.exit(1)

    df_q = pl.read_parquet(query_file)
    logger.info(f"Loaded {df_q.height} Ground-Truth Queries")

    # 2. Load Model
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading Model (Device: {device})...")
    model = SentenceTransformer('intfloat/multilingual-e5-base', device=device)

    client = QdrantClient(args.qdrant_url)
    
    # Pre-allocate Results
    hits_1, hits_10, hits_50, hits_100 = 0, 0, 0, 0
    worst_cases = []
    
    # Dictionaries to aggregate
    from collections import defaultdict
    slice_hits = defaultdict(lambda: {"1":0,"10":0,"50":0,"100":0, "total":0})
    schema_hits = defaultdict(lambda: {"1":0,"10":0,"50":0,"100":0, "total":0})
    script_hits = defaultdict(lambda: {"1":0,"10":0,"50":0,"100":0, "total":0})
    score_stats = []

    # Iterate in batches for efficiency
    from tqdm import tqdm
    from src.screening.schema_routing import get_schema_top_k, route_vessel_candidate
    import rapidfuzz
    
    for i in tqdm(range(0, df_q.height, args.batch_size), desc="Evaluating Recall@K"):
        batch = df_q.slice(i, args.batch_size)
        texts = batch["query_text"].to_list()
        targets = batch["target_id"].to_list()
        filters = batch["schema_filter"].to_list()
        scripts = batch["script_type"].to_list()
        ambigs = batch["is_ambiguous_text"].to_list()
        ambigs_count = batch["num_ids_for_text"].to_list()

        # E5 best practice
        prefixed_queries = [f"query: {t}" for t in texts]
        embeddings = model.encode(prefixed_queries, normalize_embeddings=True)

        for j, emb in enumerate(embeddings):
            raw_query = texts[j]
            query_schema = filters[j]
            schema_limit = get_schema_top_k(query_schema)
            f = Filter(must=[FieldCondition(key="schema", match=MatchValue(value=query_schema))])
            
            is_identifier_route = False
            identifier_val = None
            if query_schema == "Vessel":
                route_res = route_vessel_candidate(raw_query)
                if route_res["route"] == "identifier":
                    is_identifier_route = True
                    identifier_val = route_res["value"]
                    
            res = []
            if is_identifier_route:
                # 1. Exact lookup bypassing vector semantic bottlenecks
                scroll_res = client.scroll(
                    collection_name=args.qdrant_collection,
                    scroll_filter=Filter(
                        must=[FieldCondition(key="schema", match=MatchValue(value=query_schema))],
                        should=[
                            FieldCondition(key="text", match=MatchValue(value=f"passage: {raw_query}")),
                            FieldCondition(key="text", match=MatchValue(value=f"passage: {raw_query.lower()}")),
                            FieldCondition(key="text", match=MatchValue(value=f"passage: {identifier_val}")),
                            FieldCondition(key="text", match=MatchValue(value=f"passage: {identifier_val.lower()}"))
                        ]
                    ),
                    limit=schema_limit,
                    with_payload=True
                )[0]
                
                class MockPoint:
                    def __init__(self, payload, score):
                        self.payload = payload
                        self.score = score
                res = [MockPoint(p.payload, 1.0) for p in scroll_res]
                
            # Fallback or Semantic Vector Default
            if not res:
                res = client.query_points(
                    collection_name=args.qdrant_collection,
                    query=emb.tolist(),
                    limit=schema_limit,
                    query_filter=f,
                    with_payload=True
                ).points

            # Optional Documented lexical rerank to pull up poor organizational or string matching returns natively
            if query_schema in ["Organization", "Company", "Vessel"] and len(res) > 0:
                def compute_lexical_score(p):
                    p_text = p.payload.get("text", "").replace("passage: ", "").strip()
                    return rapidfuzz.distance.JaroWinkler.normalized_similarity(raw_query, p_text)
                
                # Sort strictly by lexical similarity for operational baseline
                res.sort(key=compute_lexical_score, reverse=True)

            retrieved_ids = [p.payload.get("entity_id") for p in res]
            retrieved_scores = [p.score for p in res]
            
            t_id = targets[j]
            t_schema = filters[j]
            t_script = scripts[j]
            t_ambig = str(ambigs[j])
            
            # Compute Ranks
            rank = -1
            if t_id in retrieved_ids:
                rank = retrieved_ids.index(t_id) + 1
                
            hit1 = 1 if 0 < rank <= 1 else 0
            hit10 = 1 if 0 < rank <= 10 else 0
            hit50 = 1 if 0 < rank <= 50 else 0
            hit100 = 1 if 0 < rank <= 100 else 0
            
            # Global
            hits_1 += hit1
            hits_10 += hit10
            hits_50 += hit50
            hits_100 += hit100
            
            # Slices
            for d, k in [(slice_hits, t_ambig), (schema_hits, t_schema), (script_hits, t_script)]:
                d[k]["1"] += hit1
                d[k]["10"] += hit10
                d[k]["50"] += hit50
                d[k]["100"] += hit100
                d[k]["total"] += 1
                
            # Score Dists
            if res:
                score_stats.append({
                    "target_id": t_id,
                    "schema": t_schema,
                    "script": t_script,
                    "is_ambiguous": ambigs[j],
                    "top1_score": retrieved_scores[0],
                    "top10_min": min(retrieved_scores[:10]) if len(retrieved_scores)>=10 else min(retrieved_scores),
                    "top10_max": max(retrieved_scores[:10]) if len(retrieved_scores)>0 else 0.0,
                    "top100_min": min(retrieved_scores),
                    "top100_max": max(retrieved_scores),
                    "candidate_count_returned": len(retrieved_ids)
                })
                
            # Worst cases (Not found in Top 100)
            if hit100 == 0:
                top5_snips = [f"ID:{res[r].payload.get('entity_id')} Score:{res[r].score:.3f} Type:{res[r].payload.get('type')} Text:{res[r].payload.get('text')}" for r in range(min(5, len(res)))]
                worst_cases.append({
                    "query_text": texts[j],
                    "target_id": t_id,
                    "schema_filter": t_schema,
                    "script_type": t_script,
                    "is_ambiguous_text": ambigs[j],
                    "num_ids_for_text": ambigs_count[j],
                    "top5_results": str(top5_snips)
                })

    # Save Summaries
    total = df_q.height
    summ = pl.DataFrame({
        "Slice": ["Global"],
        "Total_Queries": [total],
        "Recall@1": [hits_1/total],
        "Recall@10": [hits_10/total],
        "Recall@50": [hits_50/total],
        "Recall@100": [hits_100/total]
    })
    summ.write_csv(os.path.join(out_dir, "recall_at_k_summary.csv"))

    def df_from_dict(d, cat_name):
        rows = []
        for k, v in d.items():
            if v["total"] > 0:
                rows.append({
                    cat_name: k,
                    "Total": v["total"],
                    "Recall@1": v["1"]/v["total"],
                    "Recall@10": v["10"]/v["total"],
                    "Recall@50": v["50"]/v["total"],
                    "Recall@100": v["100"]/v["total"]
                })
        return pl.DataFrame(rows)

    df_from_dict(slice_hits, "is_ambiguous").write_csv(os.path.join(out_dir, "recall_by_ambiguity.csv"))
    df_from_dict(schema_hits, "schema").write_csv(os.path.join(out_dir, "recall_by_schema.csv"))
    df_from_dict(script_hits, "script_type").write_csv(os.path.join(out_dir, "recall_by_script.csv"))
    
    pl.DataFrame(score_stats).write_csv(os.path.join(out_dir, "candidate_stats.csv"))
    
    if worst_cases:
        pl.DataFrame(worst_cases).write_csv(os.path.join(out_dir, "worst_case_queries.csv"))
    else:
        pl.DataFrame(schema={"query_text": pl.Utf8, "target_id": pl.Utf8, "schema_filter": pl.Utf8, "script_type": pl.Utf8, "is_ambiguous_text": pl.Boolean, "num_ids_for_text": pl.Int64, "top5_results": pl.Utf8}).write_csv(os.path.join(out_dir, "worst_case_queries.csv"))

    logger.info(f" Recall@100 (Global): {hits_100/total:.4f}")
    logger.info(f"Misses (Not in Top 100): {len(worst_cases)}")
    logger.info("Evaluation Complete. All tables saved.")

if __name__ == "__main__":
    main()
