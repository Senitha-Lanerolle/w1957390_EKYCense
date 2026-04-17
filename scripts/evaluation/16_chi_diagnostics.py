import argparse
import polars as pl
import os
import sys
import logging
import regex as re
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
import torch

def diagnose_chi(run_dir):
    out_dir = os.path.join(run_dir, "tables")
    os.makedirs(out_dir, exist_ok=True)
    
    # Setup Logger
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)

    # 1. Load Preprocessed Aliases targeting CHI
    input_pq = "data/preprocessed/train/aliases_preprocessed.parquet"
    if not os.path.exists(input_pq):
        logger.error("Missing train aliases.")
        sys.exit(1)
        
    df = pl.read_parquet(input_pq)
    df_chi = df.filter(
        (pl.col("script_type") == "CHI") & 
        (pl.col("is_match_candidate") == True) & 
        (pl.col("is_placeholder_name") == False)
    )
    logger.info(f"Available highly-eligible benchmark CHI pool: {df_chi.height}")
    
    # 2. Check Script Detection Confusions / Extract metrics
    def detect_true_han(text):
        if not text: return False
        # Match han script blocks
        return bool(re.search(r'[\p{Han}]', text))

    df_chi = df_chi.with_columns(
        pl.col("alias_cleaned_strict").map_elements(detect_true_han, return_dtype=pl.Boolean).alias("is_true_han_script")
    )
    
    # Profile the Script Detection accuracy & Top queries
    confusions = df_chi.group_by("is_true_han_script").len()
    
    top_chi = df_chi.sort("len", descending=True).head(50)
    top_chi.select(["alias_cleaned", "schema", "len", "is_true_han_script"]).write_csv(os.path.join(out_dir, "chi_script_confusions.csv"))
    logger.info(f"CHI Purity Check:\n{confusions}")

    # 3. Target Query Analysis over full index 
    # Use max sample of 200 or height
    target_sample = df_chi.sample(min(200, df_chi.height), seed=42)
    
    client = QdrantClient("http://localhost:6333")
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer('intfloat/multilingual-e5-base', device=device)
    
    texts = target_sample["alias_cleaned_strict"].to_list()
    targets = target_sample["id"].to_list()
    filters = target_sample["schema"].to_list()
    is_true_han = target_sample["is_true_han_script"].to_list()
    
    prefixed_queries = [f"query: {t}" for t in texts]
    embeddings = model.encode(prefixed_queries, normalize_embeddings=True)
    
    from qdrant_client.http.models import Filter, FieldCondition, MatchValue
    from src.screening.schema_routing import get_schema_top_k
    
    miss_audits = []
    hit_100 = 0
    hit_1 = 0
    
    for j, emb in enumerate(embeddings):
        query_schema = filters[j]
        # Ignore LegalEntity explicitly mapping constraints out of baseline tests
        if query_schema == "LegalEntity":
            continue
            
        f = Filter(must=[FieldCondition(key="schema", match=MatchValue(value=query_schema))])
        
        # Pull schema constraint properly
        schema_limit = get_schema_top_k(query_schema)
        
        # Optional: Add extra CHI bounding topK expansion dynamically in tests
        # schema_limit = min(schema_limit * 2, 500)
        
        res = client.query_points(
            collection_name="ekycense_v3_train_v2",
            query=emb.tolist(),
            limit=schema_limit,
            query_filter=f,
            with_payload=True
        ).points
        
        # Deterministic String distance lexical rerank
        raw_query = texts[j]
        if query_schema in ["Organization", "Company"] and len(res) > 0:
            import rapidfuzz
            def compute_lexical_score(p):
                p_text = p.payload.get("text", "").replace("passage: ", "").strip()
                return rapidfuzz.distance.JaroWinkler.normalized_similarity(raw_query, p_text)
            res.sort(key=compute_lexical_score, reverse=True)

        retrieved_ids = [p.payload.get("entity_id") for p in res]
        t_id = targets[j]
        
        rank = -1
        if t_id in retrieved_ids:
            hit_100 += 1
            rank = retrieved_ids.index(t_id) + 1
            if rank == 1:
                hit_1 += 1
        
        # Audit ALL Target paths returning top 10 splits analyzing True Script bounds
        if rank < 1 or rank > 10:
            top10_snips = [f"Rank:{r+1} ID:{res[r].payload.get('entity_id')} Score:{res[r].score:.3f} Script:{res[r].payload.get('script_type')} Text:{res[r].payload.get('text')}" for r in range(min(10, len(res)))]
            miss_audits.append({
                "query_text": texts[j],
                "target_id": t_id,
                "is_true_han_script": is_true_han[j],
                "query_schema": query_schema,
                "rank_hit": rank,
                "top10_results": str(top10_snips)
            })
            
    # Remove Legal Entities processed internally
    total_valid = len(texts) - texts.count("LegalEntity")
    logger.info(f"CHI Local Diagnostic Recall@100: {hit_100/total_valid:.4f} | Recall@1: {hit_1/total_valid:.4f}")
    
    if miss_audits:
        df_miss = pl.DataFrame(miss_audits)
        df_miss.write_csv(os.path.join(out_dir, "chi_miss_audit.csv"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args()
    diagnose_chi(args.run_dir)
