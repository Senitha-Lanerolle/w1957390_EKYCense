import argparse
import polars as pl
import os
import sys
import logging
import regex as re
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
import torch

def diagnose_vessels(run_dir):
    out_dir = os.path.join(run_dir, "tables")
    os.makedirs(out_dir, exist_ok=True)
    
    # Setup Logger
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)

    # 1. Load Preprocessed Aliases strictly targeting Vessel
    input_pq = "data/preprocessed/train/aliases_preprocessed.parquet"
    if not os.path.exists(input_pq):
        logger.error("Missing train aliases.")
        sys.exit(1)
        
    df = pl.read_parquet(input_pq)
    df_vessel = df.filter(
        (pl.col("schema") == "Vessel") & 
        (pl.col("is_match_candidate") == True) & 
        (pl.col("is_placeholder_name") == False)
    )
    logger.info(f"Available highly-eligible benchmark Vessel pool: {df_vessel.height}")
    
    # 2. Extract types of Strings (IMO/Numeric vs Strings)
    def classify_text(text):
        if not text: return "empty"
        if re.match(r'^IMO[\s-]?\d{7}$', text, flags=re.IGNORECASE): return "IMO-like"
        if text.isdigit() or re.match(r'^\d+$', text): return "numeric"
        if any(char.isdigit() for char in text): return "alphanumeric"
        return "alpha_only"
        
    df_vessel = df_vessel.with_columns(
        pl.col("alias_cleaned_strict").map_elements(classify_text, return_dtype=pl.Utf8).alias("vessel_text_type")
    )
    
    type_counts = df_vessel.group_by("vessel_text_type").len().sort("len", descending=True)
    type_counts.write_csv(os.path.join(out_dir, "vessel_token_types_full.csv"))
    logger.info(f"Token Breakdown:\n{type_counts}")

    # 3. Target Missing Execution (Run a recall test over 200 samples)
    target_sample = df_vessel.sample(min(200, df_vessel.height), seed=42)
    
    client = QdrantClient("http://localhost:6333")
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer('intfloat/multilingual-e5-base', device=device)
    
    texts = target_sample["alias_cleaned_strict"].to_list()
    targets = target_sample["id"].to_list()
    types = target_sample["vessel_text_type"].to_list()
    
    prefixed_queries = [f"query: {t}" for t in texts]
    embeddings = model.encode(prefixed_queries, normalize_embeddings=True)
    
    from qdrant_client.http.models import Filter, FieldCondition, MatchValue
    
    miss_audits = []
    hit_100 = 0
    
    for j, emb in enumerate(embeddings):
        f = Filter(must=[FieldCondition(key="schema", match=MatchValue(value="Vessel"))])
        res = client.query_points(
            collection_name="ekycense_v3_train_v2",
            query=emb.tolist(),
            limit=100,
            query_filter=f,
            with_payload=True
        ).points
        
        retrieved_ids = [p.payload.get("entity_id") for p in res]
        t_id = targets[j]
        
        if t_id in retrieved_ids:
            hit_100 += 1
        else:
            # It's a miss. Record forensic top 10 bounds
            top10_snips = [f"ID:{res[r].payload.get('entity_id')} Score:{res[r].score:.3f} Type:{res[r].payload.get('type')} Text:{res[r].payload.get('text')}" for r in range(min(10, len(res)))]
            miss_audits.append({
                "query_text": texts[j],
                "target_id": t_id,
                "text_type": types[j],
                "query_len": len(texts[j]),
                "top10_results": str(top10_snips)
            })
            
    logger.info(f"Vessel Local Diagnostic Recall@100: {hit_100/len(texts):.4f}")
    
    if miss_audits:
        df_miss = pl.DataFrame(miss_audits)
        df_miss.write_csv(os.path.join(out_dir, "vessel_miss_audit.csv"))

    # 4. Pull 200 random Vessel Payload boundaries direct from Qdrant
    res_rand = client.scroll(
        collection_name="ekycense_v3_train_v2",
        scroll_filter=Filter(must=[FieldCondition(key="schema", match=MatchValue(value="Vessel"))]),
        limit=200,
        with_payload=True,
    )[0]
    
    payload_samples = []
    for p in res_rand:
        t = str(p.payload.get('text', ''))
        payload_samples.append({
            "point_id": p.id,
            "entity_id": p.payload.get("entity_id"),
            "text": t,
            "text_source": p.payload.get("text_source"),
            "vessel_token_type": classify_text(t.replace("passage: ", "").strip())
        })
        
    df_payloads = pl.DataFrame(payload_samples)
    df_payloads.write_csv(os.path.join(out_dir, "vessel_payload_samples.csv"))
    
    type_counts_indexed = df_payloads.group_by("vessel_token_type").len().sort("len", descending=True)
    type_counts_indexed.write_csv(os.path.join(out_dir, "vessel_token_types_indexed.csv"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args()
    diagnose_vessels(args.run_dir)
