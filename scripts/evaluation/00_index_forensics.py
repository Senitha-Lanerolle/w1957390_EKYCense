import argparse
import polars as pl
import json
import os
import sys
import logging
import regex as re
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter

def setup_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "forensics.log")
    logging.basicConfig(level=logging.INFO, 
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)])
    return logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qdrant_url", default="http://localhost:6333", help="URL to Qdrant server")
    parser.add_argument("--collection", default="ekycense_v3_train")
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args()

    out_dir = os.path.join(args.run_dir, "index_forensics")
    os.makedirs(out_dir, exist_ok=True)

    logger = setup_logging(out_dir)
    logger.info(f"Starting Phase A: Index Forensics for {args.collection}")

    client = QdrantClient(url=args.qdrant_url)

    # A1) Collection Integrity
    if not client.collection_exists(args.collection):
        logger.error(f"FAIL: Collection {args.collection} not found.")
        sys.exit(1)

    info = client.get_collection(args.collection)
    pt_count = info.points_count
    
    # Qdrant v1.16+ vectors_config could be a dict or a model
    dim = None
    try:
        if hasattr(info.config.params.vectors, 'size'):
            dim = info.config.params.vectors.size
        elif isinstance(info.config.params.vectors, dict) and 'size' in info.config.params.vectors:
            dim = info.config.params.vectors['size']
    except Exception:
        dim = "Unknown (Check Index Config manually)"
        
    config_dict = {
        "status": info.status.value if hasattr(info.status, 'value') else str(info.status),
        "optimizer_status": info.optimizer_status.value if hasattr(info.optimizer_status, 'value') else str(info.optimizer_status),
        "points_count": pt_count,
        "segments_count": getattr(info, 'segments_count', "Unknown"),
        "dimension": dim
    }

    with open(os.path.join(out_dir, "index_config.json"), "w") as f:
        json.dump(config_dict, f, indent=4)
        
    with open(os.path.join(out_dir, "points_count.json"), "w") as f:
        json.dump({"points_count": pt_count}, f)

    if pt_count == 0:
        logger.error("FAIL: points_count is 0.")
        sys.exit(1)
    if dim != 768:
        logger.error(f"FAIL: Vector dim is {dim}, expected 768.")
        sys.exit(1)

    # A2) Payload correctness
    logger.info("Sampling 200 random points for payload verification...")
    res, _ = client.scroll(
        collection_name=args.collection,
        limit=200,
        with_payload=True,
        with_vectors=False
    )
    
    payloads = [p.payload for p in res]
    df_samples = pl.DataFrame(payloads)
    df_samples.write_csv(os.path.join(out_dir, "payload_samples.csv"))

    req_fields = {"entity_id", "schema", "script", "text", "type", "dataset"}
    missing_fields = req_fields - set(df_samples.columns)
    if missing_fields:
        logger.error(f"FAIL: Payloads missing required fields: {missing_fields}")
        sys.exit(1)

    # Junk Rules
    violators = []
    for p in payloads:
        txt = p.get('text', '')
        if not txt.startswith("passage: "):
            violators.append({"id": p.get('entity_id'), "issue": "Missing 'passage: ' prefix", "text": txt})
            
        t_clean = txt.replace("passage: ", "").strip()
        if t_clean.startswith("http") or t_clean.startswith("www"):
            violators.append({"id": p.get('entity_id'), "issue": "URL detected", "text": txt})
        if re.match(r"^[a-fA-F0-9]{26,}$", t_clean):
            violators.append({"id": p.get('entity_id'), "issue": "Hex Hash detected", "text": txt})
        if re.match(r"^bc1[a-zA-Z0-9]{25,}$", t_clean):
            violators.append({"id": p.get('entity_id'), "issue": "BTC Hash detected", "text": txt})

    if violators:
        pl.DataFrame(violators).write_csv(os.path.join(out_dir, "hygiene_violation_samples.csv"))
        logger.error(f"FAIL: Found {len(violators)} hygiene violations.")
        sys.exit(1)
    else:
        # Create empty violation file for the report compiler
        pl.DataFrame(schema={"id": pl.Utf8, "issue": pl.Utf8, "text": pl.Utf8}).write_csv(os.path.join(out_dir, "hygiene_violation_samples.csv"))

    # A3) Distribution Sanity
    # For large indexes, we need to scroll them. Since the user wants deduplicating checks anyway, we will scroll all payloads.
    # Note: 1.44M rows might take ~1 min to scroll. We just need the payload.
    logger.info("Scrolling all records for distribution and ambiguity analysis (may take 1-2 mins)...")

    all_payloads = []
    offset = None
    while True:
        res, next_offset = client.scroll(
            collection_name=args.collection,
            limit=10000,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )
        for p in res:
            all_payloads.append({
                "id": p.payload.get("entity_id", ""),
                "text": p.payload.get("text", ""),
                "schema": p.payload.get("schema", "UNK"),
                "script": p.payload.get("script", "UNK"),
                "type": p.payload.get("type", "UNK")
            })
        offset = next_offset
        if offset is None:
            break

    df_all = pl.DataFrame(all_payloads)
    
    dist_schema = df_all.group_by(["schema", "script"]).agg(pl.len().alias("count")).sort("count", descending=True)
    dist_schema.write_csv(os.path.join(out_dir, "distribution_by_schema.csv"))
    
    dist_type = df_all.group_by(["type"]).agg(pl.len().alias("count")).sort("count", descending=True)
    dist_type.write_csv(os.path.join(out_dir, "text_source_breakdown.csv"))

    # A4) Dedup Sanity / Ambiguity
    logger.info("Running Deduplication and Ambiguity Checks...")
    
    # Texts shared across multiple entity IDs
    dupes = df_all.group_by("text").agg([
        pl.len().alias("total_occurrences"),
        pl.col("id").n_unique().alias("unique_entity_ids")
    ]).filter(pl.col("unique_entity_ids") > 1).sort("unique_entity_ids", descending=True)
    
    # Save top 100 duplicated texts
    dupes.head(100).write_csv(os.path.join(out_dir, "duplicates_report.csv"))

    # A5) Indexing GO/NO-GO
    logger.info("Writing Forensics Output.")
    
    go_no_go = {
        "status": "GO",
        "collection": args.collection,
        "points_count": pt_count,
        "dimension": dim,
        "hygiene_violations_found": len(violators),
        "total_ambiguous_texts": dupes.height,
        "reason": "All checks passed."
    }
    
    with open(os.path.join(out_dir, "GO_NO_GO_INDEXING.json"), "w") as f:
        json.dump(go_no_go, f, indent=4)
        
    report = f"""# Index Forensics Report
    
## Collection Configuration
- **Name**: `{args.collection}`
- **Points**: `{pt_count}`
- **Dimensions**: `{dim}`
- **Status**: `{config_dict['status']}`

## Hygiene Violations
- **Failed Records**: `{len(violators)}`  (Expected 0)

## Ambiguity (Collision Analysis)
- **Unique Texts sharing Multiple Entity IDs**: `{dupes.height}`

## Result: {go_no_go['status']}
"""
    with open(os.path.join(out_dir, "INDEX_FORENSICS_REPORT.md"), "w") as f:
        f.write(report)
        
    logger.info(f" Forensics phase complete. Status: {go_no_go['status']}")

if __name__ == "__main__":
    main()
