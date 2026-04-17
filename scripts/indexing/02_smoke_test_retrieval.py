import argparse
import logging
import sys
import json
import warnings
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
import torch
import polars as pl

# Suppress urllib3 Warning on MacOS
warnings.filterwarnings("ignore", category=UserWarning, module="urllib3")
warnings.filterwarnings("ignore", message="urllib3 v.* only supports OpenSSL.*")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qdrant_url", default="http://localhost:6333", help="URL to Qdrant server")
    parser.add_argument("--collection", default="ekycense_v3_train", help="Collection Name to query against")
    parser.add_argument("--query_text", help="Provide a direct string to search", default=None)
    parser.add_argument("--schema_filter", help="MANDATORY: Filter conditionally by Schema (e.g. Person)", default=None)
    parser.add_argument("--script_filter", help="Filter conditionally by Script (e.g. LAT)", default=None)
    parser.add_argument("--debug_unfiltered", action="store_true", help="Requires explicit override to run a global search")
    args = parser.parse_args()

    # Enforcement check
    if not args.schema_filter and not args.debug_unfiltered:
        raise ValueError("CRITICAL: Schema filtering is mandatory for safe candidate generation. Provide --schema_filter or explicitly use --debug_unfiltered to bypass.")
        
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)

    try:
        logger.info(f"Connecting to Qdrant at {args.qdrant_url}...")
        client = QdrantClient(url=args.qdrant_url)

        collection_info = client.get_collection(args.collection)
        logger.info(f"Collection '{args.collection}' Found. Total Points: {collection_info.points_count}")

        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading Model (Device: {device})...")
        model = SentenceTransformer('intfloat/multilingual-e5-base', device=device)

        query = args.query_text if args.query_text else "Vladimir Putin"
        
        logger.info(f"Executing Vector Embed Query: 'query: {query}'")
        emb = model.encode([f"query: {query}"], normalize_embeddings=True)[0]

        # Build Filters
        filter_conditions = []
        if args.schema_filter:
            filter_conditions.append(models.FieldCondition(
                key="schema", match=models.MatchValue(value=args.schema_filter)
            ))
        if args.script_filter:
            filter_conditions.append(models.FieldCondition(
                key="script", match=models.MatchValue(value=args.script_filter)
            ))
        query_filter = models.Filter(must=filter_conditions) if filter_conditions else None

        def run_search(q_filter, title_suffix):
            logger.info(f"Retrieving Top 10 Semantic Matches {title_suffix}...")
            res = client.query_points(
                collection_name=args.collection,
                query=emb.tolist(),
                limit=10,
                with_payload=True,
                query_filter=q_filter
            )

            logger.info(f"\n======== SEMANTIC RESULTS FOR: '{query}' {title_suffix} ========")
            for idx, r in enumerate(res.points):
                p = r.payload or {}
                text_str = str(p.get('text', ''))
                if len(text_str) > 80:
                    text_str = text_str[:77] + "..."
                    
                logger.info(f"Rank {idx+1} | Score: {r.score:.4f}")
                logger.info(f"Match ID: {p.get('entity_id')} | Type: {p.get('type')}")
                logger.info(f"Metadata: Schema={p.get('schema')}, Script={p.get('script')}, Dataset={p.get('dataset')}")
                logger.info(f"Text String: {text_str}")
                logger.info("-" * 40)

        # 1. Evaluate Routing Enforcement
        from src.screening.schema_routing import validate_schema_routing
        if args.schema_filter:
            validate_schema_routing(args.schema_filter)

        # 2. Unfiltered Execution
        if args.debug_unfiltered:
            run_search(None, "(UNFILTERED)")
        
        # 3. Filtered Execution
        if query_filter:
            run_search(query_filter, f"(FILTERED: Schema={args.schema_filter}, Script={args.script_filter})")
            
        logger.info(" Smoke Test Complete.")

    except Exception as e:
        logger.error(f"Retrieval test failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
