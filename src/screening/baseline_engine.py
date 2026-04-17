import json
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import rapidfuzz
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer

from packages.infra.config import settings
from packages.infra.logging import get_logger
from src.screening.schema_routing import (
    validate_schema_routing,
    route_vessel_candidate,
    evaluate_chi_review_policy,
    get_schema_top_k
)
from src.preprocessing.vector_normalization import normalize_for_vector_search

logger = get_logger(__name__)


def connect_qdrant_client(url: str, timeout_ms: int, api_key: str = "") -> QdrantClient:
    """Create a Qdrant HTTP client from ``QDRANT_URL`` and timeout settings."""
    url = (url or "").strip()
    if not url:
        raise ValueError("QDRANT_URL is empty; set QDRANT_URL in the environment.")
    timeout_sec = 60 # Force 60s for scale reliability
    kwargs: Dict[str, Any] = {"url": url, "prefer_grpc": False, "timeout": timeout_sec}
    key = (api_key or "").strip()
    if key:
        kwargs["api_key"] = key
    return QdrantClient(**kwargs)


class EkycenseBaselineEngine:
    def __init__(self, qdrant_url=None, collection_name=None, device="auto",
                 threshold_manifest_path: Optional[str] = None):
        
        # Priority: explicit arg -> settings -> disabled
        threshold_manifest_path = threshold_manifest_path or settings.THRESHOLD_MANIFEST_PATH
        
        # 0. Fingerprint Prep
        self.preflight_data = {
            "timestamp": datetime.now().isoformat(),
            "status": "INITIALIZING",
            "components": {}
        }
        
        self.evidence_dir = "reports/stage1_task5_4/run_" + datetime.now().strftime("%Y%m%d_%H%M%S")

        q_url = (qdrant_url or settings.QDRANT_URL or "").strip()
        self.collection_name = collection_name if collection_name is not None else settings.QDRANT_COLLECTION
        self.alias_collection_name = "ekycense_v3_person_alias_v1"
        self.ef_search = 2048  # Forensic Grade Depth
        self.limit = 2048  # Surf High-Latency Precision
        self._qdrant_url = q_url

        logger.info("Connecting to Qdrant (%s)...", q_url)
        self.client = connect_qdrant_client(
            q_url,
            settings.QDRANT_TIMEOUT_MS,
            settings.QDRANT_API_KEY,
        )
        
        # 1. Qdrant occupancy check
        try:
            p_count = self.client.get_collection(self.collection_name).points_count
            a_count = 0
            if self.alias_collection_name:
                a_count = self.client.get_collection(self.alias_collection_name).points_count
            logger.info("PREFLIGHT STATUS:")
            logger.info("  - Primary Collection [%s]: %s points", self.collection_name, p_count)
            logger.info("  - Alias Collection   [%s]: %s points", self.alias_collection_name, a_count)
        except Exception as e:
            logger.error("  PREFLIGHT FAILURE: %s", e)
        
        # Default Thresholds (Bank-Grade Base)
        self.t_auto = 0.95
        self.t_review = 0.40
        self.t_auto_exact = 0.85
        self.t_auto_unique = 0.99
        self.t_auto_exact_unique = 0.85

        # 2. Manifest & Frequency Map Proof
        self.collision_map = {}
        if threshold_manifest_path:
             if not os.path.exists(threshold_manifest_path):
                 raise RuntimeError(f"FINGERPRINT FATAL: Manifest missing at {threshold_manifest_path}")
                 
             run_dir = os.path.dirname(threshold_manifest_path)
             parquet_path = os.path.join(run_dir, "B_bank_grade_collision_map_v4.parquet")
             if not os.path.exists(parquet_path):
                 parquet_path = os.path.join(run_dir, "B_unified_frequency_map.parquet")
             
             import pandas as pd
             try:
                 logger.info("Loading Bank-Grade Frequency Map from %s...", os.path.basename(parquet_path))
                 df = pd.read_parquet(parquet_path)
                 
                 # Store both freq_alias and canonical_count for policy recovery
                 # Using normalized name as key
                 name_col = "norm_name" if "norm_name" in df.columns else "name_norm"
                 self.collision_map = df.set_index(name_col).to_dict("index")
                 
                 logger.debug("  - Map Loaded: %s entries.", len(self.collision_map))
                 
                 self.preflight_data["components"]["manifest"] = {
                     "path": threshold_manifest_path,
                     "parquet_path": parquet_path,
                     "unique_names_in_map": len(self.collision_map)
                 }
             except Exception as e:
                 logger.error("  Map Load Failed: %s", e)

        # Load thresholds from Manifest
        if threshold_manifest_path:
            with open(threshold_manifest_path, "r") as f:
                manifest = json.load(f)
                self.t_auto_unique = manifest["thresholds"].get("AUTO_MATCH_UNIQUE_THRESH", 0.99)
                self.t_auto_exact_unique = manifest["thresholds"].get("AUTO_MATCH_EXACT_UNIQUE_THRESH", 0.85)
                self.t_review = manifest["thresholds"]["REVIEW_THRESH"]
                self.t_auto = manifest["thresholds"].get("AUTO_MATCH_THRESH", self.t_auto_unique)
                logger.info("Thresholds Loaded from Manifest: AUTO=%s, REVIEW=%s", self.t_auto, self.t_review)

        # 3. Model Logic (Embedder Case)
        logger.info("Loading Embedder (multilingual-e5-base)...")
        if device == "auto":
            import torch
            if torch.backends.mps.is_available(): dev = "mps"
            elif torch.cuda.is_available(): dev = "cuda"
            else: dev = "cpu"
        else:
            dev = device
            
        self.model = SentenceTransformer('intfloat/multilingual-e5-base', device=dev)
        self.model.eval()
        
        # 4. Reranker Proof
        self.reranker = None
        if settings.CE_ENABLED:
            logger.info("Loading Reranker (Cross-Encoder)...")
            from src.screening.rerankers.cross_encoder_reranker import CrossEncoderReranker
            self.reranker = CrossEncoderReranker(
                model_path=settings.CE_MODEL_PATH,
                device=settings.CE_DEVICE,
                batch_size=settings.CE_BATCH_SIZE
            )
            self.preflight_data["components"]["cross_encoder"] = {
                "model": settings.CE_MODEL_PATH,
                "device": str(self.reranker.device)
            }
        
        # 5. Evidence Path Alignment
        os.makedirs(self.evidence_dir, exist_ok=True)
        if settings.EVIDENCE_MODE:
            logger.info("Operational Evidence Logging ACTIVE: %s", self.evidence_dir)
        
        # 5. Loud Fingerprint Alignment (vector protocol; collection name is settings-driven)
        self.fingerprint = self._get_embedder_fingerprint()
        self._assert_fingerprint_alignment()

        # Finalize and Save Preflight
        self.preflight_data["status"] = "SUCCESS"
        self._save_preflight()
        logger.info("Screening Engine initialized successfully (Collection: %s)", self.collection_name)
        
        # Runtime Configuration Overrides
        self.override_limit = None
        self.override_ef = None
        self.override_quantization_ignore = None
        self.override_rescore = None

    def _save_preflight(self):
        os.makedirs(self.evidence_dir, exist_ok=True)
        p_path = os.path.join(self.evidence_dir, "A_preflight.json")
        with open(p_path, "w") as f:
            json.dump(self.preflight_data, f, indent=4)

    def _get_embedder_fingerprint(self) -> Dict[str, Any]:
        """Metadata for the active embedder and configured Qdrant target (audit / preflight)."""
        return {
            "model_name": "intfloat/multilingual-e5-base",
            "vector_dim": 768,
            "normalize_embeddings": True,
            "query_prefix": "query: ",
            "passage_prefix": "passage: ",
            "normalization_func": "n3_aggressive_v1",
            "qdrant_collection": self.collection_name,
            "qdrant_url": getattr(self, "_qdrant_url", ""),
        }

    def _assert_fingerprint_alignment(self):
        """Fail if the loaded embedder dimension does not match the E5-base index protocol."""
        actual_dim = self.model.get_sentence_embedding_dimension()
        if actual_dim != self.fingerprint["vector_dim"]:
            raise RuntimeError(
                f"FINGERPRINT FATAL: Vector dimension mismatch. Expected {self.fingerprint['vector_dim']}, got {actual_dim}"
            )
        self.preflight_data["fingerprint"] = self.fingerprint

    def evaluate_policy(self, query_text, ce_s1, is_ambiguous, chi_policy, 
                         exact_match=False, global_freq=0, canonical_count=0, 
                         identity_match_fail=False, reason_code_override=None):
        """Bank-Grade Policy Gate (Task 5.4 Refinement)."""
        
        # 1. ABSENT Gate (Zero-Assumption Safety)
        if global_freq == 0:
            # For DEMO_MODE, we allow exact matches to proceed even if absent from frequency map
            if settings.DEMO_MODE and exact_match:
                return "AUTO_MATCH", reason_code_override or "EXACT_NAME_HIT_DEMO"
            
            if ce_s1 and ce_s1 >= self.t_review:
                 return "REVIEW", "ABSENT_HIGH_SCORE_AUDIT"
            return "NO_MATCH", "ABSENT_VERIFIED"
 
        # 2. Collision Safety Gate (Hard-Policy for REVIEW)
        # REAL Collision: More than 1 distinct person shares this name
        if canonical_count >= 2:
            return "REVIEW", "REAL_COLLISION_POLICY"
            
        # 3. Unique Bucket Autonomy (canonical_count == 1)
        # Includes cases where global_freq > 1 but all hits point to the same entity
        if canonical_count == 1:
            if identity_match_fail:
                return "REVIEW", "IDENTITY_MATCH_FAIL"
            
            # Use specific reason code if provided (for audit-grade taxonomy)
            if exact_match:
                return "AUTO_MATCH", reason_code_override or "EXACT_NAME_HIT_UNIQUE"
            
            if ce_s1 and ce_s1 >= self.t_auto_unique:
                return "AUTO_MATCH", "THRESHOLD_HIT_UNIQUE"

        # 4. Review Zone (Operational bound Gate 8)
        if ce_s1 and ce_s1 >= self.t_review:
            return "REVIEW", "THRESHOLD_HIT_REVIEW"
            
        # 5. Policy ESCALATION (Country/Script mismatches)
        if not chi_policy["auto_approve_eligible"]:
            return "REVIEW", "CHI_POLICY"

        # 6. Explicit Rejection
        return "NO_MATCH", "BELOW_THRESHOLD"

    def run_screening(self, query_text: str, schema_filter: str, query_script: str, is_ambiguous: bool = False, request_id: Optional[str] = None):
        request_id = request_id or datetime.now().strftime("%Y%m%d%H%M%S%f")
        t_start = time.time()
        try:
            timings = {}
            
            # Workflow Phase: Preprocessing & Risk-Assessment
            t_pre_start = time.time()
            validate_schema_routing(schema_filter)
            
            # 1.1 Context-Aware Routing
            q_is_org = schema_filter in ["Company", "Organization"]
            q_norm = normalize_for_vector_search(query_text, is_org=q_is_org)
            
            import unicodedata
            norm_q = unicodedata.normalize('NFKC', str(query_text)).lower().strip()
            
            # Forensic Title Scrubbing
            titles_to_strip = {"sir", "mr", "mrs", "dr", "hon", "ms", "prof"}
            q_tokens_clean = [t for t in norm_q.split() if t not in titles_to_strip]
            norm_q_clean = " ".join(q_tokens_clean)
            q_token_set = set(q_tokens_clean)
            
            # 1.2 Global Frequency Check (Pre-Search) - Bank-Grade v4 Proof
            freq_entry = self.collision_map.get(q_norm, self.collision_map.get(query_text.lower().strip(), {}))
            
            if not freq_entry and norm_q_clean in self.collision_map:
                freq_entry = self.collision_map.get(norm_q_clean, {})
                
            if not freq_entry and len(q_token_set) >= 2:
                for map_key, lex_entry in self.collision_map.items():
                    map_tokens = set(str(map_key).split())
                    if len(map_tokens) >= 2 and map_tokens.issubset(q_token_set):
                        if not freq_entry:
                            freq_entry = {"freq_alias": 0, "canonical_count": 0}
                        freq_entry["freq_alias"] += lex_entry.get("freq_alias", 0)
                        freq_entry["canonical_count"] += lex_entry.get("canonical_count", 0)
                
                if freq_entry:
                    # CRITICAL SAFETY RULE: Extrapolating identity via token subsets is inherently ambiguous.
                    # Force a collision posture to route to REVIEW, securing the 0% FP invariant.
                    freq_entry["canonical_count"] = max(freq_entry.get("canonical_count", 0), 2)
            
            global_freq = freq_entry.get("freq_alias", 0)
            canonical_count = freq_entry.get("canonical_count", 0)
            
            # 1.3 Risk-Adjusted High-Fidelity Retrieval Depth (Restored v2.5)
            if schema_filter == "Person":
                limit = 512 if global_freq <= 1 else 1024
            else:
                limit = get_schema_top_k(schema_filter, freq=global_freq)
            
            timings["preprocess_ms"] = (time.time() - t_pre_start) * 1000
            
            res = []
            is_id_route = False
            
            # 1. Vessel Identifier Routing
            if schema_filter == "Vessel":
                t_vessel_start = time.time()
                route = route_vessel_candidate(query_text)
                if route["route"] == "identifier":
                    is_id_route = True
                    id_val = route["value"]
                    scroll_res = self.client.scroll(
                        collection_name=self.collection_name,
                        scroll_filter=Filter(
                            must=[FieldCondition(key="schema", match=MatchValue(value=schema_filter))],
                            should=[
                                FieldCondition(key="text", match=MatchValue(value=f"passage: {query_text}")),
                                FieldCondition(key="text", match=MatchValue(value=f"passage: {query_text.lower()}")),
                                FieldCondition(key="text", match=MatchValue(value=f"passage: {id_val}")),
                                FieldCondition(key="text", match=MatchValue(value=f"passage: {id_val.lower()}"))
                            ]
                        ),
                        limit=limit,
                        with_payload=True
                    )[0]
                    
                    class MockPoint:
                        def __init__(self, point_id, payload, score):
                            self.id = point_id
                            self.payload = payload
                            self.score = score
                    res = [MockPoint(p.id, p.payload, 1.0) for p in scroll_res]
                timings["vessel_route_ms"] = (time.time() - t_vessel_start) * 1000
                    
            # 2. Semantic Vector Routing
            if not res:
                # Subsystem: Embedding Cache (Safe LRU)
                t_emb_start = time.time()
                is_org = schema_filter in ["Company", "Organization"]
                q_norm_cache = normalize_for_vector_search(query_text, is_org=is_org)
                cache_key = f"{schema_filter}:{q_norm_cache}"
                
                if settings.CACHE_ENABLED and hasattr(self, "embedding_cache") and cache_key in self.embedding_cache:
                    emb = self.embedding_cache[cache_key]
                    timings["embedding_ms"] = (time.time() - t_emb_start) * 1000
                    timings["cache_hit"] = True
                else:
                    import torch
                    with torch.inference_mode(): # Optimization: Inference Mode
                        emb = self.model.encode([f"query: {query_text}"], normalize_embeddings=True)[0]
                    
                    if settings.CACHE_ENABLED: # Subsystem: Toggleable Cache
                        if not hasattr(self, "embedding_cache"): self.embedding_cache = {}
                        if len(self.embedding_cache) > 2000: self.embedding_cache.clear()
                        self.embedding_cache[cache_key] = emb
                        
                    timings["embedding_ms"] = (time.time() - t_emb_start) * 1000
                    timings["cache_hit"] = False

                t_retrieve_start = time.time()
                try:
                    # Dual-Collection Filter (Support schema/type keys across forensic indices)
                    q_filter = models.Filter(
                        should=[
                            models.FieldCondition(key="schema", match=models.MatchValue(value=schema_filter)),
                            models.FieldCondition(key="type", match=models.MatchValue(value=schema_filter))
                        ]
                    )
                    q_vector = emb.tolist()
                    search_limit = self.override_limit if self.override_limit is not None else self.limit
                    search_ef = self.override_ef if self.override_ef is not None else self.ef_search
                    
                    # Bank-Grade Hybrid Lexical Fallback
                    # Surfacing 100% of IDs for an exact name match to bridge quantization loss (e.g. Nick Clegg)
                    import unicodedata
                    norm_q = unicodedata.normalize('NFKC', str(query_text)).lower().strip()
                    
                    # Forensic Title Scrubbing
                    titles_to_strip = {"sir", "mr", "mrs", "dr", "hon", "ms", "prof"}
                    q_tokens_clean = [t for t in norm_q.split() if t not in titles_to_strip]
                    norm_q_clean = " ".join(q_tokens_clean)
                    q_token_set = set(q_tokens_clean)
                    
                    lexical_ids_to_fetch = set()
                    
                    # 1. Exact Match on cleaned query
                    if norm_q_clean in self.collision_map:
                        lexical_ids_to_fetch.update(self.collision_map[norm_q_clean].get("entity_ids", []))
                    
                    # 2. Token Intersection Fallback (if exact miss, try to find a known alias whose tokens are a subset)
                    if not lexical_ids_to_fetch and len(q_token_set) >= 2:
                        for map_key, lex_entry in self.collision_map.items():
                            map_tokens = set(str(map_key).split())
                            if len(map_tokens) >= 2 and map_tokens.issubset(q_token_set):
                                lexical_ids_to_fetch.update(lex_entry.get("entity_ids", []))


                    import torch
                    with torch.no_grad():
                        # Dual-Collection Retrieval Path (Primary + Alias) for Persons
                        # Ensures ALL forensic variants are surfaced before merging
                        collections_to_search = [self.collection_name]
                        if schema_filter == "Person" and self.alias_collection_name:
                             collections_to_search.append(self.alias_collection_name)
                        
                        all_hits = []
                        
                        # Apply Lexical Fallback Hits
                        if lexical_ids_to_fetch:
                            try:
                                lex_res = self.client.scroll(
                                    collection_name=self.collection_name,
                                    scroll_filter=models.Filter(
                                        must=[models.FieldCondition(key="entity_id", match=models.MatchAny(any=list(lexical_ids_to_fetch)))]
                                    ),
                                    limit=search_limit,
                                    with_payload=True
                                )[0]
                                class MockLexicalPoint:
                                    def __init__(self, p):
                                        self.id = p.id
                                        self.payload = p.payload
                                        self.score = 0.99
                                all_hits.extend([MockLexicalPoint(p) for p in lex_res])
                            except Exception as e:
                                logger.error(f"Lexical Fallback Error: {e}")

                        
                        for col in collections_to_search:
                             h = self.client.query_points(
                                collection_name=col,
                                query=q_vector,
                                query_filter=q_filter,
                                limit=search_limit,
                                search_params=models.SearchParams(hnsw_ef=settings.QDRANT_SEARCH_EF),
                                with_payload=True
                             ).points
                             # Traceability: Tag hits with source collection
                             for point in h:
                                 point.payload["_source_col"] = col
                             all_hits.extend(h)
                        
                        # 2.2 CE-First Merging & Deduplication (ID-Stable)
                        # We merge Primary and Alias hits, keeping the most relevant record per Entity ID
                        unique_candidates = {}
                        for hit in all_hits:
                            eid = str(hit.payload.get("entity_id", "0"))
                            is_exact = normalize_for_vector_search(hit.payload.get("text", "")) == q_norm
                            
                            if eid not in unique_candidates:
                                unique_candidates[eid] = (hit, is_exact)
                            else:
                                prev_hit, prev_exact = unique_candidates[eid]
                                # Primary index records are slightly prioritized if scores are identical
                                if is_exact and not prev_exact:
                                    unique_candidates[eid] = (hit, is_exact)
                                elif is_exact == prev_exact:
                                    if hit.score > prev_hit.score:
                                        unique_candidates[eid] = (hit, is_exact)
                        
                        res = [v[0] for v in unique_candidates.values()]
                        res = sorted(res, key=lambda x: x.score, reverse=True)[:search_limit]

                except Exception as e:
                    if "timeout" in str(e).lower():
                        raise RuntimeError(f"SYSTEM_ERROR_TIMEOUT_QDRANT: {e}")
                    raise e
                    
                timings["retrieval_ms"] = (time.time() - t_retrieve_start) * 1000
                
            if not res:
                return {
                    "decision": "NO_MATCH",
                    "top_score": 0.0,
                    "reason_code": "NO_CANDIDATES",
                    "reason_text": "Zero candidates retrieved for given schema and filters.",
                    "flags": {"is_ambiguous": is_ambiguous, "vessel_id_route_used": is_id_route, "schema_routing_ok": True},
                    "candidates": [],
                    "timing": timings
                }
                
            # 3. Compile Candidates
            candidates = []
            q_tokens = set(query_text.lower().split())
            
            for p in res:
                # Support dual-schema extraction (Text for Primary, Alias for Alias Collection)
                p_text = p.payload.get("text") or p.payload.get("alias") or ""
                p_text = str(p_text).strip()
                
                cand_script = p.payload.get("script_type", "")
                clean_text = p_text.removeprefix("passage: ").strip()
                
                lex_score = rapidfuzz.fuzz.token_sort_ratio(query_text.lower(), clean_text.lower()) / 100.0
                tokens_c = set(clean_text.lower().split())
                if not tokens_c: jacc_score = 0.0
                else: jacc_score = len(q_tokens & tokens_c) / len(q_tokens | tokens_c)
                
                if schema_filter in ["Company", "Organization", "Vessel"]:
                    comb_score = (float(p.score) + lex_score) / 2.0
                elif schema_filter == "Person":
                    # Pass 1: Balanced Semantic + Lexical (70/30)
                    comb_score = (float(p.score) * 0.7) + (lex_score * 0.3)
                else:
                    comb_score = p.score
                
                candidates.append({
                    "entity_id": p.payload.get("entity_id", str(p.id)),
                    "text": clean_text,
                    "raw_text": p_text,
                    "semantic_score": float(p.score),
                    "lexical_score": float(lex_score),
                    "jaccard_score": float(jacc_score),
                    "combined_score": float(comb_score),
                    "script_type": cand_script,
                    # Traceability Metadata
                    "is_alias": p.payload.get("_source_col") == self.alias_collection_name,
                    "alias_type": p.payload.get("alias_type"),
                    "primary_name": p.payload.get("primary_name"),
                    "collection_source": p.payload.get("_source_col", self.collection_name)
                })
            
            # 4. Cross-Encoder Reranking (Risk-Adjusted Depth)
            retrieval_ids = [c["entity_id"] for c in candidates]
            retrieval_scores = [c["semantic_score"] for c in candidates]
            
            t_rerank_start = time.time()
            if self.reranker and candidates:
                # Dynamic Rerank Depth based on performance requirements
                rerank_depth = settings.CE_RERANK_K
                if schema_filter == "Person":
                    if global_freq <= 1: rerank_depth = 25
                    else: rerank_depth = 50
                    
                candidates = self.reranker.rerank(
                    query_text, 
                    candidates, 
                    top_rerank_k=rerank_depth
                )
            ce_duration_ms = (time.time() - t_rerank_start) * 1000
            timings["rerank_ms"] = ce_duration_ms

            # 5. Safe Gap-Based Promotion (Audit-Grade Traceability)
            # Preserves original reranker order while identifying recoverable entities.
            original_top1 = candidates[0]
            promoted_candidate = original_top1
            promotion_applied = False
            promotion_reason = None
            ce_gap = 0.0
            
            if canonical_count == 1 and freq_entry and len(candidates) >= 2:
                cand1 = candidates[0]
                cand2 = candidates[1]
                map_ids = {str(eid) for eid in freq_entry.get("entity_ids", [])}
                
                c1_id = str(cand1["entity_id"])
                c2_id = str(cand2["entity_id"])
                is_c1_map = c1_id in map_ids
                is_c2_map = c2_id in map_ids
                
                ce1 = cand1.get("ce_score", 0)
                ce2 = cand2.get("ce_score", 0)
                ce_gap = float(ce1 - ce2)
                
                # Rule: Promote only if Rank 2 is the Map entity AND Rank 1 is not.
                if is_c2_map and not is_c1_map:
                    c1_is_exact = (normalize_for_vector_search(cand1["text"], is_org=q_is_org) == q_norm)
                    
                    if ce_gap <= 0.02:
                        promotion_applied = True
                        promotion_reason = "TIGHT_GAP_RECOVERY"
                    elif 0.02 < ce_gap <= 0.05 and not c1_is_exact:
                        promotion_applied = True
                        promotion_reason = "STRUCTURAL_GAP_RECOVERY"
                        
                    if promotion_applied:
                        promoted_candidate = cand2

            top_cand = promoted_candidate
            top_ce_score = top_cand.get("ce_score")
            
            # 6. Policy Gate
            chi_policy = evaluate_chi_review_policy(query_script, top_cand["script_type"])
            
            # 7. Identity Confirmation & Hierarchy (Reason Code Refactor)
            t_policy_start = time.time()
            
            # Local Check: Text-based exact match
            exact_match_detected = False
            matching_entities = set()
            for cand in candidates:
                c_norm = normalize_for_vector_search(cand["text"], is_org=q_is_org)
                if c_norm == q_norm:
                    exact_match_detected = True
                    matching_entities.add(cand["entity_id"])
            
            identity_confirmed = False
            matching_ids = {str(eid) for eid in matching_entities}
            top_is_text_exact = str(top_cand["entity_id"]) in matching_ids and (normalize_for_vector_search(top_cand["text"], is_org=q_is_org) == q_norm)
            
            # Hierarchy Determination
            assigned_reason = None
            
            # 1. TEXT_EXACT_UNIQUE
            if top_is_text_exact:
                identity_confirmed = True
                assigned_reason = "TEXT_EXACT_UNIQUE"
            
            # 2. ALIAS_EXACT_MATCH_UNIQUE
            if not identity_confirmed and top_cand.get("is_alias"):
                # Alias matching entities check
                if str(top_cand["entity_id"]) in matching_ids:
                    identity_confirmed = True
                    assigned_reason = "ALIAS_EXACT_MATCH_UNIQUE"
            
            # 3. ENTITY_CONFIRMED_GAP_PROMOTED
            if not identity_confirmed and promotion_applied:
                identity_confirmed = True
                assigned_reason = "ENTITY_CONFIRMED_GAP_PROMOTED"
            
            # 4. ENTITY_CONFIRMED_UNIQUE
            if not identity_confirmed and canonical_count == 1 and freq_entry:
                map_ids = {str(eid) for eid in freq_entry.get("entity_ids", [])}
                if str(top_cand["entity_id"]) in map_ids:
                    identity_confirmed = True
                    assigned_reason = "ENTITY_CONFIRMED_UNIQUE"

            identity_match_fail = not identity_confirmed
            effective_exact = identity_confirmed and canonical_count == 1
            
            # Final Decision
            decision, reason_code = self.evaluate_policy(
                query_text=query_text,
                ce_s1=top_ce_score,
                is_ambiguous=is_ambiguous,
                chi_policy=chi_policy,
                exact_match=effective_exact or (settings.DEMO_MODE and top_is_text_exact),
                global_freq=global_freq,
                canonical_count=canonical_count,
                identity_match_fail=identity_match_fail,
                reason_code_override=assigned_reason
            )
            timings["policy_ms"] = (time.time() - t_policy_start) * 1000
            
            timings["total_ms"] = (time.time() - t_start) * 1000
            
            result = {
                "decision": decision,
                "top_semantic_score": top_cand["semantic_score"],
                "top_lexical_score": top_cand["lexical_score"],
                "top_ce_score": top_cand.get("ce_score"),
                "reason_code": reason_code,
                "reason_text": f"{reason_code} | score: {top_ce_score}",
                "timing": timings,
                "flags": {
                    "is_ambiguous": is_ambiguous, 
                    "global_freq": global_freq,
                    "canonical_count": canonical_count,
                    "identity_match_fail": identity_match_fail,
                    "promotion_applied": promotion_applied,
                    "ce_gap": ce_gap
                },
                "candidates": candidates[:10]
            }

            if self.evidence_dir:
                # Operational Audit: Enhanced Forensic Logging
                self._log_evidence(
                    request_id=request_id,
                    query_text=query_text, 
                    retrieval_normalized_query=q_norm,
                    frequency_bucket="UNIQUE" if global_freq == 1 else ("COLLISION" if global_freq > 1 else "ABSENT"),
                    retrieval_ids=retrieval_ids,
                    retrieval_scores=retrieval_scores,
                    reranked_ids=[c["entity_id"] for c in candidates],
                    reranked_ce_scores=[c.get("ce_score") for c in candidates],
                    thresholds={
                        "t_auto": self.t_auto,
                        "t_review": self.t_review,
                        "t_auto_unique": getattr(self, "t_auto_unique", self.t_auto)
                    },
                    policy_flags={
                        "is_ambiguous": is_ambiguous,
                        "global_freq": global_freq,
                        "canonical_count": canonical_count,
                        "exact_match": top_is_text_exact,
                        "chi_eligible": chi_policy["auto_approve_eligible"],
                        "identity_match_fail": identity_match_fail,
                        "promotion_applied": promotion_applied,
                        "promotion_reason": promotion_reason,
                        "original_top1_entity_id": str(original_top1["entity_id"]),
                        "promoted_entity_id": str(top_cand["entity_id"]),
                        "ce_gap": ce_gap
                    },
                    decision=decision,
                    reason=reason_code,
                    timing=timings
                )

            return result

        except Exception as exc:
            # Error Handling: Bank-Grade Safe Degradation
            err_msg = str(exc)
            reason_code = "SYSTEM_ERROR_SCREENING"
            if "TIMEOUT_QDRANT" in err_msg: reason_code = "SYSTEM_ERROR_TIMEOUT_QDRANT"
            elif "TIMEOUT_CE" in err_msg: reason_code = "SYSTEM_ERROR_TIMEOUT_CE"
            
            logger.error("SYSTEM_FATAL during screening for '%s' [%s]: %s", query_text[:30], reason_code, exc, exc_info=True)
            return {
                "decision": "REVIEW",
                "reason_code": reason_code,
                "reason_text": f"Screening failed due to system exception: {err_msg}",
                "flags": {"system_failure": True},
                "candidates": [],
                "timing": {"total_ms": (time.time() - t_start) * 1000} if 't_start' in locals() else {}
            }

    def _log_evidence(self, **kwargs):
        try:
            line = {
                "timestamp": datetime.now().isoformat(),
                "collection": self.collection_name,
                "fingerprint": self.preflight_data.get("fingerprint", {}),
                "config": {
                    "ce_enabled": bool(self.reranker),
                    "ce_model": settings.CE_MODEL_PATH if self.reranker else None,
                    "retrieval_k": settings.RETRIEVAL_K,
                    "rerank_k": settings.CE_RERANK_K,
                    "cache_size": 2000
                },
                **kwargs
            }
            log_path = os.path.join(self.evidence_dir, "runtime_audit.jsonl")
            with open(log_path, "a") as f:
                f.write(json.dumps(line) + "\n")
        except Exception as exc:
            logger.warning("Failed to write runtime evidence: %s", exc)
