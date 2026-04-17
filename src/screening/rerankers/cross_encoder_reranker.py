"""Cross-Encoder reranker implementation for Stage 1.

This module provides the CrossEncoderReranker class which wraps a HuggingFace 
Transformers model for sequence classification to perform high-precision 
reranking of retrieval candidates.
"""
from __future__ import annotations

import time
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
import json
from typing import Any, Dict, List, Optional

from packages.infra.logging import get_logger
from src.preprocessing.vector_normalization import normalize_for_vector_search

logger = get_logger(__name__)

class CrossEncoderReranker:
    """Class to manage model loading and batch inference for reranking."""

    def __init__(
        self, 
        model_path: str, 
        device: str = "auto", 
        batch_size: int = 32,
        max_length: int = 128
    ):
        """Initialize the reranker.

        Args:
            model_path: Path to the local Cross-Encoder model.
            device: 'auto', 'cpu', 'cuda', or 'mps'.
            batch_size: Inference batch size.
            max_length: Max sequence length for tokenizer.
        """
        self.model_path = model_path
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = self._select_device(device)
        self.tokenizer = None
        self.model = None
        
        self._load_model()

    def _select_device(self, device: str) -> str:
        if device != "auto":
            return device
        
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _load_model(self) -> None:
        """Load the tokenizer and model onto the target device."""
        start = time.time()
        logger.info("Loading Cross-Encoder from %s on %s...", self.model_path, self.device)
        
        try:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(self.model_path)
            
            # Forensic Check: model_type must be in the BERT/RoBERTa family for this task
            expected_types = ["bert", "xlm-roberta", "roberta"]
            if config.model_type not in expected_types:
                raise RuntimeError(f"FINGERPRINT FATAL: Model type '{config.model_type}' is UNKNOWN. Expected {expected_types}")
            
            # Step A3: Silence Mistral-regex warnings safely
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, use_fast=True, fix_mistral_regex=True)
            except TypeError:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, use_fast=True)
                
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path).to(self.device)
            self.model.eval()
            
            # Final verification of class
            logger.info("Tokenizer loaded: %s (Model Type: %s)", self.tokenizer.__class__.__name__, config.model_type)
            if "XLMRobertaTokenizer" not in self.tokenizer.__class__.__name__ and "BertTokenizer" not in self.tokenizer.__class__.__name__:
                logger.warning("Tokenizer class '%s' is non-standard for this pipeline.", self.tokenizer.__class__.__name__)
                
            duration = time.time() - start
            logger.info("Cross-Encoder Fingerprint Verified: %s", json.dumps({
                "model_type": config.model_type,
                "tokenizer": self.tokenizer.__class__.__name__,
                "load_time": f"{duration:.2f}s"
            }))
        except Exception as exc:
            logger.error("Failed to load Cross-Encoder from %s: %s", self.model_path, exc)
            raise RuntimeError(f"Critical error loading Cross-Encoder: {exc}")

    def score_pairs(self, query: str, candidate_texts: List[str]) -> List[float]:
        """Compute scores for a list of (query, candidate) pairs.

        Args:
            query: The query text.
            candidate_texts: List of candidate texts to score.

        Returns:
            List of float scores in [0, 1].
        """
        if not candidate_texts:
            return []

        all_scores = []
        # Phase 2 Optimization: Use inference_mode for faster execution and lower memory
        with torch.inference_mode():
            for i in range(0, len(candidate_texts), self.batch_size):
                batch = candidate_texts[i : i + self.batch_size]
                
                # Format as (query, text) pairs
                encoded = self.tokenizer(
                    [query] * len(batch),
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                ).to(self.device)

                logits = self.model(**encoded).logits
                
                # Check if it's binary classification (2 logits) or regression-style (1 logit)
                if logits.shape[1] == 1:
                    batch_scores = torch.sigmoid(logits).view(-1).cpu().numpy()
                else:
                    batch_scores = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                
                all_scores.extend(batch_scores.tolist())
            
        return all_scores

    def rerank(
        self, 
        query: str, 
        candidates: List[Dict[str, Any]], 
        top_rerank_k: int = 50
    ) -> List[Dict[str, Any]]:
        """Rerank a list of candidates.

        Args:
            query: The query text.
            candidates: List of candidate dictionaries (must have 'text' key).
            top_rerank_k: Only rerank the first K candidates from retrieval.

        Returns:
            Re-sorted list of candidates.
        """
        if not candidates:
            return []

        start = time.time()
        
        # Split into sub-sets for reranking
        to_rerank = candidates[:top_rerank_k]
        remainder = candidates[top_rerank_k:]
        
        if not to_rerank:
            return candidates

        texts = [c["text"] for c in to_rerank]
        
        # Casing Parity & Prefix Alignment (Phase E Forensic Fix)
        # Force lowercasing to match the production index and ensure identity recall (0.13 to 0.99)
        ce_query = f"query: {query.lower()}"
        ce_texts = [f"passage: {t.lower()}" if not t.startswith("passage: ") else t.lower() for t in texts]
        
        # Compute scores
        ce_scores = self.score_pairs(ce_query, ce_texts)
        
        # Update scores and preserve original retrieval score
        for i, cand in enumerate(to_rerank):
            cand["ce_score"] = float(ce_scores[i])
            
            # Explicitly store original retrieval score for tracing/hybrid scoring
            if "semantic_score" in cand:
                cand["retrieval_score"] = float(cand["semantic_score"])
            elif "combined_score" in cand:
                cand["retrieval_score"] = float(cand["combined_score"])
            else:
                cand["retrieval_score"] = 0.0

        # Sort the reranked portion by ce_score descending
        to_rerank.sort(key=lambda x: x.get("ce_score", 0.0), reverse=True)
        
        duration = time.time() - start
        logger.info(
            "Reranked top %d candidates in %.3fs for query: \"%s\"", 
            len(to_rerank), duration, query[:30] + ("..." if len(query) > 30 else "")
        )
        
        return to_rerank + remainder
