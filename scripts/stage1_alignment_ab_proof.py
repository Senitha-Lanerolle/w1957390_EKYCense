import json
import os
import sys
import re
import unicodedata
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

# Manual implementation of Ground Truth N3_Aggressive
class ForensicNormalizer:
    def __init__(self):
        self.titles = {"A.", "J.", "K.", "M.", "Mme", "Mr.", "S.", "Shri", "Smt."}
        self.suffixes = {"II", "III", "JR", "JR.", "Jr.", "MD", "Sr."}
        self.particles = {"Al", "DA", "DE", "DEL", "DO", "DOS", "bin", "da", "de", "del", "van"}

    def n3_aggressive(self, text):
        if not text: return ""
        # NFC
        t = unicodedata.normalize("NFC", text)
        # Whitespace
        t = re.sub(r'\s+', ' ', t).strip()
        # Strip Trailing Suffixes
        words = t.split(" ")
        end_idx = len(words)
        while end_idx > 0:
            if words[end_idx-1].upper() in self.suffixes or words[end_idx-1].replace(".","").upper() in self.suffixes:
                end_idx -= 1
            else:
                break
        t = " ".join(words[:end_idx])
        # Strip Leading Titles
        words = t.split(" ")
        start_idx = 0
        while start_idx < len(words):
            if words[start_idx].upper() in self.titles or words[start_idx].replace(".","").upper() in self.titles:
                start_idx += 1
            else:
                break
        t = " ".join(words[start_idx:])
        # Strip Particles
        words = t.split(" ")
        new_words = [w for w in words if w.upper() not in self.particles and w.lower() not in self.particles]
        t = " ".join(new_words)
        # Punctuation
        t = re.sub(r'[^\w\s]', '', t)
        # lowercase
        return re.sub(r'\s+', ' ', t).strip().lower()

def main():
    print("Forensic A/B Alignment Test Starting...")
    client = QdrantClient("http://localhost:6333")
    model = SentenceTransformer('intfloat/multilingual-e5-base')
    norm = ForensicNormalizer()
    
    test_names = [
        "Artur Piotr Lompart", 
        "Sandra Pais", 
        "Paul Gogarty", 
        "Nisar A Piracha", 
        "Fàyiz Attarawna"
    ]
    
    results = []
    
    for name in test_names:
        print(f"\nEvaluating: {name}")
        # Current Runtime Strategy (Approximate)
        q_runtime = f"query: {name.lower()}"
        # Index Style Strategy
        q_indexstyle = f"query: {norm.n3_aggressive(name)}"
        
        emb_run = model.encode(q_runtime, normalize_embeddings=True)
        emb_idx = model.encode(q_indexstyle, normalize_embeddings=True)
        
        sim = cos_sim(emb_run, emb_idx).item()
        
        # Search Top 10 with both
        res_run = client.query_points(collection_name='ekycense_v3_train_v2', query=emb_run.tolist(), limit=10, with_payload=True).points
        res_idx = client.query_points(collection_name='ekycense_v3_train_v2', query=emb_idx.tolist(), limit=10, with_payload=True).points
        
        ids_run = [p.payload.get('entity_id') for p in res_run]
        ids_idx = [p.payload.get('entity_id') for p in res_idx]
        
        overlap = len(set(ids_run).intersection(set(ids_idx)))
        
        results.append({
            "name": name,
            "runtime_query": q_runtime,
            "index_style_query": q_indexstyle,
            "cosine_run_vs_idx": sim,
            "top10_overlap": overlap,
            "matching_ids_intersect": list(set(ids_run).intersection(set(ids_idx)))
        })
        
        print(f"  Similarity: {sim:.4f}")
        print(f"  Top10 Overlap: {overlap}/10")

    out_path = "reports/stage1_task5_alignment/run_20260328_forensic/retrieval_ab_test.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nProof verification written to: {out_path}")

if __name__ == "__main__":
    main()
