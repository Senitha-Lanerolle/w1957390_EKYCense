import json
import os
import sys
import time
from tqdm import tqdm
from src.screening.baseline_engine import EkycenseBaselineEngine

def main():
    eval_set_path = "/Users/senithalanerolle/.gemini/antigravity/brain/dcf33b9e-2dd3-4b21-a753-466819840bd1/scratch/evaluation_set_pass1.json"
    if not os.path.exists(eval_set_path):
        print(f"Error: {eval_set_path} not found")
        return

    with open(eval_set_path, "r") as f:
        eval_set = json.load(f)

    print("\n[Harness] Initializing EkycenseBaselineEngine...")
    engine = EkycenseBaselineEngine()
    
    results = {
        "alias": [],
        "canonical": [],
        "absent": []
    }

    for bucket in ["alias", "canonical", "absent"]:
        print(f"\n[Harness] Measuring bucket: {bucket}...")
        for item in tqdm(eval_set[bucket]):
            query = item["query"]
            target_id = item.get("target_entity_id")
            
            start = time.time()
            res = engine.run_screening(query, "Person", "LAT")
            elapsed = time.time() - start
            
            candidates = res.get("candidates", [])
            
            found_rank = -1
            target_metrics = None
            
            if target_id:
                for i, c in enumerate(candidates, 1):
                    if c["entity_id"] == target_id:
                        found_rank = i
                        target_metrics = {
                            "rank": i,
                            "semantic_score": c["semantic_score"],
                            "lexical_score": c["lexical_score"],
                            "combined_score": c["combined_score"],
                            "is_alias": c["is_alias"]
                        }
                        break
            
            results[bucket].append({
                "query": query,
                "target_id": target_id,
                "found_rank": found_rank,
                "target_metrics": target_metrics,
                "top_hit_id": candidates[0]["entity_id"] if candidates else None,
                "top_hit_score": candidates[0]["combined_score"] if candidates else None,
                "elapsed": elapsed
            })

    output_results = sys.argv[1] if len(sys.argv) > 1 else "pass1_results.json"
    with open(output_results, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Harness] Measurement COMPLETE. Results saved to {output_results}")

if __name__ == "__main__":
    main()
