"""
Build the 1,000-query Expanded Gold Set for Stage 1 Task 6 Validation.

Buckets (1,000 total):
  1. TRUE_MATCH (350):
     - 175 canonical exact (cc==1)
     - 175 alias/variant (cc==1)
  2. HARD_NEGATIVE (350):
     - 175 exact collision (cc>=2)
     - 175 semantic negatives (synthetic perturbations)
  3. ABSENT (300):
     - Noise/Novel queries
"""

import json
import os
import random
import sys
import pandas as pd
from tqdm import tqdm

random.seed(42)

# --- Configuration (Hardcoded for Task 6 Forensic Audit) ---
BASE_RUN = "reports/stage1_task5_4/run_20260412_234733"
MAP_PATH = os.path.join(BASE_RUN, "B_bank_grade_collision_map_v4.parquet")
HARVEST_PATH = os.path.join(BASE_RUN, "B_aliases_person_LIVE_HARVEST.parquet")
OUTPUT_DIR = "reports/stage1_task6_validation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"[Gold Set] Loading collision map: {MAP_PATH}")
df_map = pd.read_parquet(MAP_PATH)
print(f"[Gold Set] Loading alias harvest: {HARVEST_PATH}")
df_harvest = pd.read_parquet(HARVEST_PATH)

# =====================================================
# BUCKET 1A: TRUE MATCH — Canonical Exact (175)
# =====================================================
print("\n[1A] Building TRUE MATCH canonical exact...")
unique_names = df_map[df_map["canonical_count"] == 1].copy()
candidates_1a = []
for _, row in unique_names.sample(frac=1).iterrows():
    name = str(row["norm_name"])
    tokens = name.split()
    ids = row["entity_ids"]
    if (2 <= len(tokens) <= 5 and len(name) > 8 and 
        all(not t.isnumeric() for t in tokens) and len(ids) == 1):
        candidates_1a.append({
            "query": name, "target_entity_id": str(ids[0]),
            "label": "TRUE_MATCH", "sub_type": "canonical_exact",
            "canonical_count": 1, "source": "map_cc1"
        })
    if len(candidates_1a) >= 175: break
print(f"  Generated {len(candidates_1a)} samples.")

# =====================================================
# BUCKET 1B: TRUE MATCH — Alias Variant (175)
# =====================================================
print("\n[1B] Building TRUE MATCH alias/variant...")
candidates_1b = []
unique_name_set = set(unique_names["norm_name"].values)
harvest_shuffled = df_harvest.sample(frac=1)
for _, row in harvest_shuffled.iterrows():
    alias = str(row.get("alias", "")).strip()
    eid = str(row.get("entity_id", "")).strip()
    primary = str(row.get("primary_name", "")).strip()
    if not alias or len(alias.split()) < 2 or alias.lower() == primary.lower(): continue
    if alias.lower() in unique_name_set:
        candidates_1b.append({
            "query": alias, "target_entity_id": eid,
            "label": "TRUE_MATCH", "sub_type": "alias_variant",
            "canonical_count": 1, "source": "alias_harvest"
        })
    if len(candidates_1b) >= 175: break
print(f"  Generated {len(candidates_1b)} samples.")

# =====================================================
# BUCKET 2A: HARD NEGATIVE — Exact Collisions (175)
# =====================================================
print("\n[2A] Building HARD NEGATIVE exact collisions...")
collisions = df_map[df_map["canonical_count"] >= 2].copy()
candidates_2a = []
for _, row in collisions.sample(frac=1).iterrows():
    name = str(row["norm_name"])
    ids = row["entity_ids"]
    cc = int(row["canonical_count"])
    if 2 <= len(name.split()) <= 5 and len(name) > 8 and 2 <= cc <= 100:
        candidates_2a.append({
            "query": name, "target_entity_id": str(ids[0]),
            "label": "HARD_NEGATIVE", "sub_type": "exact_collision",
            "canonical_count": cc, "source": "map_cc2_plus"
        })
    if len(candidates_2a) >= 175: break
print(f"  Generated {len(candidates_2a)} samples.")

# =====================================================
# BUCKET 2B: HARD NEGATIVE — Semantic Confusion (175)
# =====================================================
print("\n[2B] Building HARD NEGATIVE semantic negatives...")
candidates_2b = []
used_names = set()
unique_pool = []
for _, row in unique_names.sample(n=min(len(unique_names), 2000)).iterrows():
    unique_pool.append({"name": str(row["norm_name"]), "tokens": str(row["norm_name"]).split(), "eid": str(row["entity_ids"][0])})

for i in range(len(unique_pool) - 1):
    p1 = unique_pool[i]
    p2 = unique_pool[i+1]
    if len(p1["tokens"]) >= 2 and len(p2["tokens"]) >= 2:
        # Cross-token swap
        synthetic = f"{p1['tokens'][0]} {p2['tokens'][-1]}"
        if synthetic not in unique_name_set and synthetic not in used_names:
            used_names.add(synthetic)
            candidates_2b.append({
                "query": synthetic, "target_entity_id": p1["eid"],
                "label": "HARD_NEGATIVE", "sub_type": "semantic_confusion",
                "canonical_count": 0, "source": "synthetic_permutation"
            })
    if len(candidates_2b) >= 175: break
print(f"  Generated {len(candidates_2b)} samples.")

# =====================================================
# BUCKET 3: ABSENT — Synthetic Noise (300)
# =====================================================
print("\n[3] Building ABSENT noise queries...")
candidates_3 = []
# Systematic generators
prefixes = ["nonexistent", "acme", "globus", "invalid", "test", "noise", "phantom", "ghost"]
noise_firsts = ["brahim", "michael", "tobbie", "huawei", "nicole", "john", "jane", "alex", "sergei", "maria", "li", "wei", "ali"]
noise_lasts = ["luna", "pillay", "berrios", "sikolo", "mahlaba", "doe", "smith", "white", "black", "ivanov", "chen", "khan"]

for p in prefixes:
    for fn in noise_firsts:
        for ln in noise_lasts:
            q = f"{p} {fn} {ln}"
            if q not in unique_name_set:
                candidates_3.append({
                    "query": q, "target_entity_id": None,
                    "label": "ABSENT", "sub_type": "noise",
                    "canonical_count": 0, "source": "synthetic_noise"
                })
            if len(candidates_3) >= 300: break
        if len(candidates_3) >= 300: break
    if len(candidates_3) >= 300: break

print(f"  Generated {len(candidates_3)} samples.")

# =====================================================
# ASSEMBLE & SAVE
# =====================================================
eval_set = {
    "metadata": {
        "version": "expanded_v1",
        "timestamp": pd.Timestamp.now().isoformat(),
        "total_queries": len(candidates_1a) + len(candidates_1b) + len(candidates_2a) + len(candidates_2b) + len(candidates_3),
        "buckets": {
            "TRUE_MATCH": 350,
            "HARD_NEGATIVE": 350,
            "ABSENT": 300
        }
    },
    "true_match": candidates_1a + candidates_1b,
    "hard_negative": candidates_2a + candidates_2b,
    "absent": candidates_3
}

out_path = os.path.join(OUTPUT_DIR, "evaluation_set_expanded.json")
with open(out_path, "w") as f:
    json.dump(eval_set, f, indent=2, ensure_ascii=False)

print(f"\n[DONE] Saved {eval_set['metadata']['total_queries']} queries to {out_path}")
