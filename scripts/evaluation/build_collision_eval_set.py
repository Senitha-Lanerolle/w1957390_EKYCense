"""
Build the 150-query evaluation set for the Collision Policy Forensic Audit.

Buckets:
  TRUE_MATCH (50): 25 canonical exact (cc==1) + 25 alias/variant (cc==1)
  HARD_NEGATIVE (50): 25 exact collision (cc>=2) + 25 hard semantic negatives
  ABSENT (50): synthetic noise queries

Output: collision_eval_set.json
"""

import json
import os
import random
import sys

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient

random.seed(42)
np.random.seed(42)

OUTPUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "."

# --- Connections ---
cli = QdrantClient("localhost", port=6333)
MAP_PATH = "reports/stage1_task5_4/run_20260412_234733/B_bank_grade_collision_map_v4.parquet"
HARVEST_PATH = "reports/stage1_task5_4/run_20260412_234733/B_aliases_person_LIVE_HARVEST.parquet"

df_map = pd.read_parquet(MAP_PATH)
df_harvest = pd.read_parquet(HARVEST_PATH)

print(f"Collision map: {len(df_map)} entries")
print(f"Alias harvest: {len(df_harvest)} entries")

# =====================================================
# BUCKET 1A: TRUE MATCH — 25 canonical exact (cc==1)
# =====================================================
print("\n[1A] Building TRUE MATCH canonical exact...")
unique_names = df_map[df_map["canonical_count"] == 1].copy()

# Filter for person-like names: 2-4 tokens, >5 chars, non-numeric
candidates_1a = []
for _, row in unique_names.sample(frac=1).iterrows():
    name = str(row["norm_name"])
    tokens = name.split()
    ids = row["entity_ids"]
    if (2 <= len(tokens) <= 4 and len(name) > 8 and
        all(not t.isnumeric() for t in tokens) and
        hasattr(ids, '__len__') and len(ids) == 1):
        eid = str(ids[0])
        # Skip ISIN/bond entities
        if eid.startswith("isin-"):
            continue
        candidates_1a.append({
            "query": name,
            "target_entity_id": eid,
            "label": "TRUE_MATCH",
            "sub_type": "canonical_exact",
            "canonical_count": 1,
            "source": "collision_map_cc1"
        })
    if len(candidates_1a) >= 25:
        break

print(f"  Built {len(candidates_1a)} canonical exact queries")

# =====================================================
# BUCKET 1B: TRUE MATCH — 25 alias/variant (cc==1)
# =====================================================
print("\n[1B] Building TRUE MATCH alias/variant...")

# Get aliases where the entity maps to cc==1 in the collision map
candidates_1b = []
unique_name_set = set(unique_names["norm_name"].values)
harvest_shuffled = df_harvest.sample(frac=1)

for _, row in harvest_shuffled.iterrows():
    alias = str(row.get("alias", "")).strip()
    eid = str(row.get("entity_id", "")).strip()
    primary = str(row.get("primary_name", "")).strip()
    
    if not alias or not eid or eid.startswith("isin-"):
        continue
    
    tokens = alias.split()
    if len(tokens) < 2 or len(alias) < 8:
        continue
    
    # Must be different from the primary name (it's an alias, not canonical)
    if alias.lower() == primary.lower():
        continue
    
    # The alias itself should map to cc==1 in the collision map
    alias_lower = alias.lower().strip()
    if alias_lower in unique_name_set:
        candidates_1b.append({
            "query": alias,
            "target_entity_id": eid,
            "label": "TRUE_MATCH",
            "sub_type": "alias_variant",
            "canonical_count": 1,
            "source": "alias_harvest_cc1"
        })
    if len(candidates_1b) >= 25:
        break

print(f"  Built {len(candidates_1b)} alias/variant queries")

# =====================================================
# BUCKET 2A: HARD NEGATIVE — 25 exact collisions (cc>=2)
# =====================================================
print("\n[2A] Building HARD NEGATIVE exact collisions...")
collisions = df_map[df_map["canonical_count"] >= 2].copy()

candidates_2a = []
for _, row in collisions.sample(frac=1).iterrows():
    name = str(row["norm_name"])
    tokens = name.split()
    ids = row["entity_ids"]
    cc = int(row["canonical_count"])
    
    if (2 <= len(tokens) <= 4 and len(name) > 8 and
        all(not t.isnumeric() for t in tokens) and
        hasattr(ids, '__len__') and len(ids) >= 2 and
        not any(str(eid).startswith("isin-") for eid in ids[:3]) and
        2 <= cc <= 20):
        
        candidates_2a.append({
            "query": name,
            "target_entity_id": str(ids[0]),  # First entity for context
            "all_entity_ids": [str(x) for x in ids[:5]],
            "label": "HARD_NEGATIVE",
            "sub_type": "exact_collision",
            "canonical_count": cc,
            "source": "collision_map_cc_ge2"
        })
    if len(candidates_2a) >= 25:
        break

print(f"  Built {len(candidates_2a)} exact collision queries")

# =====================================================
# BUCKET 2B: HARD NEGATIVE — 25 hard semantic negatives
# =====================================================
print("\n[2B] Building HARD NEGATIVE semantic negatives...")

# Strategy: Take a real person name and swap/reorder/truncate tokens to create
# a query that is semantically similar but refers to a DIFFERENT entity.
# Use unique names (cc==1) and perturb them.

candidates_2b = []
used_names = set()

unique_persons = []
for _, row in unique_names.sample(frac=1).iterrows():
    name = str(row["norm_name"])
    tokens = name.split()
    ids = row["entity_ids"]
    if (2 <= len(tokens) <= 4 and len(name) > 8 and
        all(not t.isnumeric() for t in tokens) and
        hasattr(ids, '__len__') and len(ids) == 1 and
        not str(ids[0]).startswith("isin-")):
        unique_persons.append({
            "name": name,
            "tokens": tokens,
            "entity_id": str(ids[0])
        })
    if len(unique_persons) >= 200:
        break

# Generate perturbations
for i in range(min(len(unique_persons) - 1, 100)):
    p1 = unique_persons[i]
    p2 = unique_persons[i + 1]
    
    # Method 1: Token swap across entities (first name from p1, last name from p2)
    if len(p1["tokens"]) >= 2 and len(p2["tokens"]) >= 2:
        synthetic = f"{p1['tokens'][0]} {p2['tokens'][-1]}"
        if synthetic not in used_names and synthetic not in unique_name_set:
            used_names.add(synthetic)
            candidates_2b.append({
                "query": synthetic,
                "target_entity_id": p1["entity_id"],  # The "wrong" entity this could confuse
                "label": "HARD_NEGATIVE",
                "sub_type": "semantic_confusion",
                "canonical_count": 0,  # Novel combination
                "source": f"synthetic_swap({p1['name']},{p2['name']})"
            })
    
    if len(candidates_2b) >= 25:
        break

print(f"  Built {len(candidates_2b)} semantic negative queries")

# =====================================================
# BUCKET 3: ABSENT — 50 synthetic noise queries
# =====================================================
print("\n[3] Building ABSENT noise queries...")

# Load existing absent bucket if available
existing_absent_path = os.path.join(
    "/Users/senithalanerolle/.gemini/antigravity/brain/dcf33b9e-2dd3-4b21-a753-466819840bd1/scratch",
    "evaluation_set_pass1.json"
)
if os.path.exists(existing_absent_path):
    with open(existing_absent_path) as f:
        existing = json.load(f)
    candidates_3 = []
    for item in existing.get("absent", [])[:50]:
        candidates_3.append({
            "query": item["query"],
            "target_entity_id": None,
            "label": "ABSENT",
            "sub_type": "noise",
            "canonical_count": 0,
            "source": "evaluation_set_pass1_absent"
        })
else:
    # Fallback: generate synthetic
    noise_firsts = ["brahim", "michael", "tobbie", "huawei", "nicole", "david",
                    "globus", "penny", "artush", "ali", "basie", "john", "jane", "acme"]
    noise_lasts = ["luna", "pillay", "berrios", "sikolo", "mahlaba", "faku",
                   "khuluse", "mogale", "themba", "nkadimeng", "klerk", "doe", "smith", "ghost"]
    candidates_3 = []
    for fn in noise_firsts:
        for ln in noise_lasts:
            q = f"{fn} {ln} novel"
            candidates_3.append({
                "query": q,
                "target_entity_id": None,
                "label": "ABSENT",
                "sub_type": "noise",
                "canonical_count": 0,
                "source": "synthetic_novel"
            })
            if len(candidates_3) >= 50:
                break
        if len(candidates_3) >= 50:
            break

print(f"  Built {len(candidates_3)} absent/noise queries")

# =====================================================
# ASSEMBLE & SAVE
# =====================================================
eval_set = {
    "metadata": {
        "total_queries": len(candidates_1a) + len(candidates_1b) + len(candidates_2a) + len(candidates_2b) + len(candidates_3),
        "buckets": {
            "TRUE_MATCH": {
                "total": len(candidates_1a) + len(candidates_1b),
                "canonical_exact": len(candidates_1a),
                "alias_variant": len(candidates_1b)
            },
            "HARD_NEGATIVE": {
                "total": len(candidates_2a) + len(candidates_2b),
                "exact_collision": len(candidates_2a),
                "semantic_confusion": len(candidates_2b)
            },
            "ABSENT": {
                "total": len(candidates_3)
            }
        }
    },
    "true_match": candidates_1a + candidates_1b,
    "hard_negative": candidates_2a + candidates_2b,
    "absent": candidates_3
}

out_path = os.path.join(OUTPUT_DIR, "collision_eval_set.json")
with open(out_path, "w") as f:
    json.dump(eval_set, f, indent=2, ensure_ascii=False)

print(f"\n[DONE] Evaluation set saved to {out_path}")
print(f"  TRUE MATCH:    {eval_set['metadata']['buckets']['TRUE_MATCH']}")
print(f"  HARD NEGATIVE: {eval_set['metadata']['buckets']['HARD_NEGATIVE']}")
print(f"  ABSENT:        {eval_set['metadata']['buckets']['ABSENT']}")
