"""
Generate 50,000 Shadow Evaluation Queries for Stage 1 Task 6 Validation.

Sampling Controls:
- Source diversity (Canonical, Alias, Synthetic)
- Script diversity (Latin vs Non-Latin)
- Name geometry (Short vs Long)
- Structural stress (Collision-heavy)
"""

import os
import re
import random
import pandas as pd
import json

random.seed(42)

# --- Config ---
BASE_RUN = "reports/stage1_task5_4/run_20260412_234733"
MAP_PATH = os.path.join(BASE_RUN, "B_bank_grade_collision_map_v4.parquet")
HARVEST_PATH = os.path.join(BASE_RUN, "B_aliases_person_LIVE_HARVEST.parquet")
OUTPUT_DIR = "reports/stage1_task6_validation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def is_latin(text):
    return bool(re.match(r'^[a-zA-Z0-9\s.,\-\'\"()]+$', text))

print(f"[Shadow] Loading collision map: {MAP_PATH}")
df_map = pd.read_parquet(MAP_PATH)
print(f"[Shadow] Loading alias harvest: {HARVEST_PATH}")
df_harvest = pd.read_parquet(HARVEST_PATH)

queries = []
used_queries = set()

# 1. Canonical Sampling (15,000)
print("[Shadow] Sampling Canonical names...")
# Split into Unique and Collision
df_unique = df_map[df_map["canonical_count"] == 1].sample(n=min(len(df_map[df_map["canonical_count"]==1]), 5000))
df_coll = df_map[df_map["canonical_count"] >= 2].sample(n=min(len(df_map[df_map["canonical_count"]>=2]), 10000))

for name in df_unique["norm_name"]:
    queries.append({"query": str(name), "source": "canonical_unique", "script": "latin" if is_latin(str(name)) else "non_latin"})
    used_queries.add(str(name))

for name in df_coll["norm_name"]:
    queries.append({"query": str(name), "source": "canonical_collision", "script": "latin" if is_latin(str(name)) else "non_latin"})
    used_queries.add(str(name))

# 2. Alias Sampling (15,000) with Script Diversity
print("[Shadow] Sampling Aliases...")
df_alias_non_latin = df_harvest[df_harvest["alias"].apply(lambda x: not is_latin(str(x)))].sample(frac=1)
df_alias_latin = df_harvest[df_harvest["alias"].apply(lambda x: is_latin(str(x)))].sample(frac=1)

count_nl = 0
for alias in df_alias_non_latin["alias"]:
    a = str(alias).strip()
    if a not in used_queries and len(a) > 2:
        queries.append({"query": a, "source": "alias_non_latin", "script": "non_latin"})
        used_queries.add(a)
        count_nl += 1
    if count_nl >= 7500: break

count_l = 0
for alias in df_alias_latin["alias"]:
    a = str(alias).strip()
    if a not in used_queries and len(a) > 2:
        queries.append({"query": a, "source": "alias_latin", "script": "latin"})
        used_queries.add(a)
        count_l += 1
    if count_l >= 7500: break

# 3. Geometry & Structural Stress (10,000)
print("[Shadow] Sampling Geometry/Stress names...")
# Short names (e.g., just initials or very short tokens)
short_candidates = df_map[df_map["norm_name"].str.len() < 5].sample(frac=1)
count_short = 0
for name in short_candidates["norm_name"]:
    n = str(name).strip()
    if n not in used_queries:
        queries.append({"query": n, "source": "stress_short", "script": "latin" if is_latin(n) else "non_latin"})
        used_queries.add(n)
        count_short += 1
    if count_short >= 5000: break

# Long names (5+ tokens)
long_candidates = df_map[df_map["norm_name"].apply(lambda x: len(str(x).split()) >= 4)].sample(frac=1)
count_long = 0
for name in long_candidates["norm_name"]:
    n = str(name).strip()
    if n not in used_queries:
        queries.append({"query": n, "source": "stress_long", "script": "latin" if is_latin(n) else "non_latin"})
        used_queries.add(n)
        count_long += 1
    if count_long >= 5000: break

# 4. Synthetic Noise (10,000)
print("[Shadow] Generating Synthetic Noise...")
noise_firsts = ["brahim", "michael", "tobbie", "huawei", "nicole", "john", "jane", "alex", "sergei", "maria", "li", "wei", "ali", "mohamed", "vladimir"]
noise_lasts = ["luna", "pillay", "berrios", "sikolo", "mahlaba", "doe", "smith", "white", "black", "ivanov", "chen", "khan", "rossi", "muller"]
suffixes = ["inc", "ltd", "corp", "novel", "test", "noise", "phantom"]

count_syn = 0
for i in range(10000):
    fn = random.choice(noise_firsts)
    ln = random.choice(noise_lasts)
    sfx = random.choice(suffixes) if random.random() > 0.5 else ""
    q = f"{fn} {ln} {sfx}".strip()
    if q not in used_queries:
        queries.append({"query": q, "source": "synthetic_noise", "script": "latin"})
        used_queries.add(q)
        count_syn += 1
    if count_syn >= 10000: break

# Shuffle and Save
random.shuffle(queries)
final_queries = queries[:50000]

# Output
out_path = os.path.join(OUTPUT_DIR, "shadow_queries_50k.json")
with open(out_path, "w") as f:
    json.dump({"metadata": {"count": len(final_queries)}, "queries": final_queries}, f, indent=2, ensure_ascii=False)

print(f"\n[DONE] Generated {len(final_queries)} shadow queries in {out_path}")
print("Breakdown by Source:")
stats = pd.DataFrame(final_queries)["source"].value_counts()
print(stats)
