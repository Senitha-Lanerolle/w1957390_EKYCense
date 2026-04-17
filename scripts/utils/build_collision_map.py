"""
23_build_collision_map.py
Stage 1 Task 2 Forensic Pipeline (Phase B)
Generates the definitive Ambiguity Collision Text Dictionary from the raw preprocessed corpus.
"""

import os
import sys
import json
import polars as pl

RUN_DIR = sys.argv[2] if len(sys.argv) > 2 else "reports/stage1_modeling/latest"
F_DIR = f"{RUN_DIR}_task2_forensics" if not RUN_DIR.endswith('_forensics') else RUN_DIR
os.makedirs(os.path.join(F_DIR, "tables"), exist_ok=True)

print("=== STAGE 1 TASK 2 PHASE B: COLLISION MAPPING ===")
print("Loading all preprocessed splits...")

dfs = []
for s in ["train", "val", "test"]:
    path = f"data/preprocessed/{s}/entities_preprocessed.parquet"
    if os.path.exists(path):
        dfs.append(pl.read_parquet(path).select(["id", "schema", "script_type", "name_cleaned"]))

df = pl.concat(dfs).filter(pl.col("name_cleaned").is_not_null() & (pl.col("name_cleaned") != ""))

print("Grouping texts for collision counts...")
# Count unique entities per normalized text
col_map = df.group_by(["name_cleaned", "schema", "script_type"]).agg(
    pl.col("id").n_unique().alias("collision_count")
)

# Apply dynamic threshold policies
print("Applying strict quarantine thresholds (Person>=3, Other>=2)...")
quarantine = col_map.filter(
    ((pl.col("schema") == "Person") & (pl.col("collision_count") >= 3)) |
    ((pl.col("schema") != "Person") & (pl.col("collision_count") >= 2))
)

q_texts = quarantine["name_cleaned"].unique().to_list()
q_texts = [str(x) for x in q_texts] # ensure clean strings

print(f"Identified {len(q_texts)} mathematically ambiguous texts triggering policy bounds.")

with open(os.path.join(F_DIR, "AMBIGUOUS_COLLISION_DICTIONARY.json"), "w") as f:
    json.dump(q_texts, f, indent=4)

print("Generating collision reports...")
# Top 200
top_200 = col_map.sort("collision_count", descending=True).head(200)
top_200.write_csv(os.path.join(F_DIR, "tables", "top_200_collision_texts.csv"))

# collision stats summary
stats = {}
for schema in df["schema"].unique().to_list():
    for script in df.filter(pl.col("schema") == schema)["script_type"].unique().to_list():
        sc = col_map.filter((pl.col("schema") == schema) & (pl.col("script_type") == script))
        if sc.height > 0:
            stats[f"{schema}_{script}"] = {
                "max": sc["collision_count"].max(),
                "p99": sc["collision_count"].quantile(0.99),
                "p95": sc["collision_count"].quantile(0.95),
                "p50": sc["collision_count"].quantile(0.50),
            }

with open(os.path.join(F_DIR, "tables", "collision_stats_summary.json"), "w") as f:
    json.dump(stats, f, indent=4)

print("Phase B Map Created.")
