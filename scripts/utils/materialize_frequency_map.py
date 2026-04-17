import os, sys, json, hashlib, time
import pandas as pd
from datetime import datetime
from tqdm import tqdm
import unicodedata

# Configuration
TASK54_BASE = "reports/stage1_task5_4"
# Check for latest run or allow override via ENV
override_run = os.getenv('TASK54_RUN_DIR')
if override_run:
    RUN_DIR = override_run
else:
    RUN_DIR = sorted([d for d in os.listdir(TASK54_BASE) if d.startswith('run_')])[-1]
    
OUT_DIR = os.path.join(TASK54_BASE, RUN_DIR)

# Priority: ENV > Late-Harvest Parquet > Original Parquet
env_alias_path = os.getenv('ALIAS_PARQUET_PATH')
if env_alias_path and os.path.exists(env_alias_path):
    ALIAS_PATH = env_alias_path
else:
    # Check if a LIVE_HARVEST specifically exists in the run dir
    live_path = os.path.join(OUT_DIR, "B_aliases_person_LIVE_HARVEST.parquet")
    if os.path.exists(live_path):
        ALIAS_PATH = live_path
    else:
        # Fallback to the original filename
        ALIAS_PATH = os.path.join(OUT_DIR, "B_aliases_person.parquet")

# Use ALIAS_PATH as primary source if not overridden
env_primary_path = os.getenv('PRIMARY_PARQUET_PATH')
if env_primary_path and os.path.exists(env_primary_path):
    PRIMARY_SOURCE = env_primary_path
else:
    PRIMARY_SOURCE = ALIAS_PATH 

def normalize(text):
    if not text: return ""
    t = str(text)
    # Strip Qdrant point mapping (ID passage: Name) or (Name passage: Junk)
    if " passage: " in t:
        # If it starts with an ID (e.g. 0000151641t passage: Name)
        parts = t.split(" passage: ")
        if len(parts) > 1:
            # Heuristic: If part 0 is a hex/numeric ID, part 1 is the name
            if any(c.isdigit() for c in parts[0][:5]):
                t = parts[1]
            else:
                t = parts[0]
    elif t.startswith("passage: "):
        t = t[9:]
    
    return unicodedata.normalize('NFKC', t).lower().strip()

def main():
    print("="*60)
    print("Task 5.4 Phase F2.1: Bank-Grade Frequency Materialization")
    print("="*60)

    # 1. Load 5.2M Aliases
    print(f"\n[1/4] Loading 5.2M Aliases from {ALIAS_PATH}...")
    df_a = pd.read_parquet(ALIAS_PATH, columns=["entity_id", "alias"])
    df_a.rename(columns={"alias": "name"}, inplace=True)
    print(f"  Loaded {len(df_a)} aliases.")

    # 2. Add Primary Names (Source of Truth)
    print(f"\n[2/4] Loading 1.4M Primary Names from {PRIMARY_SOURCE}...")
    try:
        df_p = pd.read_parquet(PRIMARY_SOURCE, columns=["entity_id", "primary_name"])
        df_p.rename(columns={"primary_name": "name"}, inplace=True)
        df_p.drop_duplicates(inplace=True)
        print(f"  Loaded {len(df_p)} primary person records.")
    except Exception as e:
        print(f"  Error loading primary names: {e}")
        df_p = pd.DataFrame(columns=["entity_id", "name"])

    # 3. Combine and Normalize (The Zero-Assumption Merge)
    print("\n[3/4] Merging and Normalizing 6.6M+ strings...")
    df_total = pd.concat([df_a, df_p], ignore_index=True)
    df_total["norm_name"] = df_total["name"].apply(normalize)
    
    # 4. Compute Bank-Grade Metadata
    # --- Bank-Grade Forensic Aggregation ---
    print("\n[4/4] Computing Canonical Entity Uniqueness and ID collection...")
    
    # 1. Aggregate to get unique names, counts, and IDs
    # To save memory, we cast to string and join
    df_agg = df_total.groupby("norm_name").agg(
        entity_ids=("entity_id", lambda x: list(set(x))),
        freq_alias=("entity_id", "count")
    ).reset_index()
    
    # Redefine canonical_count as count of unique true canonical entities (not aliases) for this normalized name
    df_agg["canonical_count"] = df_agg["entity_ids"].apply(len)
    
    # Save parquet
    output_path = os.path.join(OUT_DIR, "B_bank_grade_collision_map_v4.parquet")
    df_agg.to_parquet(output_path, index=False)
    
    # Stats
    n_unique_names = len(df_agg)
    n_collisions = len(df_agg[df_agg["canonical_count"] > 1])
    print(f"\nSuccess. Frequency Map materialized for {n_unique_names} unique normalized names.")
    print(f"  Total collisions identified (canonical_count > 1): {n_collisions}")
    print(f"  Output: {out_path}")

    # Generate small JSON for high-speed engine loading of rare collisions (optional optimization)
    # But for now, we'll use the parquet.

if __name__ == "__main__":
    main()
