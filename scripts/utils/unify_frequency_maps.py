import os
import json
import pandas as pd
import sys

# Add current directory to path to ensure src is importable
sys.path.append(os.getcwd())

def build_unified_frequency_map():
    # Paths
    task54_base = 'reports/stage1_task5_4/'
    run_dir = sorted([d for d in os.listdir(task54_base) if d.startswith('run_')])[-1]
    work_dir = os.path.join(task54_base, run_dir)
    
    canonical_path = os.path.join(work_dir, "global_norm_name_counts_person.parquet")
    alias_path = os.path.join(work_dir, "B_alias_frequency_map.parquet")
    
    if not os.path.exists(canonical_path) or not os.path.exists(alias_path):
        print(f"Error: Required parquets missing in {work_dir}")
        return

    print("Loading frequency maps...")
    df_c = pd.read_parquet(canonical_path) # norm_name, count
    df_a = pd.read_parquet(alias_path)    # name_norm, count
    
    # Standardize columns
    df_c = df_c.rename(columns={"norm_name": "name_norm", "count": "count_c"})
    df_a = df_a.rename(columns={"count": "count_a"})
    
    print(f"Canonical unique names: {len(df_c)}")
    print(f"Alias unique names: {len(df_a)}")
    
    # Outer join to get all names
    df_unified = pd.merge(df_c, df_a, on="name_norm", how="outer").fillna(0)
    
    # The effective frequency is the sum of counts? No, it's the number of UNIQUE entities 
    # that present this name. Since an entity might present the same string as both a primary 
    # name and an alias, simple sum might overcount if they are the SAME entity.
    # However, for SAFETY (Collision Policy), overcounting is BETTER than undercounting.
    # Bank-grade rule: If "John Smith" appears 1 time in primary and 1 time in alias, 
    # it might be the same person. But if it's 2 different entities, we must REVIEW.
    # For now, we take max(count_c, count_a) or sum?
    # Actually, the most conservative is sum, but for most cases max is fine.
    # Let's use sum to be absolutely collision-safe.
    df_unified["count_unified"] = df_unified["count_c"] + df_unified["count_a"]
    
    out_path = os.path.join(work_dir, "B_unified_frequency_map.parquet")
    df_unified[["name_norm", "count_unified"]].to_parquet(out_path, index=False)
    
    print(f"Unified frequency map saved to {out_path}")
    print(f"Unified unique names: {len(df_unified)}")
    print(f"Max frequency: {df_unified['count_unified'].max()}")

if __name__ == '__main__':
    build_unified_frequency_map()
