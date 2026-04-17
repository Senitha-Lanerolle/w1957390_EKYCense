#!/usr/bin/env python3
"""Master script to reset and seed the EKYCense demo environment."""
import os
import sys
import time
import requests
from pathlib import Path

# Ensure project root is on sys.path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.demo_data import DEMO_SCENARIOS

BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
VERIFY_ENDPOINT = f"{BASE_URL}/api/v1/verify-name"

def prepare_demo():
    print("=== EKYCense Demo Environment Preparation ===")
    
    # 1. Clear State
    print("\n[1/3] Resetting application state...")
    from scripts.clear_demo_state import clear_db
    clear_db()

    # 2. Check API Health
    print("\n[2/3] Checking API health...")
    try:
        r = requests.get(f"{BASE_URL}/", timeout=5)
        if r.status_code == 200:
            print(f"API is UP: {r.json()}")
        else:
            print(f"ERROR: API returned {r.status_code}. Make sure the server is running.")
            return
    except Exception as e:
        print(f"ERROR: Could not connect to API at {BASE_URL}: {e}")
        print("Please start the API server first (e.g., python scripts/run_api.py)")
        return

    # 3. Seeding
    print("\n[3/3] Ingesting curated demo dataset...")
    
    # We set a header to indicate demo ingestion if needed, 
    # but the backend will respect the .env DEMO_MODE setting.
    headers = {"X-Demo-Environment": "true"}
    
    success_count = 0
    for i, scenario in enumerate(DEMO_SCENARIOS, start=1):
        cat = scenario["category"]
        payload = scenario["query"]
        print(f"  ({i}/{len(DEMO_SCENARIOS)}) Seeding: {cat} - '{payload['full_name']}'...")
        
        try:
            resp = requests.post(VERIFY_ENDPOINT, json=payload, headers=headers, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                print(f"    - SUCCESS: decision={data['decision']}, risk={data['risk_level']}")
                success_count += 1
            else:
                print(f"    - FAILED ({resp.status_code}): {resp.text[:100]}")
        except Exception as e:
            print(f"    - ERROR: {e}")
        
        # Small delay to keep logs clean
        time.sleep(0.1)

    print(f"\nDemo preparation COMPLETE. {success_count}/{len(DEMO_SCENARIOS)} scenarios ingested.")
    print("\nYou can now open the UI at http://localhost:5173/console/cases to start the demo.")

if __name__ == "__main__":
    prepare_demo()
