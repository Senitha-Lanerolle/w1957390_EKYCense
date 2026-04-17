#!/usr/bin/env python
"""Seed the API with the demo set (hits POST /api/v1/verify-name)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

# Ensure project root is on sys.path
_root = Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import requests

BASE_URL = "http://127.0.0.1:8000"
VERIFY_PATH = "/api/v1/verify-name"

DEMO_INPUTS = [
    {"full_name": "Mahinda Rajapaksa", "country": "LK", "top_k": 5},
    {"full_name": "Mahinda Rajapakshe", "country": "LK", "top_k": 5},
    {"full_name": "Mahinda Rajapaksha", "country": "LK", "top_k": 5},
    {"full_name": "M. Rajapaksa", "country": "LK", "top_k": 5},
    {"full_name": "මහින්ද රාජපක්ෂ", "country": "LK", "top_k": 5},
    {"full_name": "අருණ් குமார்", "country": "LK", "top_k": 5},
    {"full_name": "Arun Kumar", "country": "LK", "top_k": 5},
    {"full_name": "Алексей Смирнов", "country": "RU", "top_k": 5},
    {"full_name": "Aleksei Smirnov", "country": "RU", "top_k": 5},
    {"full_name": "François L'Écuyer", "country": "FR", "top_k": 5},
    {"full_name": "Li Wei", "country": "CN", "top_k": 5},
    {"full_name": "Michael Johnson", "country": "US", "top_k": 10},
    {"full_name": "محمد عبد الله", "country": "SA", "top_k": 5},
    {"full_name": "張偉", "country": "CN", "top_k": 5},
    {"full_name": "Γεώργιος Παπαδόπουλος", "country": "GR", "top_k": 5},
]


def main() -> None:
    url = f"{BASE_URL}{VERIFY_PATH}"
    ok = fail = 0

    for i, payload in enumerate(DEMO_INPUTS, start=1):
        try:
            r = requests.post(url, json=payload, timeout=120)
            if 200 <= r.status_code < 300:
                ok += 1
                data = r.json()
                print(
                    f"[{i:02}] OK  {payload['full_name']}"
                    f"  -> decision={data.get('decision')}, risk={data.get('risk_level')}, "
                    f"hits={len(data.get('top_hits', []))}"
                )
            else:
                fail += 1
                print(f"[{i:02}] FAIL {payload['full_name']}  -> {r.status_code}: {r.text[:200]}")
        except Exception as e:
            fail += 1
            print(f"[{i:02}] ERROR {payload['full_name']} -> {e}")

        time.sleep(0.2)

    print(f"\nDone. success={ok}, failed={fail}")


if __name__ == "__main__":
    main()
