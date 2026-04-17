#!/usr/bin/env bash
source .venv/bin/activate

echo "--- Probe 1: Vladimir Putin ---" > test_10k.log
python scripts/indexing/02_smoke_test_retrieval.py --collection ekycense_v3_train_test10k --schema_filter Person --query_text "Vladimir Putin" >> test_10k.log 2>&1

echo "--- Probe 2: John Smith ---" >> test_10k.log
python scripts/indexing/02_smoke_test_retrieval.py --collection ekycense_v3_train_test10k --schema_filter Person --query_text "John Smith" >> test_10k.log 2>&1

echo "--- Probe 3: Иван Иванов ---" >> test_10k.log
python scripts/indexing/02_smoke_test_retrieval.py --collection ekycense_v3_train_test10k --schema_filter Person --query_text "Иван Иванов" >> test_10k.log 2>&1

echo "--- Probe 4: Gazprom ---" >> test_10k.log
python scripts/indexing/02_smoke_test_retrieval.py --collection ekycense_v3_train_test10k --schema_filter Organization --query_text "Gazprom" >> test_10k.log 2>&1

echo "--- Probe 5: XYZCrypto ---" >> test_10k.log
python scripts/indexing/02_smoke_test_retrieval.py --collection ekycense_v3_train_test10k --schema_filter CryptoWallet --query_text "XYZCrypto" >> test_10k.log 2>&1
