#!/bin/bash
set -e

source .venv/bin/activate
export PYTHONPATH=.

RUN_DIR="reports/preprocessing_verification/run_final_eval"
PREPROCESSED_BASE="data/preprocessed"
UPSTREAM="data/processed/entities_standardized.parquet"
SPLITS="reports/splits/run_2026_02_16_split/tables/entity_splits.parquet"

echo "Starting Verification Suite..."
mkdir -p "$RUN_DIR"/{logs,checks,samples,tables,validations}

python scripts/verification/00_load_and_schema.py --run_dir "$RUN_DIR" --preprocessed_base "$PREPROCESSED_BASE" --upstream_entities "$UPSTREAM"
python scripts/verification/01_integrity_and_splits.py --run_dir "$RUN_DIR" --preprocessed_base "$PREPROCESSED_BASE" --splits_file "$SPLITS"
python scripts/verification/02_token_hygiene_and_lists.py --run_dir "$RUN_DIR" --preprocessed_base "$PREPROCESSED_BASE"
python scripts/verification/03_normalisation_correctness.py --run_dir "$RUN_DIR" --preprocessed_base "$PREPROCESSED_BASE"
python scripts/verification/04_leakage_and_scaling.py --run_dir "$RUN_DIR" --preprocessed_base "$PREPROCESSED_BASE"
python scripts/verification/05_distribution_and_drift.py --run_dir "$RUN_DIR" --preprocessed_base "$PREPROCESSED_BASE"
python scripts/verification/06_multilingual_and_embedding_checks.py --run_dir "$RUN_DIR" --preprocessed_base "$PREPROCESSED_BASE"
python scripts/verification/07_id_schema_logic_checks.py --run_dir "$RUN_DIR" --preprocessed_base "$PREPROCESSED_BASE"
python scripts/verification/08_fuzzy_and_explainability_checks.py --run_dir "$RUN_DIR" --preprocessed_base "$PREPROCESSED_BASE"
python scripts/verification/09_worst_case_and_performance.py --run_dir "$RUN_DIR" --preprocessed_base "$PREPROCESSED_BASE"
python scripts/verification/11_final_system_certification.py --run_dir "$RUN_DIR" --preprocessed_base "$PREPROCESSED_BASE"
python scripts/verification/12_report_generation_pack.py --run_dir "$RUN_DIR"

echo "Verification Suite Complete! Check $RUN_DIR/GO_NO_GO.json"
