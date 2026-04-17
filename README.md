# EKYCense v3

**Multilingual eKYC Name-Screening System** — sanctions-list matching with fuzzy logic, embedding similarity, and hybrid ML.

---

## Architecture

```
ekycense_v3/
├── apps/
│   ├── api/            # FastAPI backend (routes, verify orchestrator)
│   └── ui/             # React + Vite + TailwindCSS frontend
├── packages/
│   ├── core/schemas/   # Pydantic request/response schemas
│   ├── data/           # ORM models, db.py, repositories/
│   ├── features/       # Lexical & semantic feature extractors
│   ├── infra/          # Config, structured logging
│   ├── models/         # Model loading & caching (model_store)
│   ├── preprocessing/  # Name validation, normalisation, tokenisation
│   └── reasoning/      # Fuzzy engine, identity gate, explainability
├── scripts/
│   ├── pipeline/       # 19 ordered data-pipeline scripts (01..12 + FT01..FT06)
│   ├── verification/   # 12 verification and integrity audit scripts
│   ├── run_api.py      # Start the API server
│   ├── run_preprocess.py  # Run the full pipeline
│   └── seed_demo_data.py  # Seed demo verifications
├── tests/              # pytest unit tests
├── data/               # Data files (gitignored)
├── models/             # Trained models (gitignored)
└── docs/               # Documentation
```

## Quick Start

```bash
# 1. Clone & enter the repo
git clone <repo-url>
cd ekycense_v3

# 2. Create a Python virtualenv
python -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt   # or: pip install fastapi uvicorn pydantic-settings sqlalchemy rapidfuzz jellyfish scikit-fuzzy sentence-transformers joblib pandas numpy

# 4. Copy environment
cp .env.example .env

# 5. Run the API
python scripts/run_api.py          # http://localhost:8000

# 6. Run the frontend (in another terminal)
cd apps/ui && npm install && npm run dev   # http://localhost:5173
```

## Running Tests

```bash
pytest tests/ -v
```

## Pipeline

The pipeline scripts in `scripts/pipeline/` process raw sanctions data into the parquet file and trained models:

```bash
python scripts/run_preprocess.py   # Runs 01..12 in order
```

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI, Pydantic v2, SQLAlchemy 2 |
| ML | sentence-transformers, scikit-fuzzy, joblib |
| NLP | rapidfuzz, jellyfish |
| Frontend | React 18, Vite, TailwindCSS, shadcn/ui |
| Database | SQLite (dev) / PostgreSQL (prod) |
