---
title: GUIDO
emoji: 🧬
colorFrom: green
colorTo: gray
sdk: docker

app_port: 7860
pinned: false
---

# GUIDO — Multi-Omics Disease Risk Modeling System

## About this project

GUIDO is a research-use-only (RUO) multi-omics oncology risk-modeling prototype with a FastAPI backend, optional Groq/PubMed literature audit layer, and a React + Vite frontend.
I built the full stack: data ingestion pipelines for TCGA/UCSC Xena, XGBoost/stacking ensemble and SHAP stability code, FastAPI serving endpoints, the React dashboard, Docker packaging, and scientific audit checks.
The hardest problem I solved was identifying and fixing silent bioinformatics bugs—external cohort contamination (`include_external=True`), pre-split batch normalization leakage, PFI/OS endpoint mixing, and misleading survival terminology—documented in [docs/SCIENTIFIC_AUDIT.md](docs/SCIENTIFIC_AUDIT.md).
Next, I am retraining the cohorts on Kaggle cloud GPUs with strict leak-free splits, probability calibration, and full cross-cohort validation.

> **Research Use Only:** This project is for research and experimentation. It is not validated or approved for clinical diagnosis, prognosis, or treatment decisions.

## AI Tools Declared

- **Antigravity (Google DeepMind)** — Audited the repo for secrets and env-var consistency, added `src/validation/diagnostics.py`, hardened `GET /evaluations/{project}`, added PMID verification in `src/llm/groq_validator.py`, tagged fallback audit responses, updated `retrain_fixed.py` for Kaggle GPU training, reconciled dashboard metrics with committed Git LFS artifacts, added regression tests, and updated this README.
- **Groq API (optional runtime feature)** — `llama-3.3-70b-versatile` (configurable via `GROQ_MODEL` / `GROQ_AUDIT_MODEL`) summarizes retrieved PubMed abstracts and generates audit commentary when `GROQ_API_KEY` is set.

*(Add any other AI tools used in earlier commits before final submission.)*

## Overview

- Transcriptomic risk-modeling pipelines using XGBoost / stacking ensembles and survival analysis (`TCGA` / UCSC Xena)
- SHAP biomarker stability scoring across CV folds
- Optional PubMed abstract retrieval (NCBI Entrez) and Groq LLM evidence/audit summaries
- Prediction diagnostics (`src/validation/diagnostics.py`) for collapse detection, low-event warnings, and confusion-matrix counts
- React + Vite dashboard served directly from the FastAPI container

## Project Structure

```text
guido/
├── config/settings.py            # Central env-based configuration
├── src/
│   ├── api/                      # FastAPI app, pipelines, schemas
│   ├── data/                     # GDC / Xena acquisition & splitting
│   ├── literature/               # PubMed (NCBI Entrez) retrieval
│   ├── llm/                      # Groq validator + PMID verification
│   ├── models/                   # Baselines, primary models, BCS scoring
│   ├── preprocessing/            # Feature selection & normalization
│   ├── shap_analysis/            # SHAP stability runner
│   └── validation/               # Cross-cohort evaluation & diagnostics
├── ui/                           # React + Vite frontend
├── models_artifacts/             # Saved models (Git LFS)
├── results/                      # Evaluation outputs (Git LFS)
├── tests/                        # Unit & integrity tests
├── scripts/                      # Data download, evaluation, audit scripts
├── retrain_fixed.py              # CLI training entrypoint
├── run_pipeline.py               # End-to-end pipeline script
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── requirements.txt
```

## Quick Start

### 1. Clone and configure environment

```bash
git clone https://github.com/Madhavkannank/guido.git
cd guido
cp .env.example .env
```

Fill in `.env` as needed (secrets are read only from environment variables):

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_AUDIT_MODEL=llama-3.3-70b-versatile
ENTREZ_EMAIL=your_email@example.com
ENTREZ_API_KEY=your_ncbi_api_key_here
N_TOP_GENES=100
RANDOM_SEED=42
API_HOST=0.0.0.0
API_PORT=8000
```

### 2. Backend

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

API docs are available at `http://127.0.0.1:8000/docs`.

### 3. Frontend (development)

```bash
cd ui
npm install
npm run dev
```

Runs at `http://localhost:5173` and proxies `/api/*` to the backend.

### 4. Docker

```bash
docker compose up --build
```

- App (UI + API): `http://localhost:8000`
- MLflow: `http://localhost:5000`

### 5. Training (Local or Kaggle Cloud GPU)

```bash
python retrain_fixed.py PAN-CANCER-ALL --device auto
```

Pre-split cohort batch normalization is **off by default** to avoid train/test leakage (use `--batch-norm` only if you explicitly want it).

#### Kaggle Cloud GPU Example

```bash
# In a Kaggle notebook cell with GPU accelerator enabled (T4 / P100):
!git clone https://github.com/Madhavkannank/guido.git
%cd guido
!pip install -q xgboost scikit-learn pandas numpy joblib torch

# Optional: point inputs/outputs at Kaggle paths (read-only input, writable working dir)
import os
os.environ["GUIDO_XENA_DIR"] = "/kaggle/input/tcga-xena"   # optional
os.environ["GUIDO_MODELS_DIR"] = "/kaggle/working/models_artifacts"
os.environ["GUIDO_RESULTS_DIR"] = "/kaggle/working/results"

!python retrain_fixed.py PAN-CANCER-ALL --device cuda --epochs 100
```

`--device auto` detects CUDA via PyTorch or `nvidia-smi` and falls back to CPU when no GPU is present.

## Measured Results (Committed Artifacts)

Metrics read directly from the repository's committed Git LFS artifacts under `results/` (not reproduced live in this session):

| Cohort / Artifact | Task | Samples (n) | Right / Wrong (or Events) | Key Metrics | Notes |
|---|---|---|---|---|---|
| `TCGA-BRCA/evaluation_clinical.json` | Tumor vs. normal (test) | 182 (1,211 total) | **181 right / 1 wrong** (TP=164, TN=17, FP=0, FN=1) | Acc `0.9945`, AUROC `0.9993` | Easier diagnostic task than survival |
| `TCGA-LUAD/evaluation_clinical.json` | Tumor vs. normal (test) | 87 (574 total) | **86 right / 1 wrong** (TP=77, TN=9, FP=0, FN=1) | Acc `0.9885`, AUROC `0.9957` | Same caveat |
| `TCGA-LUAD/predictions_test.csv` | Recurrence test split | 8 | **6 right / 2 wrong** (TP=0, TN=6, FP=0, FN=2) | Acc `0.7500`, AUROC `0.5000`, F1 `0.0000` | Constant-predictor collapse (`0.2479`) |
| `TCGA-PAN-CANCER-ALL/xgboost_clinical_summary.json` | 3-yr PFI (internal test) | 5,259 total | Per-sample matrix not saved | AUROC `0.8088`, C-index `0.7249`, Bal. Acc `0.7433`, Brier `0.1791` | Built with `master_matrix_fallback: true` |
| `external_validation_metabric_(breast_cancer).json` | External breast cohort | 1,980 | 803 events | AUROC `0.6626` (Δ `-0.1462`), C-index `0.5944`, ECE `0.2822` | Drop + miscalibration vs. TCGA |
| `external_validation_gse31210_(lung_adenocarcinoma).json` | External lung cohort | 158 | **2 events** | AUROC `0.9006`, AUPRC `0.0861`, C-index `0.8830`, ECE `0.4356` | Only 2 positive events; miscalibrated |

## Where It Fails and Why

- **Constant-predictor collapse on small splits:** In `TCGA-LUAD/predictions_test.csv` (`n=8`), every sample received `0.2479`, giving `AUROC = 0.50` and `F1 = 0.0`. `src/validation/diagnostics.py` now flags this automatically.
- **External domain shift & miscalibration:** RNA-seq (TCGA) vs. microarray (METABRIC/GSE31210) shift and missing post-hoc calibration cause drops in AUROC (`0.8088 → 0.6626` on METABRIC) and high ECE (`0.2822` and `0.4356`).
- **Tiny external event counts:** GSE31210 had only **2 positive events** in `n=158`, making headline AUROC unstable (`AUPRC = 0.0861`).
- **Historical leakage & contamination:** Earlier runs allowed `include_external=True` and pre-split batch z-scoring (fixed by defaulting `--batch-norm` off; see [docs/SCIENTIFIC_AUDIT.md](docs/SCIENTIFIC_AUDIT.md)).
- **Fallback LLM commentary:** When `GROQ_API_KEY` is unset or errors, the API returns a labeled fallback (`"source": "static_fallback"`, `"llm_verified": false`).

## Main API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Liveness check |
| `POST` | `/api/ui/predict` | CSV/JSON prediction + audit report |
| `POST` | `/train` | Run training pipeline |
| `POST` | `/evaluate` | Evaluate saved model (`val` or `test`) |
| `POST` | `/biomarkers` | PubMed + LLM scoring + BCS |
| `POST` | `/literature` | Single-gene literature check |
| `POST` | `/cross-cohort` | External cohort validation |
| `POST` | `/audit` | Biomedical audit pipeline |
| `GET` | `/evaluations/{project}` | Saved evaluation JSON for a project |

## Tests

```bash
# Integrity & diagnostic tests (stdlib + NumPy)
python3 -m unittest tests/test_diagnostics_and_integrity_fixes.py -v

# Full test suite (requires full dependencies installed)
pytest tests/ -v
```

## Notes & Limitations

- Model binaries and many JSON/CSV artifacts under `models_artifacts/` and `results/` are tracked with **Git LFS** — run `git lfs pull` if you need them locally.
- If `GROQ_API_KEY` is missing or an audit call fails, the API returns a labeled fallback report (`"source": "static_fallback"`, `"llm_verified": false`).
- Cited PMIDs returned by the LLM are checked against retrieved PubMed abstracts and unverified IDs are stripped.
- See [docs/SCIENTIFIC_AUDIT.md](docs/SCIENTIFIC_AUDIT.md) for known methodology issues and historical audit notes.

## Security

- Never commit `.env` or real API keys.
- Use `.env.example` as a template and pass secrets through environment variables at runtime.
