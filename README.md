---
title: GUIDO
emoji: 🧬
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

#  GUIDO — Multi-Omics Disease Risk Modeling System

A **research-use-only (RUO) multi-omics risk-modeling prototype** with a React UI. It is not approved or validated for clinical decision-making, diagnosis, prognosis, or treatment selection.

-  Experimental XGBoost and survival-analysis pipelines for transcriptomic cohort research
-  Optional Groq-based literature evidence summaries using retrieved PubMed abstracts
-  SHAP biomarker analysis with stability scoring across CV folds
-  React + Vite frontend served directly from the FastAPI container
-  Docker and cloud deployment configurations are provided, but are not evidence of production readiness
-  Model metrics and clinical interpretation require independent, endpoint-specific validation

---

##  Performance Evidence (Unverified)

The performance figures previously listed here could not be reconciled to a complete, reproducible evaluation record for every cohort and have been removed. Treat metrics in the dashboard and committed result artifacts as reported values, not independently verified clinical evidence.

- One retrieved [BRCA clinical evaluation artifact](results/TCGA-BRCA/evaluation_clinical.json) reports 847 training samples, validation AUROC 0.9986, and test AUROC 0.9993. These are artifact-reported results, not independently reproduced here; the previously published README table listed a different training count (852).
- The dashboard contains a separate set of hard-coded model and external-cohort metrics. Its GSE31210 cohort is listed as 226 patients in one location, while the risk-stratification counts total 158 ([dashboard data](ui/src/data/dashboardData.js)).
- The [scientific audit](docs/SCIENTIFIC_AUDIT.md) documents prior external-cohort contamination and preprocessing leakage concerns. Any current performance claim needs a dated report that identifies the model artifact, endpoint, label construction, split, cohort, and exclusion counts.

Model and result artifacts are stored under `models_artifacts/` and `results/`; many are tracked with Git LFS. Cohort directories, model artifacts, and an API-accepted cohort ID do not by themselves establish that a valid clinical model or evaluation is available for that cohort.

---

##  Architecture Overview

```
TCGA Data (UCSC Xena)
        
        
Preprocessing (log2-TPM, top HVGs)
        
        
XGBoost Clinical Model (5-fold CV)
        
         StandardScaler
         Feature alignment (embedded feature list)
         SHAP biomarker stability scoring
        
        
FastAPI  (/api/ui/predict)
        
         Prediction + probability
         Top-30 feature importances
         10-stage Biomedical AI Audit (Groq LLM)
                
                 PubMed abstract retrieval (NCBI Entrez)
                 LLM evidence scoring
                 Adversarial falsification
                 Biomarker Confidence Score (BCS)
        
        
React UI  (served at / from same container)
         Prediction form (CSV or JSON upload)
         Feature importance chart (Recharts)
         AI audit report viewer
         Export (PDF via browser print / JSON download)
        
        
MLflow tracking (optional, port 5000)
```

---

##  Project Structure

```
guido/
 src/
    api/
       app.py               # FastAPI + StaticFiles (serves React UI at /)
       pipeline.py          # Training, audit, biomarker pipelines
       schemas.py           # Pydantic request/response models
    data/
       acquisition.py       # GDC download
       xena_acquisition.py  # UCSC Xena download
       splitter.py
       synthetic_data.py
    models/
       baselines.py
       primary_model.py
       confidence_scoring.py
    shap_analysis/shap_runner.py
    literature/pubmed_retrieval.py
    llm/groq_validator.py
    validation/cross_cohort.py

 ui/                           # React + Vite frontend
    src/
       App.jsx               # Root + ErrorBoundary + footer
       components/
           PredictionForm.jsx
           PredictionResult.jsx
           FeatureChart.jsx
           ReportViewer.jsx
           ExportPanel.jsx   # Client-side PDF + JSON export
           Dashboard.jsx
           Navbar.jsx
           TypingTitle.jsx
    public/                   # logo.svg, quad-bl.jpg, fonts/
    .env                      # VITE_API_BASE=http://127.0.0.1:8000 (dev)
    .env.production           # VITE_API_BASE= (empty  relative URLs in Docker)
    .env.example

 models_artifacts/             # Model artifacts; tracked with Git LFS
    TCGA-{PROJECT}/
        xgboost_clinical_model.joblib
        xgboost_clinical_summary.json

 results/                      # Per-project result artifacts; tracked with Git LFS
    TCGA-{PROJECT}/
        stability_scores.json
        stable_biomarkers.csv
        patient_reports/

 config/settings.py
 Dockerfile                    # 3-stage: node UI build  python deps  runtime
 docker-compose.yml            # api + mlflow services
 .dockerignore
 .env.example
 requirements.txt
 run_pipeline.py
```

---

##  Local Development

### 1. Clone & set up environment

```bash
git clone https://github.com/Madhavkannank/guido.git
cd guido
cp .env.example .env
```

Edit `.env`:
```
GROQ_API_KEY=gsk_...           # from console.groq.com
ENTREZ_EMAIL=your@email.com    # for PubMed retrieval
```

### 2. Install Python dependencies

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

### 3. Start the backend

```bash
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

### 4. Start the frontend (separate terminal)

```bash
cd ui
npm install
npm run dev
#  http://localhost:5173
```

> The Vite dev server proxies `/api/*` to `http://127.0.0.1:8000` automatically.  
> No CORS issues in local dev.

### 5. API docs

```
http://localhost:8000/docs
```

---

##  Containerized Run (Research Only)

The Compose configuration builds the React UI and FastAPI container. This is a deployment mechanism, not a production-readiness or clinical-validation claim:

```bash
docker compose up --build
```

- **App (UI + API)**  http://localhost:8000
- **MLflow**  http://localhost:5000

Configure secrets for local use through the environment file; do not commit real credentials. Review the container configuration and secret handling before deploying outside a local development environment.

### Environment variables

```
GROQ_API_KEY=gsk_...
GROQ_MODEL=llama3-70b-8192
ENTREZ_EMAIL=your@email.com
API_HOST=0.0.0.0
API_PORT=8000
UI_ALLOWED_ORIGINS=https://your-domain.com
N_TOP_GENES=500
RANDOM_SEED=42
```

---

##  Deployment Targets (Not Validated)

Hugging Face Spaces and Render deployment notes are provided as starting points. Availability, resource limits, pricing, and suitability can change; confirm current provider terms and perform a deployment review before use.

1. Create Space at [huggingface.co/spaces](https://huggingface.co/spaces)  Docker  Public
2. Set Space secrets: `GROQ_API_KEY`, `ENTREZ_EMAIL`, `PORT=7860`
3. Push:
   ```bash
   git remote add hf https://huggingface.co/spaces/YOUR_USERNAME/guido
   git push hf main
   ```

### Render

1. New Web Service  Docker  connect GitHub repo
2. Set env vars in dashboard
3. Port: `8000` (the Dockerfile CMD uses `${PORT:-8000}`)

---

##  API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Liveness check |
| POST | `/api/ui/predict` | **Main UI endpoint** — CSV/JSON  prediction + audit |
| POST | `/train` | Full training pipeline |
| POST | `/evaluate` | Evaluate saved model (val or test split) |
| POST | `/biomarkers` | PubMed + LLM scoring + BCS |
| POST | `/literature` | Single-gene literature validation |
| POST | `/cross-cohort` | External cohort robustness check |
| POST | `/audit` | 10-stage biomedical AI audit |
| GET | `/evaluations/{project}` | Saved evaluation results |

---

##  Biomedical Audit Pipeline (Not a Safety Certification)

The API invokes the audit pipeline on UI predictions. The implementation computes a feature/sample ratio and flags selected biomarkers with stability below 0.5, then asks Groq to produce a structured audit report. Other audit text is model-generated, not a set of independently executed deterministic gates. Its verdict is not regulatory approval, clinical validation, or a deployment safety gate. If the audit raises an error, the API can return a static fallback report instead.

The report may contain `APPROVED`, `CONDITIONALLY_APPROVED`, or `REJECTED`; these are application outputs, not institutional or regulatory approvals.

---

##  Biomarker Confidence Score (BCS)

```
BCS = S  ((E_raw - 1) / 4)  (1 - V)
```

- **S** = Stability score  [0, 1] — fraction of CV folds where gene appears
- **E_raw** = Evidence strength (1–5) from LLM-graded PubMed abstracts
- **V** = Adversarial vulnerability  [0, 1]

The BCS is an experimental scoring heuristic and is not a clinically validated biomarker qualification.

---

##  LLM and Fallback Limitations

- Prompts instruct the LLM to ground evidence summaries in retrieved PubMed abstracts, but prompting and JSON parsing do not guarantee factual correctness or prevent hallucinations.
- The LLM is used for generated evidence/audit commentary; the primary prediction is computed by the model pipeline.
- The API also contains static fallback reports with hard-coded performance, biomarker, and clinical-guidance text. A fallback response is not individualized evidence and must not be interpreted as patient-specific advice.
- GUIDO is research-use-only. Do not use risk scores, generated commentary, or fallback content to guide diagnosis or treatment.

---

##  Training Pipeline

| Step | Script | Description |
|------|--------|-------------|
| 1 | `download_xena_cohorts.py`, `retrain_fixed.py` | Acquire and prepare cohort expression/outcome data |
| 2 | `retrain_fixed.py` | Define PFI/OS endpoint and landmark labels; deduplicate and split samples |
| 3 | `src/models/primary_model.py` | Fit baseline and primary classifiers; compare validation AUROC |
| 4 | `src/shap_analysis/shap_runner.py` | Estimate feature importance/stability |
| 5 | `src/literature/pubmed_retrieval.py` | Retrieve literature abstracts |
| 6 | `src/llm/groq_validator.py` | Generate evidence and adversarial-review outputs |
| 7 | `src/models/confidence_scoring.py` | Compute experimental BCS values |
| 8 | `src/validation/` | Cross-cohort and survival-analysis evaluation code |
| 9 | `src/api/app.py` | FastAPI endpoints and optional built-UI serving |
| 10 | `Dockerfile`, `docker-compose.yml` | Container build and local orchestration |

The primary-model gate compares validation AUROC with baseline results. A failed gate does not stop the pipeline: `src/api/pipeline.py` fits and saves an ElasticNet fallback, so the gate should not be described as a release or deployment blocker.

---

##  Cohort and Model Availability

The API recognizes multiple TCGA cohort identifiers, but prediction requires a valid clinical model artifact for the requested cohort or an applicable configured fallback model. Some cohorts named in the older performance table had no matching cohort-specific clinical model and evaluation file in the checked repository revision. A recognized cohort ID is not a guarantee of model availability or validated performance; the API may return `404` when no valid model is found.

---

##  Tests

```bash
pytest tests/ -v
```

---

##  Security Notes

- **Never commit `.env`** — it is gitignored
- Copy `.env.example`  `.env` and fill in real values
- In Docker, secrets are injected at runtime via `env_file:` — not baked into image
- Model and result artifacts are tracked using Git LFS; bulk source data and generated runtime data are managed separately. Check `.gitignore` and `.gitattributes` before adding files.
- Rotate your `GROQ_API_KEY` at [console.groq.com](https://console.groq.com) if ever exposed
#
