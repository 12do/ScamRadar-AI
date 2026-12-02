# Scam Radar — AI Core (MoMo Tech Contest 2026)

> **Human Centered. AI Powered. Evidence Driven.**  
> AI-powered Vietnamese scam risk scoring (`0–100%` calibrated) and unsupervised scam campaign detection system, built for **MoMo Tech Contest 2026** (*Imagine the Future Workspace*).

---

## 1. Overview

**Scam Radar** detects, aggregates, and warns users about online scam campaigns **before** a financial transaction takes place. Individual reports often contain only partial clues (a phone number, bank account, suspicious URL, or SMS screenshot); by aggregating reports via semantic embeddings and privacy-preserving entity linkage, one report today helps protect many users tomorrow.

### Core AI Architecture (`DEC-010` → `DEC-013` → `DEC-014` → `DEC-015`)
1. **Single-Pass Binary Risk % Model (`ml/inference.py` — `LoRARiskModelService`):**
   - Backbone: `BAAI/bge-m3` fine-tuned with **LoRA `r=8`** (`0.32%` trainable parameters = 1.84M / 569.6M) on 6,181 100% clean-license Vietnamese samples, followed by **Platt Calibration** (`calibrator.joblib`).
   - Deployed with `merge_and_unload()` (**0% LoRA CPU overhead**): **1 single forward pass** (`max_length=256`) produces both:
     - Calibrated **Scam Risk % (`0–100%`)** with 3-zone routing (`< 35%` / `35%–80%` Gemini review / `>= 80%`) + deterministic **Safety Guardrail** & **PSA Routing Guard**.
     - **1024-dim L2-normalized `[CLS]` embedding** reused directly for `pgvector` retrieval & Campaign Engine.
2. **Unsupervised Campaign Engine (`ml/campaign_engine.py`):**
   - Privacy-preserving entity extraction using **HMAC-SHA256** (`SCAM_RADAR_HMAC_KEY`) and mandatory PII anonymization (`[PHONE]`, `[NUMBER]`, `[EMAIL]`) before any LLM call (`DEC-005`).
   - 2-tier clustering (Online 4-branch linking + Batch HDBSCAN), **Campaign Priority Score (`0–100`)**, and lightweight hybrid summarization (**c-TF-IDF + Gemini API**).
3. **Human-in-the-Loop Verification (`DEC-003`):**
   - Three non-definitive outcomes: `Verified Scam` *(only after human reviewer approval)*, `Potential Risk`, and `No Warning Data Found` *(never claims an entity is "safe")*.

---

## 2. Model Evolution & Experimental Results (V1 → V4.1)

All internal evaluations below are measured with **Zero Leakage** on `data_processed/text/test_vi_internal.csv` (`n = 254`, 100% real Vietnamese SMS). Full ablation logs, OOD stress-test results (`Duy_test_v7.0.csv`, `n = 3,335`), and design rationale are documented in [`ml/MODEL_DEVELOPMENT_GUIDE_V1_TO_V4_1.md`](ml/MODEL_DEVELOPMENT_GUIDE_V1_TO_V4_1.md).

| Version | Architecture & Training Data | `[Original]` Macro-F1 / PR-AUC | `[Realistic]` Macro-F1 / PR-AUC | `[NoAcc]` Macro-F1 | `[NoAcc]` Recall @ 1% FPR | `[NoAcc]` Brier | Status |
|---|---|---:|---:|---:|---:|---:|---|
| **V1** | Frozen `bge-m3` + Ensemble (`B3_vi_plus_vispam`, 25% unacc) | 0.9373 / 0.9799 | 0.9373 / 0.9833 | 0.8871 | 0.5429 | 0.0642 | Archived |
| **V2** | Frozen `bge-m3` + Ensemble (`V2_1_vi_1C_full`, 4,866 VI, 100% unacc + 56 HN) | 0.9609 / 0.9777 | 0.9606 / 0.9803 | 0.9023 | 0.7714 | 0.0438 | Archived |
| **V3** | Frozen `bge-m3` (`V3_1_hoangvt_caller_w03`, 18,210 VI) | 0.9609 / — | — | 0.9316 | 0.8429 | 0.0426 | Dropped *(license: null)* |
| **Frozen V4** | Frozen `bge-m3` (`V4_4_v2_targeted_w035`, 5,801 VI, clean license) | 0.9367 / — | — | 0.9423 | 0.6857 | 0.0432 | Archived |
| **LoRA V4** | `BAAI/bge-m3` + LoRA `r=8` (5,801 VI, `DEC-013`) | 0.9408 / 0.9885 | 0.9656 / 0.9908 | 0.9507 | 0.8429 | 0.0278 | Archived |
| **LoRA V4.1** | **`BAAI/bge-m3` + LoRA `r=8` (6,181 VI, `DEC-014`)** | **0.9554 / 0.9874** | **0.9554 / 0.9896** *(R@1% `0.9000`)* | **0.9609** | **0.8857** | **0.0229** | **Production** |

> **OOD Stress-Test (`Duy_test_v7.0.csv`, `n = 2,573` binary):** LoRA V4.1 improved Macro-F1 from `0.7604` → **`0.8694`** (`+10.90%`), Recall @ 1% FPR by **2.4x** (`0.2633` → **`0.6307`**), and cut high-risk false positives on legitimate messages by **6.2x** (`19.6%` → **`3.15%`**).

---

## 3. Repository Structure

```text
ScamRadar-AI/
├── ml/
│   ├── inference.py                         # Production LoRARiskModelService + Safety & PSA Guardrails
│   ├── campaign_engine.py                   # Unsupervised Campaign Engine + HMAC Entity Extractor + Summarizer
│   ├── features.py                          # PII sanitization, diacritics normalization, feature extractors
│   ├── train_risk_model.py                  # Modular training & calibration pipeline (Frozen baseline)
│   ├── BACKEND_INTEGRATION_README.md        # FastAPI integration guide for Backend team
│   ├── MODEL_DEVELOPMENT_GUIDE_V1_TO_V4_1.md# Full V1 → V4.1 experimental report
│   ├── scamradar-v1-momo-techday-26.ipynb   # Executed Kaggle notebook (V1) with saved outputs
│   ├── scamradar-v2-momo-techday-26.ipynb   # Executed Kaggle notebook (V2) with saved outputs
│   ├── scamradar-v3-momo-techday-26.ipynb   # Executed Kaggle notebook (V3) with saved outputs
│   ├── scamradar-v4-momo-techday-26.ipynb   # Executed Kaggle notebook (Frozen V4 + LoRA V4) with saved outputs
│   ├── scamradar-v4-1-momo-techday-26.ipynb # Executed Kaggle notebook (LoRA V4.1 Production) with saved outputs
│   ├── kaggle_campaign_engine_eval.ipynb    # Campaign Engine evaluation notebook
│   └── artifacts/
│       ├── bge_m3_lora_v4_1/                # PRODUCTION model (LoRA adapter + Platt calibrator)
│       ├── bge_m3_lora_v4/                  # Archived LoRA V4 adapter
│       ├── risk_model_bundle_v4.joblib      # Archived Frozen V4 bundle
│       ├── risk_model_bundle_v2.joblib      # Archived Frozen V2 bundle
│       └── risk_model_bundle_v1.joblib      # Archived Frozen V1 bundle
├── scripts/                                 # Data EDA, cleaning, zero-leakage split & simulation scripts
├── tests/                                   # Unit tests (Campaign Engine)
├── data_processed/                          # Clean-license processed datasets, URL lookup & simulated campaigns
├── data_raw/                                # EDA_REPORT.md & MANIFEST.md (raw files excluded via .gitignore)
├── PROJECT_GUIDE.md                         # Project specification & collaboration principles
├── PROJECT_STATE.md                         # Operational progress & milestones
├── DECISION_LOG.md                          # Architecture & technical decision records (DEC-001+)
├── scam-datasets.md                         # Dataset inventory & license audit
├── requirements.txt                         # Python dependencies
└── .gitignore                               # Excludes raw data, secrets, and license:null artifacts
```

---

## 4. Quick Start

```bash
pip install -r requirements.txt
pytest tests/
```

### Run Production Risk Inference (`LoRA V4.1`)
```python
from ml.inference import LoRARiskModelService

svc = LoRARiskModelService(
    adapter_dir="ml/artifacts/bge_m3_lora_v4_1",
    device="cpu",
    max_length=256,
    merge_adapter=True,
)
result = svc.predict_risk("Tai khoan cua ban bi khoa, bam link de xac minh ngay!")
print(result["risk_percent"], result["result_level"], result["confidence_band"])
# result["embedding"] -> 1024-dim L2-normalized numpy vector for pgvector / Campaign Engine
```

See [`ml/BACKEND_INTEGRATION_README.md`](ml/BACKEND_INTEGRATION_README.md) for the complete FastAPI integration guide (including `CampaignEngine`, HMAC entity hashing, and Gemini API routing).

---

## 5. Data, Licenses & AI Tools Disclosure

- **Public Datasets Used in Production Training (`100%` clean license):**
  - `vietnamese_sms_dataset` (CC BY 4.0) — deduplicated and split with verified zero leakage (`train_vi_only.csv`, `val_vi.csv`, `test_vi_internal.csv`).
  - `ViSpamReviews` — *Van Dinh, C., Luu, S. T., & Nguyen, A. G. T. (2022). Detecting Spam Reviews on Vietnamese E-Commerce Websites.*
  - `PhishVN` & `Phishing.Database` — cleaned URL lookup (`data_processed/url_lookup/phishing_lookup_vn.csv`).
  - **Excluded from Production & Repo:** `hoangvt2501/data_scam` (`license: null`) was evaluated only in V3 experiments and explicitly excluded from Production (`DEC-013`, `DEC-014`) and from this repository.
- **Synthetic / Team-Created Data Disclosure:**
  - `train_aux_vi_targeted_v4.csv` (552 rows) and `train_aux_vi_targeted_v4_1.csv` (380 rows) are source-tagged LLM-generated contrastive pairs restricted strictly to **Train only** (`sample_weight = 0.35`, never used in Val/Test).
  - `data_processed/campaigns/simulated_campaigns_v8.csv` and `test_6_campaigns_hard.csv` are simulated campaign datasets used solely for Campaign Engine evaluation and demonstration, never presented as real victim reports.
- **Open-Source Models & AI Tools:**
  - Pretrained backbone: `BAAI/bge-m3` (MIT License); OCR: `PaddleOCR` (Apache-2.0); Selective LLM API: Google Gemini API.
  - AI-assisted development environment: Google Antigravity.
