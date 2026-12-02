# PROJECT STATE — SCAM RADAR

**Project:** Scam Radar (MoMo Tech Contest 2026)  
**Last Updated:** November 28, 2026  
**Source of Truth Policy:** This file tracks the current operational state of the project. Progress must be verified here and never inferred solely from the initial plan in `PROJECT_GUIDE.md`.

---

## 1. Current Development Phase

- **Phase:** Phase 2 (**Binary Risk % Model `LoRA V4.1` (`DEC-014`) & 2-Tier Unsupervised Campaign Engine (`DEC-015`) Completed & Benchmarked** → Next: **Manual Test / Gemini Zero-shot Benchmark** and **Backend/Frontend Integration & Deployment**).
- **Team Structure:** 3 first-year AI students:
  - **Project Owner (AI Lead):** Dataset pipeline, `bge-m3` + calibrated Binary Risk % Model (V1 → V2 → V3 → V4), Unsupervised Clustering / Campaign Engine, experimental evaluation.
  - **Member 2 (Backend & Infra):** FastAPI, Supabase/Neon (`pgvector`), Regex/HMAC/PII Anonymizer, `PaddleOCR`, Gemini API integration, Hugging Face Spaces (Docker 16GB) + UptimeRobot deployment.
  - **Member 3 (Frontend & Deliverables):** Standalone mobile-first Next.js UI (Scam Checker + minimal Fraud Ops Review UI), Vercel deployment, team manual test set, Slide deck, 1-page PDF guide, ≤3-min demo video.
- **Deadlines:** Qualifying Round submission **December 3, 2026, 23:59** (5 days remaining); live online operation required through **December 11, 2026** (Final Round).

---

## 2. Completed Tasks

- [x] **Team registration** for MoMo Tech Contest 2026 completed.
- [x] **Core governance, product scope, privacy, AI strategy, infra & UX locked** (`DEC-001`, `DEC-002`, `DEC-003`, `DEC-005`, `DEC-007`, `DEC-009`, `DEC-010`, `DEC-011`, `DEC-012` — all `Approved`):
  - **AI (Option A1 — `DEC-010`):** Frozen `BAAI/bge-m3` + **1 trained supervised Binary Risk Model with probability calibration (0–100% risk score)** + **Unsupervised Campaign Clustering** (HDBSCAN + Campaign Engine + Gemini auto-naming/summarization) + **direct lookup** of phone numbers & URLs against known scam/phishing datasets & HMAC DB.
  - **Scope & Privacy (`DEC-003`, `DEC-005`):** Two interfaces (Scam Checker + minimal Fraud Ops Review UI), 3 non-definitive outcomes (`Verified Scam` only after human approval), HMAC-SHA256 entity storage & mandatory PII anonymization before LLM calls.
  - **OCR, LLM, Infra & UX (`DEC-007`, `DEC-009`, `DEC-011`, `DEC-012`):** `PaddleOCR`, `Google Gemini API`, HF Spaces (Docker 16GB) + UptimeRobot, Vercel, Supabase/Neon (`pgvector`), standalone mobile-first UI separating Check vs. Report.
- [x] **Dataset curation & license audit completed** in `scam-datasets.md`.
- [x] **Step 1 & Step 2 — Public Dataset Download (`data_raw/`) & Automated EDA (`scripts/eda_data_raw.py`, `data_raw/EDA_REPORT.md`):**
  - Downloaded & verified P0/P1/P2 datasets (`PhishVN v5`, `vietnamese_sms_dataset`, `Mishra & Soni`, `BothBosu`, `ViSpamReviews`, `Phishing.Database`, `hoangvt2501/data_scam`).
  - Caught 28 overlapping rows in `p0_vietnamese_sms`, 92 raw 9–16 digit PII hits + 6 emails, label casing bugs in `Mishra`, and 16,855 duplicates in `PhishVN`.
- [x] **Step 3 & Step 4 — Clean Processed Datasets (`scripts/build_processed_datasets.py`, `data_processed/DATA_SUMMARY.md`):**
  - Kept `data_raw/` immutable; passed all zero-leakage & zero-PII assertions.
  - **Text (`data_processed/text/`):** `train_vi_only.csv` (1,911), `val_vi.csv` (382), `test_vi_internal.csv` (254), `train_aux_vi_hoangvt.csv` (6,672: 4,700 normal / 1,972 scam, Train-only), `train_aux_vi_vispam.csv` (1,500, Train-only), `train_aux_en_p1.csv` (6,930, Train-only), `train_combined_ready.csv` (17,013 rows; 10,083 VI / 2,500 VI scam).
  - **URL Lookup (`data_processed/url_lookup/`):** `phishvn_urls_clean.csv` (36,261) & `phishing_lookup_vn.csv` (20,450 records).
  - **Templates (`data_processed/templates/`):** `manual_test_template.csv`, `hard_negatives_template.csv`, `simulated_campaigns_template.csv`.
- [x] **Step 5 — Binary Risk % Model V1, V2, and V3 Completed on Kaggle GPU (`ml/`):**
  - Built `ml/features.py`, `ml/train_risk_model.py`, `ml/inference.py`, `ml/kaggle_train_bge_m3_risk.ipynb` (upgraded to V3), and `ML_PIPELINE_SUMMARY_GUIDE.md`.
  - **V3 (`V3_1_hoangvt_caller_w03`, 18,210 train rows):** Extracted 1-way caller turns from `train_aux_vi_hoangvt.csv` + unaccented variants (`w=0.3` / `0.25`) alongside `train_vi_only` Option 1C & 56 hard negatives; exported `risk_model_bundle_v3.joblib` (**1,048.8 KB / ~1.02 MB**).
- [x] **Step 6 (Data Processing Session) — V4 Targeted Data Ingestion, Hygiene Audit & Safeguard Completed (`scripts/process_v4_targeted.py`):**
  - Stored all 15 raw LLM batches (`850` raw rows: `700` `label=1` + `150` `label=0`) in `data_raw/p1_v4_targeted/`.
  - Stripped duplicate headers/BOMs, sanitized PII (`[PHONE]`, `[NUMBER]`, `[EMAIL]`), deduplicated (`298` exact duplicates dropped from earlier `label=1` batches; `200/200` supplemental `label=1` rows were 100% unique), and verified **0 overlap** with `val_vi.csv` & `test_vi_internal.csv` and **0 raw PII hits**.
  - Exported **`data_processed/text/train_aux_vi_targeted_v4.csv`** (**552 clean unique rows**, Train-only):
    - `label=1` (`llm_targeted_v4`): **402 rows** (`bank_momo_otp`: 99, `police_impersonation`: 95, `gov_tax_evn`: 51, `job_ctv`: 44, `fake_shipper`: 43, `impersonate_relative`: 40, `investment_prize`: 30; styles: `polite_accented`: 125, `urgent_accented`: 111, `unaccented`: 101, `informal_abbrev`: 65).
    - `label=0` (`llm_hard_neg_v4`): **150 rows** (balanced 30 each across `legit_police_gov`, `legit_bank_otp`, `legit_evn_tax`, `legit_delivery`, `legit_personal_work`).
  - **Safeguard & Real Hard Negatives:** Patched `build_templates()` in `scripts/build_processed_datasets.py` (`if not os.path.exists(...)`) so manual CSVs are never overwritten; sanitized restored `hard_negatives_template.csv` → exported **`data_processed/text/hard_negatives_real_clean.csv`** (**55 clean unique rows**, 0 PII hits, `'0 '` label fixed; **note: 1 row overlaps `val_vi.csv` — exclude that row when loading into Train**).
  - Updated `data_raw/MANIFEST.md` and `data_processed/DATA_SUMMARY.md`.
- [x] **Step 7 (ML Session) — Binary Risk % Model V4 (`V4_4_v2_targeted_w035`) & Safety Guardrail Completed:**
  - Upgraded `ml/kaggle_train_bge_m3_risk.ipynb` to V4 (`version: 4.0.0`), automatically excluding the 1 row in `hard_negatives_real_clean.csv` overlapping `val_vi.csv` (0 leakage).
  - Ran Kaggle GPU V4 ablation (`w=0.25 / 0.35 / 0.50`): **`V4_4_v2_targeted_w035`** (5,801 pure-VI SMS rows — `train_vi_only` Option 1C + 54 clean real hard negatives + 552 `targeted_v4` + unaccented variants, **without** `hoangvt`) won on 3-view composite (`0.9573` vs `0.9558`) and set a new project record on unaccented Vietnamese (`NoAcc Macro-F1 = 0.9423`, `val noacc_R@1% = 0.8095`); exported `risk_model_bundle_v4.joblib` (**2,351.9 KB / ~2.30 MB**).
  - Added transparent **Safety Guardrail** (`evaluate_safety_guardrail()` for authority impersonation & password/OTP/PIN solicitation with negation exclusion for genuine OTP warnings) into `ml/inference.py` (6/6 unit tests `PASS`).
- [x] **Step 8 (ML Session) — `BAAI/bge-m3` LoRA V4 Production Model Locked (`DEC-013`) & OOD Stress-Test Completed:**
  - Trained LoRA `r=8` (`0.32%` trainable params = 1.84M / 569.6M) on the exact 100% clean-license 5,801-row V4 dataset (`train_vi_only` 1C + 552 `targeted_v4` + 54 clean real hard negatives + unaccented, **no `hoangvt`**), Platt-calibrated on `val_vi` (`thr=0.610`), and saved artifacts locally into `ml/artifacts/bge_m3_lora_v4/` (`adapter_model.safetensors` 7.0 MB, `adapter_config.json` 1.1 KB, `calibrator.joblib` 1.0 KB).
  - Added **`LoRARiskModelService`** into `ml/inference.py` using `merge_and_unload()` + 1-forward-pass (`output_hidden_states=True`, `max_length=256`, 0% LoRA CPU overhead) to produce BOTH calibrated Risk % (+ Safety Guardrail) and 1024-dim L2-normalized `[CLS]` embedding for `pgvector` / Campaign Engine.
  - Ran zero-shot OOD stress-test on external Vietnamese dataset `Duy_test_v7.0.csv` (3,335 rows; 2,573 binary `lua_dao`/`hop_le` + 762 `nghi_ngo`), identifying 3 high-confidence FP clusters and polite-tone FN scenarios to guide optional V4.1 data supplementation.
- [x] **Step 9 (Data Processing Session) — V4.1 Targeted Data Supplementation & Hygiene Audit Completed (`scripts/process_v4_1_targeted.py`):**
  - Stored all 9 independently generated LLM batches (**380 raw rows**: `220` `label=0` + `160` `label=1`) in `data_raw/p1_v4_1_targeted/raw_llm_v4_1.csv`.
  - Audited & exported **`data_processed/text/train_aux_vi_targeted_v4_1.csv`** (**380 clean unique rows**, `0` duplicates, Train-only):
    - `label=0` (`llm_hard_neg_v4_1`, **220 rows**): `legit_psa_police_gov` (35), `legit_psa_bank_sec` (35), `legit_ewallet_bank_tx` (55), `legit_admin_pccc_booking` (55), `legit_telco_card_notice` (40).
    - `label=1` (`llm_targeted_v4_1`, **160 rows**): `scam_telco_sim_bio` (45), `scam_booking_service_deposit` (35), `scam_pccc_apk_cccd` (40), `scam_evn_water_purifier` (40).
  - **Hygiene & Balance (`PASS`):** `0` raw PII hits, `0` overlap with `val_vi.csv`, `test_vi_internal.csv`, `train_vi_only.csv`, and `train_aux_vi_targeted_v4.csv`; `0` accented Vietnamese characters in `style=='unaccented'` rows; ~50/50 diacritic balance (`label=0`: 113/107, `label=1`: 81/79); balanced `(TB)`/`[TB]` prefixes (`label=0`: 49, `label=1`: 41). *(Note: `Duy_test_v7.0.csv` is not in the local workspace — run quick overlap check against `Duy_test_v7.0.csv` on Kaggle before LoRA V4.1 training.)*
  - Updated `data_raw/MANIFEST.md` and `data_processed/DATA_SUMMARY.md`.
- [x] **Step 10 (ML Session) — `BAAI/bge-m3` LoRA V4.1 Promoted to Production (`DEC-014`) & PSA Routing Guard Added:**
  - Built dedicated Kaggle notebook `ml/kaggle_train_lora_v4_1.ipynb` (6,181 clean-license pure-VI rows = 5,801 V4 base + 380 `train_aux_vi_targeted_v4_1.csv` at `w=0.35`, no `hoangvt`) and ran Kaggle GPU training + internal & external OOD (`Duy_test_v7.0.csv`) benchmark.
  - Promoted **`bge_m3_lora_v4_1`** (`DEC-014`): set new project records on `test_vi_internal` (`NoAcc` Macro-F1 `0.9609`, R@1%FPR `0.8857`, Brier `0.0229`; `Realistic` R@1%FPR `0.9000`) and delivered massive OOD gains on `Duy_test_v7.0.csv` (`text_raw` → `sanitize_pii()`, n=2,573 binary: Macro-F1 `0.7604 → 0.8694`, PR-AUC `0.9115 → 0.9730`, Brier `0.1686 → 0.0902`, R@1%FPR `0.2633 → 0.6307`, `hop_le` high-risk FP cut 6.2x from `19.6% → 3.15%`).
  - Updated `ml/inference.py` with `DEFAULT_HIGH_CONF_THRESHOLD = 0.80` (10/10 smoke tests pass), strict **PSA Routing Guard** (`evaluate_psa_routing_guard()`), and `scikit-learn` cross-version compatibility shim (`_patch_sklearn_compat()`).
- [x] **Step 11 (Data Processing Session) — Campaign Engine Benchmark Dataset Completed (`scripts/build_simulated_campaigns_v8.py`):**
  - Built deterministic simulated campaign benchmark **`data_processed/campaigns/simulated_campaigns_v8.csv`** (`2.1 MB`, **3,236 rows**, chronologically sorted, `seed=42`) from immutable `data_raw/sms_v8_train.csv` (`text_raw` → entity extraction/URL cleaning/HMAC-SHA256 → `sanitize_pii()`).
  - **Clean label separation:** `2,936` `campaign_scam` (`lua_dao`, `label=1`, `156` GT campaigns / `65` topics / `8` groups) + `150` `noise_hop_le` (`label=0`) + `150` `noise_nghi_ngo` (`label=""`, strictly excluded from campaign GT) for *False-Merge Rate*.
  - **Controlled simulation signals (`seed=42`):** Balanced 3 temporal profiles over 14 days (`52` `burst_48h` [1,059 rows], `52` `steady_14d` [937 rows], `52` `decaying_old` [940 rows] + `300` `noise_uniform_14d`); `3,006` unique `reporter_id`; controlled shared suspicious entity HMACs injected into `108/156` eligible (`>=5`-row) campaigns (`847 / 2,936` scam rows = `28.8%`; avg `41.4%`/injected campaign, range `30.4%–50.0%`; `48` semantic-only campaigns; `194` entities in `>=2` reports).
  - **Hygiene (`PASS`):** `0` raw PII leaks (including dash/dot/space-formatted VN phones like `090-000-041-7`), `0` `[LINK]` artifacts, `0` trailing URL punctuation, `0` zero-width chars in `ctfidf_text`, `0` shared entity leakage into noise.
  - Updated `data_raw/MANIFEST.md` and `data_processed/DATA_SUMMARY.md`.
- [x] **Step 12 (ML Session) — 2-Tier Unsupervised Campaign Engine (`ml/campaign_engine.py`), Kaggle GPU Benchmark & Unit Tests Completed (`DEC-015`):**
  - Implemented production module `ml/campaign_engine.py` (HMAC-SHA256 `EntityExtractor` + zero-PII guard, 9-category `ActionExtractor`, Hybrid `E+C+B+T` linkage, 4-branch `Emerging / Pending Review / Verified / Variant` online engine with 24h reporter dedup & 90-day expiry, Batch HDBSCAN re-clustering, 4-component Priority Score 0–100, and Lightweight Hybrid `c-TF-IDF + Gemini JSON` summarizer) and Kaggle GPU notebook `ml/kaggle_campaign_engine_eval.ipynb`.
  - Benchmarked on Kaggle GPU (`simulated_campaigns_v8.csv`, 3,236 rows): proved 1-pass **`lora_v4_1_cls`** beats frozen `bge-m3` & mean-pool (Silhouette `0.3730`, cosine margin `0.2935`, 1-NN `99.56%`); Hybrid HDBSCAN (`eps=0.22`) achieved **Campaign B-cubed F1 `0.8615`**, NMI `0.9516`, ARI `0.7707`, exact `155/155` clusters `>=5`, and **`0.00%` FMR on `hop_le`**; Online Hybrid Incremental (`thr=0.74`) achieved B-cubed F1 `0.7352` (`1.33%` FMR `hop_le`); Priority Score cleanly ranked `burst_48h` (`74.55`) > `steady_14d` (`51.13`) > `decaying_old` (`45.99`).
  - Locked optimal defaults (`link_threshold=0.74`, `variant_threshold=0.60`, HDBSCAN `eps=0.22`) and verified with offline unit/integration test suite `tests/test_campaign_engine.py`.

---

## 3. Ongoing Tasks

- [ ] **Evaluation (Manual Test Set & Gemini Zero-Shot Benchmark):** Populate `manual_test_template.csv` (~150 team-written VI messages, no LLM), compare LoRA V4.1 vs. Gemini Zero-shot, and optionally run Cell 6 of `ml/kaggle_campaign_engine_eval.ipynb` with `GEMINI_API_KEY` to capture sample Gemini JSON campaign summaries for the slide deck.
- [ ] **Backend & Frontend Integration:** Local LoRA V4.1 artifacts are already present at `ml/artifacts/bge-m3 Lora V4_1/`; integrate `LoRARiskModelService` (`ml/inference.py`) + `CampaignEngine` (`ml/campaign_engine.py`) + `phishing_lookup_vn.csv` + `PaddleOCR` + Gemini API into FastAPI, and benchmark HF Spaces CPU latency.

---

## 4. Planned / Not Yet Started Tasks (Remaining Execution Sequence)

1. **Manual Test Set & Zero-Shot Gemini Benchmark:**
   - Populate `manual_test_template.csv` (~150 team-written Vietnamese messages, no LLM) and compare LoRA V4.1 Model vs. **Gemini Zero-shot** (Macro-F1, Recall @ 1% FPR, latency, cost per 1M messages).
2. **Backend & Frontend Integration + Online Deployment:**
   - FastAPI (`backend/`) + Supabase/Neon (`pgvector`) + `LoRARiskModelService` + `CampaignEngine` + `PaddleOCR` + `phishing_lookup_vn.csv` + Gemini API (3-zone routing + campaign naming) + Next.js mobile-first UI (`frontend/`).
   - Deploy to **Hugging Face Spaces (Docker 16GB) + UptimeRobot**, **Vercel**, **Supabase/Neon**; benchmark CPU p95 latency (`< 2s` target; apply ONNX/INT8 quantization if needed).
3. **Hackathon Deliverables (by Dec 3, 23:59):**
   - 1-page A4 PDF usage guide, source code ZIP + `README.md` (disclosures + Van Dinh et al. 2022 citation for `ViSpamReviews`; **exclude `p1_hoangvt_data_scam/` raw files from submission ZIP**), ≤10-slide deck, ≤3-minute live demo video.

---

## 5. Experimental Results (`Fact` — Zero Leakage)

### Binary Risk % Model Progression (V1 → V2 → V3 → Frozen V4 → **LoRA V4 Production (`DEC-013`)**)

All runs evaluated on `test_vi_internal.csv` (n = 254, 100% real VI, zero overlap with Train/Val):

| Version | Training Data & Architecture | `[Original]` Macro-F1 / PR-AUC | `[Realistic]` Macro-F1 / PR-AUC | `[NoAcc]` Macro-F1 | `[NoAcc]` Recall @ 1% FPR | `[NoAcc]` Brier |
|---|---|---:|---:|---:|---:|---:|
| **V1** (Nov 24) | Frozen `bge-m3` (`B3_vi_plus_vispam`, 25% unacc) | 0.9373 / 0.9799 | 0.9373 / — | 0.8871 | 0.5429 | 0.0642 |
| **V2** (Nov 24) | Frozen `bge-m3` (`V2_1_vi_1C_full`, 4,866 VI) | 0.9609 / 0.9777 | 0.9606 / 0.9803 | 0.9023 | 0.7714 | 0.0438 |
| **V3** (Nov 25) | Frozen `bge-m3` (`V3_1_hoangvt_caller_w03`, 18,210 VI) | 0.9609 / — | — | 0.9316 | 0.8429 | 0.0426 |
| **Frozen V4** (Nov 25) | Frozen `bge-m3` (`V4_4_v2_targeted_w035`, 5,801 VI, no `hoangvt`) | 0.9367 / — | — | 0.9423 | 0.6857 *(val `0.8095`)* | 0.0432 |
| **LoRA V4** (Nov 25) | `BAAI/bge-m3` + LoRA `r=8` (5,801 VI, no `hoangvt`) | 0.9408 / 0.9885 *(ROC `0.9952`)* | 0.9656 / 0.9908 *(ROC `0.9963`)* | 0.9507 *(PR `0.9853`)* | 0.8429 | 0.0278 |
| **LoRA V4.1** (Nov 26) | **`BAAI/bge-m3` + LoRA `r=8` (6,181 VI = V4 + 380 `v4_1` `w=0.35`, `DEC-014`)** | **0.9554 / 0.9874** *(Brier `0.0245`, ECE `0.0190`, R@1% `0.8571`)* | **0.9554 / 0.9896** *(ROC `0.9954`, **R@1% `0.9000`**)* | **0.9609** *(PR `0.9889`, ROC `0.9950`)* | **0.8857** *(R@2% `0.9429`, R@5% `0.9714`)* | **0.0229** *(ECE `0.0178`)* |

- **LoRA V4.1 Real-World Smoke Tests (10/10 PASS with `< 35%` / `35%–80%` LLM / `>= 80%`):**
  - **7/7 Scams caught at `high_risk` (`84.19% – 99.62%`):** `SCAM-BankURL` (`99.62%`), `SCAM-Prize` (`99.57%`), `SCAM-Police2` (`99.04%`), `SCAM-CTV` (`98.74%`), `SCAM-Police1` (`98.51%`), `SCAM-Relat` (`97.92%`), `SCAM-Shipper` (`84.19%`).
  - **3/3 Legit handled cleanly:** `LEGIT-OTP` (`0.21%`, `low_risk`), `LEGIT-Police` (`1.10%`, `low_risk`), `LEGIT-Ship` (`78.60%`, `uncertain_review` → Gemini under `0.80` threshold).
- **External OOD Stress-Test (`Duy_test_v7.0.csv`, `text_raw` → `sanitize_pii()`, n=3,335; Binary `lua_dao` vs `hop_le` `n=2,573`, `thr=0.400` — LoRA V4 → **LoRA V4.1** `Fact`):**
  - **Macro-F1:** `0.7604` → **`0.8694`** (`+10.90%`) | **Scam-F1:** `0.8146` → **`0.9020`** (`+8.74%`)
  - **PR-AUC:** `0.9115` → **`0.9730`** (`+6.15%`) | **ROC-AUC:** `0.8542` → **`0.9510`** (`+9.68%`)
  - **Brier Score:** `0.1686` → **`0.0902`** (`-46.5%`) | **ECE:** `0.1161` → **`0.0475`** (`-59.1%`)
  - **Recall @ 1% / 2% / 5% FPR:** `0.2633 / 0.3718 / 0.5049` → **`0.6307 / 0.6985 / 0.8015`** (**2.40x** at 1% FPR)
  - **Total Binary Errors:** `585 (22.7%)` → **`315 (12.2%)`**
  - **By Difficulty (`muc_do`):** `de` (n=492) F1 `0.9631` / PR-AUC `0.9976` / Brier `0.0285`; `trung_binh` (n=971) F1 `0.8999` / PR-AUC `0.9861` / Brier `0.0631`; `kho` (n=1,110) F1 `0.8033` (`+14.89%`) / PR-AUC `0.9433` / Brier `0.1412` (`-45.0%`).
  - **3-Zone + PSA Guard Distribution (`<35%` / `35–80%` / `>=80%`):** `hop_le` (951): **790 low (83.1%)** / 131 uncertain / **30 high (`3.15%`, cut 6.2x from `19.6%`)**, median `3.64%`; `lua_dao` (1,622): **1,230 high (75.8%)** / 231 uncertain / 3 `psa_review` / 158 low (`9.7%`), median `96.44%`; `nghi_ngo` (762): 405 high / 207 uncertain / 150 low, median `81.71%`.
- **Documented Manual-Test Failure Cases (`Fact`, Nov 26):**
  - Short unaccented anti-scam PSA quoting `"yeu cau cung cap ma OTP"` scored `92.79%` → mitigated safely via strict **PSA Routing Guard** (`psa_review` → Gemini) in `ml/inference.py`.
  - Legitimate HR job-posting email (`"Tuyển dụng: Công ty ABC cần tuyển nhân viên kế toán..."`) scored `96.24%` due to absence of `legit_recruitment` (`label=0`) examples in training data → transparently documented as a known distribution limitation (`Potential Risk` advises verification, never declares `Verified Scam`).
- **Compliance Advantage (`Fact`):** Trained on 100% clean-license data (`CC BY 4.0` + team-authored/synthetic train-only data), zero reliance on `hoangvt2501/data_scam` (`license: null`).

### Unsupervised Campaign Engine Benchmark (`Fact` — Kaggle GPU on `simulated_campaigns_v8.csv`, n = 3,236; 156 GT campaigns + 300 noise, `DEC-015`)

- **Embedding Comparison (on 2,936 `campaign_scam` rows):**
  - **`lora_v4_1_cls` (1-pass production, WINNER):** Silhouette **`0.3730`**, intra/inter cos `0.7220 / 0.4285` (margin **`0.2935`**), 1-NN **`99.56%`**.
  - `lora_v4_1_mean`: Silhouette `0.3688`, margin `0.1578`, 1-NN `99.39%` | `frozen_bge_m3_mean`: `0.3675`, margin `0.1400` | `frozen_bge_m3_cls`: `0.3659`, margin `0.2614`.
- **Ablation Study (`lora_v4_1_cls`, `GT clusters >= 5` = 155):**

| Method | Campaign B-cubed F1 | P / R | ARI | NMI | Clusters `>=5` | FMR `hop_le` | FMR `nghi_ngo` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Entity-only (Inc, `thr=0.70`) | 0.2794 | 0.9425 / 0.1640 | 0.1864 | 0.7930 | 78 | 0.00% | 10.00% |
| Content-only (Inc, `thr=0.72`) | 0.6948 | 0.9470 / 0.5486 | 0.6529 | 0.9243 | 235 | 0.00% | 0.00% |
| Content-only (HDBSCAN) | 0.7037 | 0.9788 / 0.5494 | 0.6775 | 0.9303 | 248 | 2.67% | 6.67% |
| **Hybrid `E+C+B+T` (Inc, `thr=0.74`)** | **0.7352** | 0.8830 / 0.6299 | 0.6539 | 0.9156 | 186 | 1.33% | 14.67% |
| **Hybrid `E+C+B+T` (HDBSCAN, `eps=0.15`)** | **0.8052** | **0.9888** / 0.6790 | **0.7871** | 0.9426 | 204 | **0.00%** | **2.67%** |
| **Hybrid `E+C+B+T` (HDBSCAN, `eps=0.22`)** | **0.8615** | 0.8919 / **0.8331** | 0.7707 | **0.9516** | **155** | **0.00%** | **4.67%** |

- **Priority Score (0–100) by Temporal Profile:** `burst_48h` (n=69) mean **`74.55`** (median `74.2`) > `steady_14d` (n=59) mean **`51.13`** (median `50.2`) > `decaying_old` (n=57) mean **`45.99`** (median `44.5`).
- **Still Unvalidated:** Manual team test set (~150 rows), Gemini zero-shot comparison, live Gemini JSON campaign summary samples (Cell 6 with `GEMINI_API_KEY`), and HF Spaces CPU p95 latency (`< 2s` target).

---

## 6. Current Problems & Blockers

1. **Evaluation datasets status:** `data_processed/campaigns/simulated_campaigns_v8.csv` (3,236 rows, 156 GT campaigns + 300 flagged noise) is **completed and ready** for Campaign Engine evaluation. `manual_test_template.csv` (~150 manual VI test messages, no LLM) still needs to be populated by the 3 team members.
2. **Minor data notes for ML Session:**
   - `hard_negatives_real_clean.csv` (55 rows, 0 PII) has **1 row overlapping `val_vi.csv`** — exclude that 1 row when adding to Train.
   - `train_aux_vi_targeted_v4.csv` (552 rows) has 19 `style=='unaccented'` rows that retain an accented Vietnamese boilerplate suffix (does not affect binary labels `0`/`1`, noted for transparency).
3. **Compliance notes:**
   - `hoangvt2501/data_scam` (`p1_hoangvt_data_scam/`): `license: null` — risk accepted by Project Owner for Train-only experiments; **do NOT redistribute raw files in submission ZIP**.
   - `ViSpamReviews`: include Van Dinh et al. (2022) citation in final `README`.
   - `train_aux_vi_targeted_v4.csv` & `train_aux_vi_targeted_v4_1.csv`: explicitly source-tagged (`llm_targeted_v4` / `llm_hard_neg_v4` / `llm_targeted_v4_1` / `llm_hard_neg_v4_1`), restricted to **Train only**, and must be disclosed as team LLM-generated synthetic data in `README`.
4. **No Git version control yet:** Recommended to initialize Git + `.gitignore` before Backend/Frontend coding.
5. **HF Spaces CPU latency risk (Hypothesis):** Must benchmark `bge-m3` + `risk_model_bundle` + `PaddleOCR` on HF Spaces CPU Basic early.

---

## 7. Unresolved Issues (Deferred)

- **Variant threshold (`y = 0.60`) empirical sweep:** Currently set as an informed baseline based on `lora_v4_1_cls` cosine distribution (`intra=0.722`, `inter=0.429`); can be fine-tuned on parent-child `template_id → topic_gt` pairs if needed.

---

## 8. Decisions Awaiting Approval

- **None currently pending** in `DECISION_LOG.md`.

---

## 9. Next Steps

1. **[Evaluation — Immediate]:** Populate `manual_test_template.csv` (~150 team-written Vietnamese messages, no LLM), run final **LoRA V4.1 Model vs. Gemini Zero-shot** benchmark, and optionally run Cell 6 of `ml/kaggle_campaign_engine_eval.ipynb` with `GEMINI_API_KEY` to capture live Gemini campaign naming samples for slides.
2. **[Backend & Frontend]:** Integrate `LoRARiskModelService` (`ml/inference.py`, using `ml/artifacts/bge-m3 Lora V4_1/`) + `CampaignEngine` (`ml/campaign_engine.py`, `DEC-015`) + `phishing_lookup_vn.csv` + `PaddleOCR` + Supabase/Neon (`pgvector`) + Next.js mobile-first UI, and deploy to HF Spaces (16GB) + Vercel.
3. **[Hackathon Submission — by Dec 3, 23:59]:** Finalize 1-page PDF guide, source code ZIP + `README.md`, ≤10-slide deck, and ≤3-minute live demo video.
