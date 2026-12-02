# DECISION LOG — SCAM RADAR

**Project:** Scam Radar (MoMo Tech Contest 2026)  
**Last Updated:** November 28, 2026

## Governance Rules

- **Explicit Approval Required:** A decision may ONLY be marked **`Approved`** after explicit approval from the Project Owner.
- **Pending Confirmation:** Technical baselines, proposals, or recorded ideas not yet formally locked by the Project Owner must remain **`Pending Confirmation`**.
- **History Preservation:** Never silently delete or overwrite past decisions. If an existing decision is replaced, change its status to **`Superseded`**, reference the replacement decision ID, and record the new decision as a separate entry.

**Status Values:** `Approved` | `Pending Confirmation` | `Rejected` | `Superseded`

---

## Summary Index

| ID | Date | Status | Title |
|---|---|---|---|
| DEC-001 | 2026-11-24 | **Approved** | Core Project Idea & Product Concept (Scam Radar) |
| DEC-002 | 2026-11-24 | **Approved** | Project Context Files & Antigravity Workspace Rule (`AGENTS.md`) |
| DEC-003 | 2026-11-24 | **Approved** | Product Scope Boundaries & Three-Level Warning Design |
| DEC-004 | 2026-11-24 | **Superseded** | AI Modeling Strategy Baseline *(superseded by DEC-010)* |
| DEC-005 | 2026-11-24 | **Approved** | Privacy, HMAC Entity Storage & LLM Anonymization Baseline |
| DEC-006 | 2026-11-24 | **Superseded** | Technical Infrastructure & Deployment Stack Baseline *(superseded by DEC-011)* |
| DEC-007 | 2026-11-24 | **Approved** | Third-Party LLM API Provider Selection (Google Gemini) |
| DEC-008 | 2026-11-24 | **Superseded** | Official Scam Scenario Label Set *(superseded by DEC-010)* |
| DEC-009 | 2026-11-24 | **Approved** | OCR Engine Selection (PaddleOCR) |
| DEC-010 | 2026-11-24 | **Approved** | AI Modeling Strategy — Option A1 (`bge-m3` + Single Supervised Binary Risk Model + Unsupervised Clustering) *(refined by DEC-013)* |
| DEC-011 | 2026-11-24 | **Approved** | Technical Infrastructure & Deployment Stack (HF Spaces 16GB + Vercel + Supabase/Neon) |
| DEC-012 | 2026-11-24 | **Approved** | Product UX, Check vs. Report Flow, Auto Entity Extraction & Minimal Auth |
| DEC-013 | 2026-11-25 | **Approved** | Upgrade Binary Risk % Model to `BAAI/bge-m3` LoRA V4 (`r=8`, 0.32% params) with `merge_and_unload()` 1-Pass Inference |
| DEC-014 | 2026-11-26 | **Approved** | Promote `BAAI/bge-m3` LoRA V4.1 (`4.1.0-lora`) + 3-Zone Threshold (`0.35`/`0.80`) & PSA Routing Guard |
| DEC-015 | 2026-11-28 | **Approved** | Lock 2-Tier Unsupervised Campaign Engine (`lora_v4_1_cls` 1-Pass + Hybrid `E+C+B+T` + 4-Branch Lifecycle + Lightweight Hybrid Naming) |

---

## Decision Records

### DEC-001 — Core Project Idea & Product Concept (Scam Radar)

- **Decision Date:** 2026-11-24
- **Status:** `Approved`
- **Decision Description:** Build **Scam Radar** for MoMo Tech Contest 2026 (*Imagine the Future Workspace — Human Centered. AI Powered*): a system that detects, aggregates, and warns users about online scam campaigns using crowdsourced reports, AI-assisted campaign linking, and human-in-the-loop verification by fraud operations staff.
- **Rationale:** Addresses pre-transaction fraud signals (messages, screenshots, URLs, phone numbers, bank accounts) to complement MoMo's existing transaction monitoring rather than replace it, turning individual reports into community-wide protection.
- **Alternatives Considered:** None formally logged in this workspace.
- **Consequences & Affected Areas:** Defines the overarching project mission, target user groups (digital finance users and fraud ops reviewers), and foundational principles in `PROJECT_GUIDE.md`.

---

### DEC-002 — Project Context Files & Antigravity Workspace Rule (`AGENTS.md`)

- **Decision Date:** 2026-11-24
- **Status:** `Approved`
- **Decision Description:** Maintain project context across Google Antigravity sessions in English using `PROJECT_GUIDE.md`, `PROJECT_STATE.md`, and `DECISION_LOG.md`, anchored by `AGENTS.md` at the workspace root as the automatically loaded Workspace Rule.
- **Rationale:** Ensures every new Antigravity chat session automatically loads stable collaboration rules and reads the latest project context without repeating background information. `AGENTS.md` is natively auto-discovered by Antigravity and also aligns with cross-agent conventions; English keeps all governance documents consistent with `PROJECT_GUIDE.md`.
- **Alternatives Considered:**
  - Using `GEMINI.md` instead of `AGENTS.md`.
  - Writing context files in Vietnamese.
  - Relying solely on `PROJECT_GUIDE.md` without an auto-loaded Workspace Rule.
- **Consequences & Affected Areas:** All future sessions in `/Users/minhtuan/Documents/MOMO Techday26/` will automatically load `AGENTS.md` and follow the startup and end-of-session update workflows defined in `PROJECT_GUIDE.md` Sections 8.10–8.13.

---

### DEC-003 — Product Scope Boundaries & Three-Level Warning Design

- **Decision Date:** 2026-11-24
- **Status:** `Approved`
- **Decision Description:** Scope the product to two interfaces — a User-facing Scam Checker and a minimal Fraud Operations Review Interface (ranked campaign queue, summary, representative reports, evidence, Approve/Reject actions). Use three non-definitive check outcomes (`Verified Scam`, `Potential Risk`, `No Warning Data Found`), never claim an entity is "safe", and allow `Verified Scam` only for human-approved campaigns. Exclude standalone investigation copilot, graph UI, dedicated timeline, and full ops dashboard.
- **Rationale:** Keeps MVP scope realistic for the hackathon timeline while enforcing human-in-the-loop verification and avoiding false assurances of safety.
- **Alternatives Considered:** Building a full investigation dashboard with graph visualization and timeline; offering binary Safe/Scam classifications.
- **Consequences & Affected Areas:** Defines frontend/backend API requirements, UX flows, and demo scope. Requires explicit confirmation during detailed implementation planning.

---

### DEC-004 — AI Modeling Strategy Baseline

- **Decision Date:** 2026-11-24 *(recorded baseline)*
- **Status:** `Superseded` *(replaced by `DEC-010` on 2026-11-24)*
- **Decision Description:** Do not train or fine-tune an LLM or train models from scratch. Train two models: (1) fine-tuned `vinai/phobert-base-v2` for message classification (with temporary LLM API fallback if not ready), and (2) LightGBM on PhishVN (gold/silver subsets, excluding bronze and `is_https`) for URL risk scoring. Use pretrained `bge-m3` embeddings (no fine-tuning), algorithmic Campaign Engine (`S = 0.45E + 0.25C + 0.20B + 0.10T` initial baseline), and selective third-party LLM API calls for uncertain cases, summaries, explanations, and ambiguous entity roles.
- **Rationale:** Balances accuracy, latency (`< 2s` target), cost control, and feasibility within hackathon compute and time constraints.
- **Alternatives Considered:** Full LLM-first pipeline for every report; training custom models from scratch; fine-tuning an LLM or embedding model.
- **Consequences & Affected Areas:** Superseded by `DEC-010` (dropped LightGBM URL model; shifted to Option A1 single supervised binary risk model on `bge-m3` + unsupervised campaign clustering).

---

### DEC-005 — Privacy, HMAC Entity Storage & LLM Anonymization Baseline

- **Decision Date:** 2026-11-24
- **Status:** `Approved`
- **Decision Description:** Store normalized suspicious entities using HMAC-SHA256 with a server environment secret key (never plain hashing for reverse-lookup-vulnerable identifiers). Replace raw entities with anonymized placeholders (e.g., `[STK_7f3a]`) and mask/exclude victim PII, OTPs, passwords, and PINs before sending text to external LLM APIs or linking reports.
- **Rationale:** Protects sensitive personal and financial identifiers while still allowing deterministic cross-report linkage of suspicious entities.
- **Alternatives Considered:** Storing raw entities; using unsalted/ordinary hashing; sending raw report text to third-party LLM APIs.
- **Consequences & Affected Areas:** Affects preprocessing pipeline, database schema, entity extraction/role assignment logic, and LLM prompt construction.

---

### DEC-006 — Technical Infrastructure & Deployment Stack Baseline

- **Decision Date:** 2026-11-24 *(recorded baseline)*
- **Status:** `Superseded` *(replaced by `DEC-011` on 2026-11-24)*
- **Decision Description:** Recorded baseline stack: Frontend on Next.js (Vercel), Backend on FastAPI (with Swagger docs), Database on PostgreSQL + `pgvector` (Supabase or Neon), model training on Google Colab/Kaggle, model inference on server CPU, campaign processing with Python + NetworkX + `pgvector`.
- **Rationale:** Standard, rapid-development web/ML stack supporting online deployment independent of personal machines through December 11, 2026.
- **Alternatives Considered:** Alternative hosting providers (for backend CPU inference, DB hosting) not yet compared or finalized.
- **Consequences & Affected Areas:** Superseded by `DEC-011`, which locks Hugging Face Spaces (16GB RAM CPU Basic) + UptimeRobot for backend/ML inference hosting.

---

### DEC-007 — Third-Party LLM API Provider Selection (Google Gemini)

- **Decision Date:** 2026-11-24
- **Status:** `Approved`
- **Decision Description:** Select **Google Gemini API** as the third-party LLM provider for selective tasks (unsupervised campaign auto-naming and summarization, uncertain case review, user-facing explanations, and ambiguous entity role assistance), with explicit rate limits and fallback handling.
- **Rationale:** Fast Vietnamese support, accessible free/low-cost tier suitable for a 3-student hackathon team, and aligns with selective LLM usage principles.
- **Alternatives Considered:** Claude API, OpenAI GPT API.
- **Consequences & Affected Areas:** Defines LLM SDK integration, API key configuration, cost/rate caps, and README disclosure requirements.

---

### DEC-008 — Official Scam Scenario Label Set

- **Decision Date:** 2026-11-24 *(open item)*
- **Status:** `Superseded` *(replaced by `DEC-010` on 2026-11-24)*
- **Decision Description:** Finalize the taxonomy of approximately 8–10 common Vietnamese scam scenario labels (plus an Unknown/New scenario category) for PhoBERT classification and Campaign Engine linkage.
- **Rationale:** Required before finalizing dataset labeling, training PhoBERT, and defining campaign grouping rules.
- **Alternatives Considered:** Candidate examples listed in `PROJECT_GUIDE.md` Section 3.2 (police impersonation, fake job offers, fake delivery, crypto investment, romance scam, bank employee impersonation, online loan scams, etc.).
- **Consequences & Affected Areas:** Superseded by `DEC-010`; fixed manual scenario labeling is replaced by unsupervised clustering + Gemini auto-naming of emerging scam campaigns.

---

### DEC-009 — OCR Engine Selection (PaddleOCR)

- **Decision Date:** 2026-11-24
- **Status:** `Approved`
- **Decision Description:** Select pretrained **PaddleOCR** (Apache-2.0 license) for extracting text from submitted message screenshots.
- **Rationale:** Provides integrated text detection + recognition out-of-the-box for full-page mobile screenshots (unlike VietOCR, which requires pairing a separate text detector), supports Vietnamese, and fits within the 16GB RAM Hugging Face Spaces backend.
- **Alternatives Considered:** VietOCR (with separate text detector).
- **Consequences & Affected Areas:** Defines screenshot preprocessing pipeline, Docker image dependencies, and CPU latency benchmarking.

---

### DEC-010 — AI Modeling Strategy — Option A1 (`bge-m3` + Single Supervised Binary Risk Model + Unsupervised Clustering)

- **Decision Date:** 2026-11-24
- **Status:** `Approved` *(supersedes `DEC-004` and `DEC-008`)*
- **Decision Description:**
  1. **Drop** the standalone LightGBM URL risk scoring model (`Model 2`).
  2. **Entity Lookup for Phone Numbers & URLs:** Check extracted or standalone phone numbers and URLs directly against known scam/phishing datasets and the system's HMAC entity database.
  3. **Single Trained Model (Supervised Binary Risk Percentage):** Use frozen pretrained `BAAI/bge-m3` (MIT license) embeddings as input to **one** trained supervised binary classifier (`Scam` vs. `Normal`) calibrated to output a **scam risk percentage (0–100%)** (specific classifier architecture and calibration method to be finalized after inspecting the Project Owner's datasets).
  4. **Unsupervised Campaign Clustering:** Group related reports into scam types/campaigns using unsupervised clustering (e.g., HDBSCAN + Campaign Engine combining `bge-m3` cosine similarity and shared HMAC entities) without requiring manual labeling of 8–10 fixed scenario classes; invoke Gemini API to auto-name and summarize discovered clusters.
- **Rationale:** Eliminates heavy manual multi-class labeling and dual-model training overhead for a 3-student team on a 9-day timeline, minimizes server RAM (only one neural embedding model loaded alongside PaddleOCR), preserves quantitative supervised risk scoring (0–100%), and enables zero-day scam campaign discovery.
- **Alternatives Considered:**
  - Original two-model baseline (`PhoBERT` multi-class + `LightGBM` URL model) — too heavy for 9-day timeline (`DEC-004`).
  - Option A2 (`PhoBERT` binary fine-tuning + `bge-m3` clustering) — higher RAM footprint (~+540MB).
  - Option B (Pure unsupervised + Gemini zero-shot risk scoring) — higher latency/API cost and weaker standalone ML contribution.
- **Consequences & Affected Areas:** Simplifies training to a single supervised binary classifier on Colab/Kaggle; shifts dataset priority to binary scam/normal text data + known scam phone/URL lookup lists (`scam-datasets.md`); updates evaluation to binary Macro-F1, Recall @ 1% FPR, probability calibration, and unsupervised clustering metrics (Silhouette, B-cubed F1 / ARI on simulated campaigns).

---

### DEC-011 — Technical Infrastructure & Deployment Stack (HF Spaces 16GB + Vercel + Supabase/Neon)

- **Decision Date:** 2026-11-24
- **Status:** `Approved` *(supersedes `DEC-006`)*
- **Decision Description:**
  - **Model Training:** Google Colab or Kaggle (free GPU) to extract embeddings and train/calibrate the binary risk classifier; export lightweight trained weights for deployment.
  - **Backend & AI Inference Deployment:** Hugging Face Spaces (Docker SDK, CPU Basic: 2 vCPU, **16GB RAM**, free tier) running FastAPI + `PaddleOCR` + `bge-m3` + trained risk classifier + Campaign Engine, kept awake via **UptimeRobot** pinging `/health`.
  - **Frontend Deployment:** Next.js on **Vercel** (free tier).
  - **Database & Vector Search:** PostgreSQL + `pgvector` on **Supabase** or **Neon** (free tier).
  - **LLM API:** Google Gemini API (`DEC-007`) with rate limits and fallbacks.
- **Rationale:** Zero-cost infrastructure for a student team with sufficient RAM (16GB) to avoid OOM errors when hosting `bge-m3` and `PaddleOCR` together, while remaining publicly accessible online through December 11, 2026.
- **Alternatives Considered:** Render/Railway free tier (512MB RAM — insufficient, OOM risk); paid/credit VPS (more DevOps setup overhead); Gemini Embedding API hybrid.
- **Consequences & Affected Areas:** Requires Dockerizing the FastAPI + ML backend for HF Spaces and benchmarking actual CPU p95 latency against the `< 2s` target early.

---

### DEC-012 — Product UX, Check vs. Report Flow, Auto Entity Extraction & Minimal Auth

- **Decision Date:** 2026-11-24
- **Status:** `Approved`
- **Decision Description:**
  - **UI Format:** Standalone mobile-first web application (not simulating an e-wallet UI).
  - **Check vs. Report Separation:** Checking suspicious content is read-only; a report is submitted to the Campaign Engine only when the user explicitly clicks the "Gửi báo cáo" (Submit Report) button.
  - **Multi-Input & Simplicity:** Users can submit one or multiple input types (raw SMS text, message screenshots, phone numbers from calls, URLs). Entity extraction and role assignment are performed **automatically by the system** without requiring users to manually tag entity roles in complex forms.
  - **Minimal Auth:** Keep authentication minimal for the December 3 hackathon demo (e.g., session/IP rate limiting for public users + minimal reviewer login for Fraud Ops) to prioritize core AI model quality.
- **Rationale:** Prevents casual checks from polluting scam campaigns, maximizes usability for everyday users, and focuses engineering effort on the AI pipeline within the 9-day deadline.
- **Alternatives Considered:** Auto-submitting every check as a report; manual user entity-role forms; full account registration/reputation system; simulated MoMo e-wallet UI.
- **Consequences & Affected Areas:** Modifies the baseline role-assignment order in `PROJECT_GUIDE.md` Section 3.6 (removes manual user-form role tagging as step 1; relies on automatic regex/rules + legitimate-entity lists + selective Gemini fallback). Simplified auth reduces frontend/backend boilerplate.

---

### DEC-013 — Upgrade Binary Risk % Model to `BAAI/bge-m3` LoRA V4 (`r=8`, 0.32% params) with `merge_and_unload()` 1-Pass Inference

- **Decision Date:** 2026-11-25
- **Status:** `Approved` *(refines `DEC-010`)*
- **Decision Description:**
  1. Promote **`bge_m3_lora_v4`** (`BAAI/bge-m3` + LoRA `r=8`, `lora_alpha=16`, targeting `query`/`value`, **0.32% trainable parameters** = 1.84M / 569.6M, Platt-calibrated on `val_vi`) trained on the 100% clean-license 5,801-row Vietnamese V4 dataset (`train_vi_only` Option 1C + 552 `targeted_v4` + 54 clean real hard negatives + unaccented variants; **excluding** `hoangvt2501/data_scam`) as the official Production Binary Risk % Model.
  2. Deploy via **`merge_and_unload()`** at FastAPI startup (`LoRARiskModelService` in `ml/inference.py`) so inference runs in **1 single forward pass** (`output_hidden_states=True`, `max_length=256`, **0% LoRA CPU overhead**), producing both the calibrated risk % (with 3-zone routing `< 35%` / `35%–75%` Gemini / `>= 75%` + Safety Guardrail) and a 1024-dim L2-normalized `[CLS]` embedding for `pgvector` & Unsupervised Campaign Clustering — keeping **only 1 neural model in RAM** on HF Spaces (16GB CPU).
- **Rationale:** Experimentally outperformed Frozen `bge-m3` V4 across all key zero-leakage and real-world criteria: `[NoAcc]` Recall @ 1% FPR jumped `+15.72%` (`0.6857 → 0.8429`), `[NoAcc]` Brier dropped `-35.6%` (`0.0432 → 0.0278`), `[Realistic]` Macro-F1 reached `0.9656` / PR-AUC `0.9908` / ROC-AUC `0.9963`, caught 7/7 real-world scams at `93.55%–99.78%` while scoring genuine MoMo OTP at `0.03%` and genuine police CCCD notice at `9.22%`, cut Gemini review calls from 3/10 to 1/10, and eliminated reliance on `license: null` data.
- **Alternatives Considered:**
  - Frozen `BAAI/bge-m3` + Ensemble (`V4_4_v2_targeted_w035`, `risk_model_bundle_v4.joblib`) — weaker on unaccented Recall @ 1% FPR (`0.6857`), higher Brier (`0.0432`), and required Safety Guardrail + more Gemini calls on real-world cases.
  - Toggle adapter (`enable_adapter()` / `disable_adapter()`) — requires 2 forward passes per check (~2x CPU latency).
- **Consequences & Affected Areas:** Requires `peft` and `transformers` in backend Docker dependencies, storing `ml/artifacts/bge_m3_lora_v4/` (~few MB adapter + `calibrator.joblib`), and verifying clustering quality of merged `[CLS]` embeddings + HF Spaces CPU p95 latency (`< 2s` target).

---

### DEC-014 — Promote `BAAI/bge-m3` LoRA V4.1 (`4.1.0-lora`) + 3-Zone Threshold (`0.35`/`0.80`) & PSA Routing Guard

- **Decision Date:** 2026-11-26
- **Status:** `Approved` *(refines `DEC-013`)*
- **Decision Description:**
  1. Promote **`bge_m3_lora_v4_1`** (`BAAI/bge-m3` + LoRA `r=8`, trained on 6,181 clean-license pure-VI rows = 5,801 V4 base + 380 `train_aux_vi_targeted_v4_1.csv` at `w=0.35`, Platt-calibrated on `val_vi`) as the official Production Binary Risk % Model.
  2. Update Backend 3-zone routing in `ml/inference.py`: `< 35%` `No Warning Data Found` (`low_risk`), `35%–80%` `Potential Risk` + Gemini review (`uncertain_review`), `>= 80%` `Potential Risk` (`high_risk`, `DEFAULT_HIGH_CONF_THRESHOLD = 0.80`).
  3. Add a strict, transparent **PSA Routing Guard** (`evaluate_psa_routing_guard()`) in `ml/inference.py` that routes `>= 80%` messages to Gemini verification (`psa_review`, `needs_llm_review=True`) ONLY when the text contains zero actionable scam vectors (no URL, `[PHONE]`, `[NUMBER]`, `[EMAIL]`, or CTA) AND explicit protective warning phrasing — never mutating model probabilities or marking messages as safe.
- **Rationale:** Experimentally outperformed LoRA V4 on both internal zero-leakage benchmarks (`test_vi_internal` Original Macro-F1 `0.9408 → 0.9554`, `NoAcc` Macro-F1 `0.9507 → 0.9609`, `NoAcc` R@1%FPR `0.8429 → 0.8857`, `NoAcc` Brier `0.0278 → 0.0229`, `Realistic` R@1%FPR `0.9000`) and external OOD `Duy_test_v7.0.csv` (`text_raw` → `sanitize_pii()`, n=2,573 binary: Macro-F1 `0.7604 → 0.8694`, Scam-F1 `0.8146 → 0.9020`, PR-AUC `0.9115 → 0.9730`, ROC-AUC `0.8542 → 0.9510`, Brier `0.1686 → 0.0902`, ECE `0.1161 → 0.0475`, R@1%FPR `0.2633 → 0.6307`, `hop_le` high-risk FP cut 6.2x from `19.6% → 3.15%`). Adjusting `high_conf_threshold` to `0.80` achieves 10/10 real-world smoke tests while the PSA Routing Guard safely handles short unaccented anti-scam advisories.
- **Alternatives Considered:** Keeping LoRA V4 (`DEC-013`) — weaker on OOD generalization and unaccented Vietnamese; running V4.2 retraining for niche HR job postings — deferred to protect the 7-day timeline for Campaign Engine and deployment.
- **Consequences & Affected Areas:** Store `ml/artifacts/bge_m3_lora_v4_1/` for FastAPI deployment via `LoRARiskModelService`; document remaining niche failure cases (e.g., legitimate HR job ads) transparently in `PROJECT_STATE.md` and hackathon slides.

---

### DEC-015 — Lock 2-Tier Unsupervised Campaign Engine (`lora_v4_1_cls` 1-Pass + Hybrid `E+C+B+T` + 4-Branch Lifecycle + Lightweight Hybrid Naming)

- **Decision Date:** 2026-11-28
- **Status:** `Approved` *(refines `DEC-010` & `DEC-014`)*
- **Decision Description:**
  1. **Shared 1-Pass Embedding:** Reuse the 1024-dim L2-normalized `[CLS]` vector from merged **`BAAI/bge-m3` LoRA V4.1** (`lora_v4_1_cls`, produced in 1 forward pass by `LoRARiskModelService`) directly for `pgvector` and the Campaign Engine — **0% extra RAM or inference latency**.
  2. **2-Tier Hybrid Clustering (`ml/campaign_engine.py`):**
     - Multi-signal linkage score: $S = 0.40 E + 0.40 C + 0.10 B + 0.10 T$ with automatic $(C, B, T)$ renormalization when $E = 0$, 24h per-reporter deduplication, and 90-day campaign expiry.
     - **Online Realtime Tier (`/report`):** Incremental Centroid/Entity Linking with **`link_threshold = 0.74`** (empirical optimum in sweep) and **`variant_threshold = 0.60`** (initial baseline for parent-child variant linking).
     - **Batch Re-clustering Tier:** Periodic Hybrid **HDBSCAN** (`min_cluster_size=5`, `min_samples=3`, `cluster_selection_epsilon=0.22`) on the precomputed hybrid distance matrix $D = 1 - S$ to merge fragmented online clusters.
  3. **4-Branch Campaign Lifecycle (`Emerging` → `Pending Review` → `Verified` + `Variant`):**
     - `S >= 0.74` vs `Verified`: silently absorb into the verified campaign (updates `unique_reporters`, `last_seen`, Priority Score, and new HMAC entities; does **not** re-queue for human review).
     - `S >= 0.74` vs `Pending`/`Emerging`: merge into cluster; when `unique_reporters >= min_reporters_for_review` (5 in prod; 3 optional for demo), trigger 1 Gemini summary call and promote to `Pending Review`.
     - `0.60 <= S < 0.74` vs `Verified`/`Pending`: spawn a child **Variant** cluster (`parent_campaign_id` linked, starting in `Emerging` with c-TF-IDF fallback until reaching threshold).
     - `S < 0.60`: spawn a new `Emerging` cluster with instant zero-cost c-TF-IDF fallback (no LLM call or human review until threshold).
  4. **Priority Score (0–100) & Lightweight Hybrid Naming:** 4-component Priority Score (`volume`, `burst`, `severity`, `spread`) + c-TF-IDF instant fallback + Gemini structured JSON (`campaign_name`, `scam_category`, `scam_method`, `warning_signs`, `recommended_actions`, `user_warning_message`) using 5–8 anonymized medoids + top c-TF-IDF keywords + anonymized metadata, guarded by strict zero-PII enforcement (`DEC-005`).
- **Rationale:** Validated quantitatively on Kaggle GPU using `data_processed/campaigns/simulated_campaigns_v8.csv` (3,236 rows: 156 GT campaigns + 300 flagged noise):
  - `lora_v4_1_cls` beat `frozen_bge_m3_cls`, `frozen_bge_m3_mean`, and `lora_v4_1_mean` on Campaign Silhouette (`0.3730` vs `0.3659–0.3688`), cosine margin (`0.2935` vs `0.1400–0.2614`), and 1-NN accuracy (`99.56%`) — disproving embedding collapse.
  - Hybrid `E+C+B+T` HDBSCAN (`eps=0.22`) achieved **Campaign B-cubed F1 `0.8615`**, ARI `0.7707`, NMI **`0.9516`**, exact **`155/155`** clusters `>=5`, and **`0.00%` False-Merge Rate on legitimate messages (`hop_le`)**, outperforming Entity-only (`0.2794`, `+58.21%`) and Content-only HDBSCAN (`0.7037`, `+15.78%`).
  - Online Hybrid Incremental (`thr=0.74`) achieved B-cubed F1 `0.7352` (FMR `hop_le = 1.33%`).
  - Priority Score cleanly separated `burst_48h` (mean `74.55`) > `steady_14d` (`51.13`) > `decaying_old` (`45.99`).
- **Alternatives Considered:** Separate frozen `bge-m3` model for clustering (doubles RAM & latency, slightly lower Silhouette); Entity-only or Content-only clustering (significantly lower B-cubed F1); calling Gemini immediately on singletons or ignoring reports matching `Verified` campaigns (causes LLM cost/spam spikes or loses burst/entity updates).
- **Consequences & Affected Areas:** Implemented in `ml/campaign_engine.py` with offline unit tests (`tests/test_campaign_engine.py`); ready for direct FastAPI integration (`POST /report`, `GET /campaigns`, Fraud Ops review endpoints). Note: `variant_threshold = 0.60` is an informed baseline (`intra_cos=0.722`, `inter_cos=0.429`) and may be fine-tuned if needed.
