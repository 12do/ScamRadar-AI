# DATA PROCESSED SUMMARY — SCAM RADAR

**Generated At:** 2026-11-25 18:19:13  
**Builder Script:** `scripts/build_processed_datasets.py` (`seed=42`, deterministic, `data_raw/` untouched)  
**Decisions Applied:** `DEC-010` (Option A1), P1 English kept native for multilingual `BAAI/bge-m3` baseline (Option A), Mishra `spam` dropped (Choice 1).

---

## 1. Automated Hygiene & Leakage Assertions (`Fact`)

- **Train ↔ Val overlap (normalized text):** **0** (`PASS`)
- **Train ↔ Internal Test overlap (normalized text):** **0** (`PASS`)
- **Val ↔ Internal Test overlap (normalized text):** **0** (`PASS`)
- **PII Regex Audit across ALL `data_processed/text/*.csv`:** **0** VN phone numbers, **0** 9–16 digit STK/CCCD sequences, **0** raw emails (`PASS`)
- **Invalid labels / empty texts:** **0** (`PASS`)

---

## 2. Text Datasets for Binary Risk % Model (`data_processed/text/`)

| File | Rows | Label `0` (Normal) | Label `1` (Scam) | % Scam | Language & Role |
|---|---:|---:|---:|---:|---|
| `train_vi_only.csv` | 1,911 | 1,383 | 528 | 27.6% | VI only (P0) — **Baseline 1 Train** |
| `val_vi.csv` | 382 | 277 | 105 | 27.5% | VI only (P0) — **Validation & Calibration** |
| `test_vi_internal.csv` | 254 | 184 | 70 | 27.6% | VI only (P0) — **Internal Test (Zero Leakage)** |
| `train_aux_vi_vispam.csv` | 1,500 | 1,500 | 0 | 0.0% | VI (P2 Train-only: 1,000 NO-SPAM + 500 promo) |
| `train_aux_vi_hoangvt.csv` | 6,672 | 4,700 | 1,972 | 29.6% | VI (P1 Train-only: `hoangvt2501/data_scam` localized + gendata dialogues) |
| `train_aux_en_p1.csv` | 6,930 | 5,632 | 1,298 | 18.7% | EN (P1 Train-only: Mishra no-spam + BothBosu) |
| `train_combined_ready.csv` | 17,013 | 13,215 | 3,798 | 22.3% | **Combined Train (use `source`/`is_primary_vi` for ablation & weighting)** |
| `train_aux_vi_targeted_v4.csv` | 552 | 150 | 402 | 72.8% | VI (V4 Train-only LLM targeted: 95 police, 99 bank/OTP, 51 gov/tax, 44 job_ctv, 43 shipper, 40 relative, 30 investment + 150 symmetric hard negs; deduped from 850 raw) |
| `train_aux_vi_targeted_v4_1.csv` | 380 | 220 | 160 | 42.1% | VI (V4.1 Train-only LLM OOD-targeted: 70 PSA police/gov/bank/UBCKNN, 55 e-wallet/bank tx, 55 PCCC/maintenance/booking, 40 telco/card + 45 SIM/bio, 35 booking deposit, 40 PCCC/APK/CCCD, 40 EVN/water-purifier; 0 dups, 0 PII, 0 overlap with val/test/V4/train_vi, 0 accent leaks, balanced `(TB)`/`[TB]`) |
| `hard_negatives_real_clean.csv` | 55 | 55 | 0 | 0.0% | VI (Team real hard negatives, 100% PII-scrubbed; note 1 row overlaps `val_vi.csv` — exclude that row if added to Train) |

### Cleaning Reconciliation (`Fact`)
- **P0 `p0_vietnamese_sms`:** 2,991 raw → dropped 444 duplicates (including 1 conflicting-label pair) → **2,547** clean unique SMS.
- **P1 `hoangvt2501/data_scam` (`localization/` + `gendata/`):** 6,672 raw → dropped 0 duplicates → **6,672** kept (`0`: 4,700, `1`: 1,972). *(License: `null` — experimental Train-only; do NOT redistribute raw files in submission ZIP.)*
- **P1 `Mishra & Soni`:** 5,971 raw → dropped **489** `spam` rows + 150 duplicates → **5,332** kept (`0`: 4,833, `1`: 499).
- **P1 `BothBosu`:** 1,600 raw → dropped 2 duplicates → **1,598** kept (`0`: 799, `1`: 799).
- **Combined Train source breakdown:** `p1_hoangvt_vi_localized`: 6,634, `p1_mishra_en_sms`: 5,332, `p0_vietnamese_sms`: 1,911, `p1_bothbosu_en_dialogue`: 1,598, `p2_vispam_vi_nospam`: 1,000, `p2_vispam_vi_promo`: 500, `p1_hoangvt_vi_gendata`: 38

---

## 3. URL Lookup Datasets (`data_processed/url_lookup/`)

- **`phishvn_urls_clean.csv`:** **36,261** unique URLs (from 53,116 raw after removing 16,855 rows in `url_duplicates.csv`) — `phishing`: 19,909, `benign`: 16,352.
- **`phishing_lookup_vn.csv`:** **20,450** phishing URL/domain lookup records:
  - `verified_core` (PhishVN gold/silver): **2,559**
  - `community_bronze` (PhishVN bronze): **17,350**
  - `community_active` (Phishing.Database strict `.vn` + VN brands, deduped vs PhishVN): **541**

---

## 4. Campaign Engine Benchmark Dataset (`data_processed/campaigns/`)

- **File:** `data_processed/campaigns/simulated_campaigns_v8.csv` (**2.1 MB**, **3,236 rows**, chronologically sorted)
- **Builder Script:** `scripts/build_simulated_campaigns_v8.py` (`seed=42`, deterministic, built from immutable `data_raw/sms_v8_train.csv` starting from `text_raw` — NOT `text`)
- **Label & Role Separation (`Fact`):**
  - `campaign_scam` (`lua_dao`, `label=1`): **2,936 rows** across **156** ground-truth campaigns (`campaign_gt_id = template_id`, `65` `topic_gt`, `8` `group_gt`).
  - `noise_hop_le` (`hop_le`, `label=0`): **150 rows** (stratified by `chu_de`, `campaign_gt_id=""`) for *False-Merge Rate* evaluation.
  - `noise_nghi_ngo` (`nghi_ngo`, `label=""`): **150 rows** (stratified by `chu_de`, `campaign_gt_id=""`, strictly excluded from campaign ground truth).
- **Controlled Simulation Signals (`seed=42`):**
  - **14-Day Temporal Window (`2026-11-15T00:27:39Z` → `2026-11-28T23:58:44Z`):** Balanced across 3 profiles — `52` `burst_48h` (1,059 rows), `52` `steady_14d` (937 rows), `52` `decaying_old` (940 rows), plus `300` `noise_uniform_14d`.
  - **Simulated Reporters:** `3,006` unique `reporter_id` across `3,236` rows (~8% realistic repeat-reporter rate inside scam campaigns).
  - **Shared Suspicious Entities (HMAC-SHA256, `DEC-005`):** `108` of `156` campaigns (eligible `>=5` rows; `48` campaigns kept semantic-only, including singleton `V8_t33_TL0`) received controlled shared entity HMACs (phone / bank account / URL + domain) across **847 / 2,936** scam rows (**28.8%** overall; avg **41.4%**/injected campaign, strictly within **30.4% – 50.0%**). Total: **1,640** rows with `>=1` entity (`1,577` scam = **53.7%**), **194** entities shared across `>=2` reports.
- **Schema (22 columns):** `report_id, campaign_gt_id, topic_gt, topic_name_gt, group_gt, record_role, nhan, label, channel, style, bien_doi, timestamp, temporal_profile, reporter_id, sanitized_text, ctfidf_text, entity_injected, extracted_phones_hmac, extracted_accounts_hmac, extracted_urls_hmac, extracted_domains_hmac, entity_count`.
- **Automated Hygiene Assertions (`PASS`):** `0` raw PII leaks in `sanitized_text` (including dash/dot/space-formatted VN phones such as `090-000-041-7`), `0` `[LINK]` artifacts, `0` trailing URL punctuation before HMAC hashing, `0` zero-width characters in `ctfidf_text`, `0` shared scam entity leakage into noise rows, `0` `label=NaN` in `campaign_scam`.

---

## 5. Team Manual Data Templates (`data_processed/templates/`)

- `manual_test_template.csv` — for ~150 manually written Vietnamese test messages (no LLM).
- `hard_negatives_template.csv` — for ~50–100 real anonymized OTP / bank balance / delivery SMS.
- `simulated_campaigns_template.csv` — for ~100–200 controlled multi-report scam campaigns (`campaign_id`) to evaluate Unsupervised Clustering (Silhouette, B-cubed F1, ARI).
