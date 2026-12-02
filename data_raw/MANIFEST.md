# DATA RAW MANIFEST — SCAM RADAR

**Downloaded At:** 2026-11-24  
**Aligned Decisions:** `DEC-010` (Option A1), `scam-datasets.md`  
**Status:** Step 1 completed & validated (all files non-empty, CSV/TXT parsed cleanly, Mendeley SHA-256 checksums verified).

---

## Downloaded Datasets Inventory

| Priority | Folder | Dataset | Source URL | License | Verified Row / Entry Counts | Checksum / Integrity |
|---|---|---|---|---|---|---|
| **P0** | `p0_vietnamese_sms/` | Vietnamese Quality-Assured SMS Scam Dataset + `sample_300.csv` | HF: `trannguyenthaituan/vietnamese_sms_dataset`<br>HF: `trannguyenthaituan/vietnamese_sms_phishing_sample` | **CC BY 4.0** *(Verified)* | `full_dataset.csv`: 2,991<br>`train.csv`: 2,394<br>`test.csv`: 597<br>`sample_300.csv`: 300 | CSV parsed OK (`message_id, date, message, label`) |
| **P0** | `p0_phishvn/` | PhishVN (v5 / `v3.1.1_open`) | Mendeley: `https://data.mendeley.com/datasets/b97hxbxtpd` (DOI: `10.17632/b97hxbxtpd.5`) | **CC BY 4.0** (data) / **MIT** (code) *(Verified via Mendeley API)* | `data/dataset_url.csv`: 53,116<br>`data/url_duplicates.csv`: 16,855 | Zip SHA-256 verified: `4c610431fd275d8348695653eeacdece861dc7dc65ab09a2068d519247988968` |
| **P1** | `p1_mishra_smishing/` | SMS Phishing Dataset (Mishra & Soni) | Mendeley: `https://data.mendeley.com/datasets/f45bkkt8pr` (DOI: `10.17632/f45bkkt8pr.1`) | **CC BY 4.0** *(Verified via Mendeley API)* | `Dataset_5971.csv`: 5,971 | Zip SHA-256 verified: `9bbf3188fdad81495d8e82825648b9b63b53fc86841a3d26c02629990b233cc3` |
| **P1** | `p1_bothbosu_scam_dialogue/` | BothBosu/scam-dialogue | HF: `https://huggingface.co/datasets/BothBosu/scam-dialogue` | **Apache-2.0** *(Verified)* | `scam-dialogue_all.csv`: 1,600<br>`train`: 1,280 / `test`: 320 | CSV parsed OK (`dialogue, type, label`) |
| **P1** | `p1_hoangvt_data_scam/` | Vietnamese Scam Scenario Dataset (`localization/` + `gendata/`) | GitHub: `https://github.com/hoangvt2501/data_scam` | **Unspecified (`license: null`)** *(Risk accepted by Project Owner for Train-only experiments; do NOT include raw files in submission ZIP)* | `tele28k_scam.json`: 1,934<br>`tele28k_harmless.json`: 4,700<br>`gendata/*_core.json`: 38 (5 scenarios) | JSON parsed OK (`dialogue` turns list) |
| **P1** | `p1_v4_targeted/` | V4 Targeted LLM Hard Positives & Symmetric Hard Negatives (15 raw batches) | Team LLM-generated (`llm_targeted_v4` / `llm_hard_neg_v4`) | **Team-generated synthetic** *(Train-only; must be disclosed in README)* | `raw_llm_v4.csv`: 850 raw (700 `label=1`, 150 `label=0`) → **552 unique** after dedup (402 `label=1`, 150 `label=0`) | CSV parsed OK (15 duplicate headers & BOMs stripped; 0 PII; 0 val/test overlap) |
| **P1** | `p1_v4_1_targeted/` | V4.1 Targeted LLM OOD Error-Driven Hard Negatives & Polite Hard Positives (9 raw batches) | Team LLM-generated (`llm_hard_neg_v4_1` / `llm_targeted_v4_1`) | **Team-generated synthetic** *(Train-only; must be disclosed in README)* | `raw_llm_v4_1.csv`: **380 raw → 380 unique** (220 `label=0`, 160 `label=1`; 0 duplicates) | CSV parsed OK (0 PII; 0 overlap with `val_vi`, `test_vi_internal`, `train_vi_only`, `targeted_v4`; 0 accented chars in `unaccented`) |
| **P1** | `sms_v8_train.csv` | Vietnamese Multi-Channel Scam/Legit Campaign Benchmark Source (`sms_v8_train.csv`) | Team/partner benchmark source (offline Campaign Engine evaluation) | **Internal evaluation / benchmark source** *(Immutable raw file; do not mix `nghi_ngo` into campaign GT)* | `sms_v8_train.csv`: **5,886** rows × 27 cols (`lua_dao`: 2,936 across 156 `template_id`; `hop_le`: 2,048; `nghi_ngo`: 902; 0 empty, 0 exact dups) | CSV parsed OK (multiline quoted CSV; processed into `data_processed/campaigns/simulated_campaigns_v8.csv`) |
| **P2** | `p2_vispamreviews/` | ViSpamReviews | HF: `https://huggingface.co/datasets/visolex/ViSpamReviews` | **CC BY 4.0 fallback** *(GitHub `sonlam1102/vispamdetection` has no `LICENSE` file; HF card states fallback to CC BY 4.0 with citation)* | `ViSpamReviews.csv`: 19,870 | CSV parsed OK (`dataset, type, index, Comment, Label, SpamLabel`) |
| **P2** | `p2_phishing_database/` | Phishing.Database (ACTIVE feeds) | GitHub: `https://github.com/Phishing-Database/Phishing.Database` | **MIT** *(Verified, `LICENSE` saved)* | `phishing-domains-ACTIVE.txt`: 392,178<br>`phishing-IPs-ACTIVE.txt`: 7,125<br>`phishing-links-ACTIVE.txt`: 789,054 | Plaintext lists parsed OK |

---

## Important Hygiene Reminders for Step 2 (EDA & Cleaning)

1. **Zero Data Leakage:** Deduplicate `p0_vietnamese_sms/sample_300.csv` against `full_dataset.csv` and enforce `GroupKFold` / hash deduplication before splitting.
2. **Train-Only Sources:** `p1_mishra_smishing/`, `p1_bothbosu_scam_dialogue/` (after translation/localization), and `p2_vispamreviews/` must be **source-tagged** and **strictly excluded from any Test set**.
3. **PhishVN Cleaning:** Apply `data/url_duplicates.csv` (leaving 36,261 unique URLs) and distinguish `gold/silver` verified core from `bronze` tier.
4. **License Note (`ViSpamReviews`):** Since the upstream GitHub repository has no `LICENSE` file and only the Hugging Face card specifies CC BY 4.0 fallback, include full academic citation (Van Dinh et al., 2022) if retained in training.
