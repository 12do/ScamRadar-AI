# EDA & DATA HYGIENE AUDIT REPORT — SCAM RADAR (`data_raw/`)

**Generated At:** 2026-11-24 09:20:34  
**Script:** `scripts/eda_data_raw.py` (read-only audit on `data_raw/`)  
**Aligned Architecture:** `DEC-010` (Option A1: `BAAI/bge-m3` + calibrated Binary Risk % Model + Unsupervised Clustering + Phone/URL Lookup)

---

## 1. Executive Summary Table (`Fact`)

| Priority | Dataset | Raw Rows / Entries | Unique (Norm) | Exact/Norm Dups | Empty | Key Role in Option A1 |
|---|---|---:|---:|---:|---:|---|
| **P0** | `p0_vietnamese_sms/full_dataset.csv` | 2,991 | 2,598 | 393 | 0 | Primary VN supervised binary risk data |
| **P0** | `p0_phishvn/data/dataset_url.csv` | 53,116 | 36,261 *(via `url_duplicates.csv`)* | 16,855 | 0 | VN phishing URL lookup + scenario tags |
| **P1** | `p1_mishra_smishing/Dataset_5971.csv` | 5,971 | 5,831 | 140 | 0 | Train-only smishing/ham (after VN translation) |
| **P1** | `p1_bothbosu_scam_dialogue/scam-dialogue_all.csv` | 1,600 | 1,598 | 2 | 0 | Train-only dialogues/scenarios (after localization) |
| **P2** | `p2_vispamreviews/ViSpamReviews.csv` | 19,870 | 19,749 | 121 | 0 | Train-only benign/promo boundary sample |
| **P2** | `p2_phishing_database/` (ACTIVE) | 392,178 domains / 789,054 links / 7,125 IPs | 392,163 domains | — | 0 | Optional VN-filtered URL/domain lookup |

---

## 2. P0 — Vietnamese SMS Dataset (`p0_vietnamese_sms/`)

- **Columns (`full_dataset.csv`):** `['message_id', 'date', 'message', 'label']`
- **Label distribution (`full_dataset.csv`):** `0`: 2,193, `1`: 798
- **Official split files:** `train.csv` = 2,394 (`0`: 1,754, `1`: 640); `test.csv` = 597 (`0`: 439, `1`: 158)
- **Duplicates & Leakage Check:**
  - Normalized duplicates inside `full_dataset.csv`: **393** (conflicting labels on identical normalized text: **1**)
  - Overlap between `train.csv` and `test.csv` (normalized text): **28**
  - `sample_300.csv` (cols: `['message_id', 'text']`): **300** rows (207 unique) — overlap with `full_dataset.csv`: **190** by text, **300** by `message_id`.
- **Character length (`full_dataset.csv`):** min=1, median=186, mean=210.8, p95=399, max=881

### PII & Placeholder Audit (`full_dataset.csv`)
- **Existing placeholders found:** `[MONEY]`: 3,210, `[NUMBER]`: 2,618, `[TIME]`: 1,020, `[DATE]`: 596, `[TB]`: 433, `[POINT]`: 221, `[QC]`: 185, `[NAME]`: 141, `[PUBG]`: 3, `[EVNSPC_CSKH]`: 1, `[SHEIN]`: 1, `[CSKH]`: 1, `[VANI]`: 1, `[KHAOSAT]`: 1, `[XPZUTKY9B2D0]`: 1, `[BIDV]`: 1, `[URL]`: 1, `[LAZADA]`: 1, `[GHTK]`: 1, `[M0M0]`: 1, `[B0_C0NG_AN]`: 1, `[VAY_NHANH_24H]`: 1, `[AL_MA_RES0RT]`: 1, `[J0B_HOT_2026]`: 1, `[BHXH_VN]`: 1, `[CO]`: 1
- **Regex PII hits (requires review before any external LLM call):**
  - Potential VN mobile numbers (`0[35789]\d{8}` / `+84...`): **0** rows (masked samples: `[]`)
  - Hotlines (`1800/1900...`): **1** rows
  - Other 9–16 digit sequences (potential STK/CCCD/order IDs): **92** rows (masked samples: `[(91, ['23************13']), (113, ['23************18']), (155, ['15*********38']), (167, ['23************18']), (276, ['03*********78'])]`)
  - Emails: **6** rows (masked samples: `[(1609, ['dr***@gmail.com']), (1610, ['dr***@gmail.com']), (1611, ['dr***@gmail.com']), (1660, ['dr***@gmail.com']), (2187, ['ac***@ezviz.com'])]`)
  - Raw URLs (`http/https/www`): **1326** rows (samples: `[(1, ['https://viettel.vn/doigiayto']), (3, ['https://www.vietnamobile.com.vn/app', 'https://vietnamobile.com.vn/cntt']), (4, ['https://viettel.vn/xacthucTB']), (5, ['https://myvt.page.link/goidata']), (6, ['https://momo.vn/qua-cua-toi'])]`)

---

## 3. P0 — PhishVN v5 (`p0_phishvn/`)

- **Archive contents (19 files):** `['.DS_Store', 'CITATION.cff', 'LICENSE', 'MANIFEST.txt', 'PhishVN_v3.1.1_open.zip', 'README.md', 'data/.DS_Store', 'data/abuse_type.csv', 'data/attacks/p3_paraphrase.csv', 'data/attacks/p3_paraphrase_band.csv', 'data/dataset_url.csv', 'data/splits/url_test.csv', 'data/splits/url_train.csv', 'data/splits/url_val.csv', 'data/url_duplicates.csv', 'data/vn_compphish.csv', 'docs/data_sources.md', 'docs/datasheet.md', 'docs/schema.md']`
- **Columns (`dataset_url.csv`, 29 cols):** `['channel', 'label', 'source', 'is_llm', 'lang', 'scenario', 'impersonated_org', 'collected_at', 'scraped_at', 'label_source', 'split', 'url', 'url_norm', 'domain', 'tld', 'url_len', 'num_dots', 'num_subdomains', 'has_ip', 'has_at', 'suspicious_tld', 'status', 'tier', 'rank', 'text', 'msg_len', 'gen_model', 'has_url', 'id']`
- **Rows:** 53,116 total | `url_duplicates.csv`: 16,855 duplicate rows → **36,261** unique URLs after deduplication
- **Unique normalized domains:** 36,185
- **Label counts:** `phishing`: 36,706, `benign`: 16,410
- **Confidence tier (`tier`):** `bronze`: 34,119, `gold`: 9,593, `silver`: 9,404
- **Label × Tier:** `('phishing', 'bronze')`: 34,119, `('benign', 'silver')`: 8,505, `('benign', 'gold')`: 7,905, `('phishing', 'gold')`: 1,688, `('phishing', 'silver')`: 899
- **Sources:** `chongluadao`: 33,823, `tranco`: 5,993, `tinnhiem_web`: 5,879, `tinnhiemmang`: 2,587, `tranco_vn`: 2,512, `tinnhiem_org`: 2,026, `openphish`: 296
- **Scenarios:** `other`: 42,338, `gov`: 7,146, `bank`: 1,487, `ecommerce`: 1,359, `gaming`: 457, `social`: 167, `telecom`: 71, `delivery`: 67, `tax`: 24
- **Top 15 Impersonated Orgs:** `[('', 48503), ('nan', 2587), ('Sở Thông tin và Truyền thông Bình Phước', 2), ('Văn phòng Ủy ban nhân dân tỉnh Tiền Giang', 2), ('Viện kiểm sát nhân dân tỉnh Nghệ An', 1), ('Trung tâm Xúc tiến du lịch Vĩnh Long', 1), ('Viện kiểm sát nhân dân tỉnh Tuyên Quang', 1), ('Trường Tiểu học Vinh Quang', 1), ('Ủy ban nhân dân thị trấn Đăk Tô, huyện Đăk Tô, tỉnh Kon Tum', 1), ('Ủy ban nhân dân xã Cát Thành', 1), ('Ủy ban nhân dân thị trấn Măng Đen', 1), ('UBND thành phố Thuận An', 1), ('UBND Xã Sơn Công, Hà Nội', 1), ('UBND Xã Đồng Tiến, Hà Nội', 1), ('UBND Xã Hồng Quang, Hà Nội', 1)]`
- **Official split column (`split`):** `train`: 36,909, `test`: 8,941, `val`: 7,266
- **Split files:** `{}`

---

## 4. P1 — Mishra & Soni SMS Phishing (`p1_mishra_smishing/`)

- **Columns:** `['LABEL', 'TEXT', 'URL', 'EMAIL', 'PHONE']`
- **Rows:** 5,971 | Unique (norm): 5,831 | Duplicates: **140** | Empty: 0
- **Raw `LABEL` values (case-sensitive):** `ham`: 4,844, `Smishing`: 616, `spam`: 466, `Spam`: 23, `smishing`: 22
- **Normalized `LABEL` values (lowercase):** `ham`: 4,844, `smishing`: 638, `spam`: 489
- **Character length:** min=2, median=66, mean=83.2, p95=161, max=910

---

## 5. P1 — BothBosu Scam Dialogue (`p1_bothbosu_scam_dialogue/`)

- **Columns:** `['dialogue', 'type', 'label']`
- **Rows:** `all`=1,600 (`train`=1,280, `test`=320) | Unique (norm): 1,598 | Duplicates: 2 | Train/Test overlap: 1
- **Labels:** `1`: 800, `0`: 800
- **Types:** `ssn`: 200, `refund`: 200, `support`: 200, `reward`: 200, `delivery`: 200, `insurance`: 200, `telemarketing`: 200, `wrong`: 200
- **Label × Type:** `('1', 'ssn')`: 200, `('1', 'refund')`: 200, `('1', 'support')`: 200, `('1', 'reward')`: 200, `('0', 'delivery')`: 200, `('0', 'insurance')`: 200, `('0', 'telemarketing')`: 200, `('0', 'wrong')`: 200
- **Character length:** min=304, median=1443, mean=1402.7, p95=2174, max=2382

---

## 6. P2 — ViSpamReviews (`p2_vispamreviews/`)

- **Columns:** `['dataset', 'type', 'index', 'Comment', 'Label', 'SpamLabel']`
- **Rows:** 19,870 | Unique (norm): 19,749 | Duplicates: **121** | Empty: 0
- **Split (`type`):** `train`: 14,306, `test`: 3,974, `dev`: 1,590
- **Binary `Label`:** `0`: 14,609, `1`: 5,261
- **Multi-class `SpamLabel`:** `0`: 14,609, `3`: 3,446, `2`: 1,533, `1`: 282
- **Character length:** min=1, median=92, mean=122.1, p95=300, max=1084

---

## 7. P2 — Phishing.Database (`p2_phishing_database/`)

- **Active Domains:** 392,178 total (392,163 unique)
- **Active IPs:** 7,125 total (7,125 unique)
- **Active Links:** 789,054 total (789,054 unique)
- **Vietnam-Relevant Slice:**
  - `.vn` TLD domains: **538** (samples: `['119.vn', '1ship.vn', '345345453.io.vn', '3csystem.vn', '458094354.io.vn', '45ybook.ueh.edu.vn', '7namtuhao.gaerana.io.vn', '7namtuhao.gasenna.id.vn', '9x9design.com.vn', 'abia.vn']`)
  - Domains matching `.vn` or VN bank/e-wallet/brand keywords: **1,050** (samples: `['002sfrontalpeni2773macbook-20email2520webmailfurh25e323w.weebly.com', '0d18aa9b524d25e6312097448acbe534-dot-solidstar-improts.uk.r.appspot.com', '0faacbook.000webhostapp.com', '100kshopeeepay.gif11.duckdns.org', '1010.facbook.eu.org', '10d4cacbd96815bba03f0bb9ddffd7d792e9041c.000webhostapp.com', '119.vn', '175acba417.nxcli.io', '1b7b0be3-02fb-4d81-b3e0-d1f2eacbdbc3.id.repl.co', '1ship.vn']`)
  - Links matching `.vn` or VN keywords: **6,849**
- **Domain Overlap with PhishVN:** 137 (all PhishVN domains) / 131 (PhishVN phishing domains)

---

## 8. Actionable Cleaning Rules Derived for Step 3 (`data_processed/`)

1. **Primary VN Binary Text (`p0_vietnamese_sms`):** Deduplicate normalized text before splitting; drop `sample_300.csv` if redundant/unlabeled; resolve any conflicting labels; run extra PII regex sanitization if any raw phone/STK/email hits were found.
2. **PhishVN Lookup Table (`p0_phishvn`):** Remove duplicate rows listed in `url_duplicates.csv`; retain `tier` (`gold`/`silver` vs `bronze`) and `scenario`/`impersonated_org` metadata for lookup confidence & clustering evaluation.
3. **P1 English Sources (`p1_mishra_smishing`, `p1_bothbosu_scam_dialogue`):** Normalize `LABEL` casing in Mishra (`Smishing`/`smishing` → `scam`, `ham` → `normal`, decide handling of `spam`); deduplicate before any translation; strictly tag `source=translated` and restrict to **Train only**.
4. **P2 Benign/Promo Boundary (`p2_vispamreviews`):** Sample clean `NO-SPAM` / promo rows (e.g., 1,000–2,000 deduplicated rows) for **Train only** so the model learns that harmless VN e-commerce text ≠ financial scam.
5. **P2 Phishing.Database Lookup (`p2_phishing_database`):** Filter to `.vn` + VN-keyword domains/links and deduplicate against `PhishVN` to keep the lookup table lightweight and Vietnam-relevant.
