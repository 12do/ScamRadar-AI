#!/usr/bin/env python3
"""
Step 3 Data Cleaning, PII Sanitization, Deduplication & Split Builder for Scam Radar.
- Read-only on data_raw/* (never modifies raw files).
- Writes clean, ready-to-train datasets into data_processed/.
- Uses Python 3 standard library only (deterministic seed=42).
"""

import csv
import glob
import json
import os
import random
import re
import sys
from collections import Counter
from datetime import datetime

csv.field_size_limit(sys.maxsize)

SEED = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(ROOT, "data_raw")
DATA_PROC = os.path.join(ROOT, "data_processed")
TEXT_DIR = os.path.join(DATA_PROC, "text")
URL_DIR = os.path.join(DATA_PROC, "url_lookup")
TPL_DIR = os.path.join(DATA_PROC, "templates")

# Strict regex patterns for PII sanitization & verification
RE_EMAIL = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
RE_VN_PHONE = re.compile(r"(?<!\d)(?:\+?84|0)(?:3|5|7|8|9)\d{8}(?!\d)")
RE_HOTLINE = re.compile(r"(?<!\d)1[89]00\d{4,6}(?!\d)")
RE_LONG_DIGITS = re.compile(r"(?<!\d)\d{9,16}(?!\d)")

# Tight VN keyword regex for Phishing.Database (no short 2-3 char tokens like acb/mb)
RE_VN_DOMAIN_STRICT = re.compile(
    r"(?:\.vn$|(?:^|[.-])(?:"
    r"momo|vietcombank|techcombank|vietinbank|bidv|agribank|mbbank|vpbank|"
    r"sacombank|tpbank|hdbank|vibbank|shb|ocb|eximbank|seabank|namabank|"
    r"zalopay|vnpay|viettel|viettelpay|vnpt|mobifone|vinaphone|"
    r"vneid|dichvucong|bhxh|baohiemxahoi|thue|gdtgov|vnpost|"
    r"giaohangnhanh|giaohangtietkiem|shopee|shopeepay|lazada|tiki|chotot"
    r")(?:$|[.-]))",
    re.IGNORECASE,
)

TEXT_SCHEMA = ["id", "text", "label", "source", "lang", "domain_type", "is_primary_vi"]


def norm_text(s: str) -> str:
    if not s:
        return ""
    return re.sub(r"\s+", " ", s.strip().lower())


def sanitize_pii(text: str) -> str:
    if not text:
        return ""
    t = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    t = RE_EMAIL.sub("[EMAIL]", t)
    t = RE_VN_PHONE.sub("[PHONE]", t)

    def _replace_long_digits(m):
        val = m.group(0)
        if RE_HOTLINE.fullmatch(val):
            return val
        return "[NUMBER]"

    t = RE_LONG_DIGITS.sub(_replace_long_digits, t)
    return t


def check_pii_hits(rows):
    email_hits = 0
    phone_hits = 0
    long_digit_hits = 0
    for r in rows:
        t = r["text"]
        if RE_EMAIL.search(t):
            email_hits += 1
        if RE_VN_PHONE.search(t):
            phone_hits += 1
        longs = [m for m in RE_LONG_DIGITS.findall(t) if not RE_HOTLINE.fullmatch(m)]
        if longs:
            long_digit_hits += 1
    return {"email": email_hits, "vn_phone": phone_hits, "long_digits": long_digit_hits}


def write_csv(path, fieldnames, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(rel_path):
    path = os.path.join(DATA_RAW, rel_path)
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        return list(csv.DictReader(f))


def build_p0_vi_sms():
    rng = random.Random(SEED)
    raw_rows = read_csv("p0_vietnamese_sms/full_dataset.csv")

    # Sanitize and group by normalized text to detect label conflicts & duplicates
    groups = {}
    for r in raw_rows:
        txt = sanitize_pii(r.get("message", ""))
        nt = norm_text(txt)
        if not nt:
            continue
        lbl = int(str(r.get("label", "")).strip())
        groups.setdefault(nt, []).append((r.get("message_id", ""), txt, lbl))

    clean_rows = []
    conflicting_groups = 0
    duplicate_rows_dropped = 0

    for nt, items in groups.items():
        labels = set(x[2] for x in items)
        if len(labels) > 1:
            conflicting_groups += 1
            duplicate_rows_dropped += len(items)
            continue
        duplicate_rows_dropped += len(items) - 1
        msg_id, txt, lbl = items[0]
        clean_rows.append(
            {
                "id": f"p0_vi_{msg_id}",
                "text": txt,
                "label": lbl,
                "source": "p0_vietnamese_sms",
                "lang": "vi",
                "domain_type": "sms",
                "is_primary_vi": 1,
            }
        )

    # Stratified 75% train / 15% val / 10% internal_test
    by_label = {0: [], 1: []}
    for r in clean_rows:
        by_label[r["label"]].append(r)

    train_vi, val_vi, test_vi = [], [], []
    for lbl in (0, 1):
        bucket = by_label[lbl]
        rng.shuffle(bucket)
        n = len(bucket)
        n_val = round(n * 0.15)
        n_test = round(n * 0.10)
        val_vi.extend(bucket[:n_val])
        test_vi.extend(bucket[n_val : n_val + n_test])
        train_vi.extend(bucket[n_val + n_test :])

    rng.shuffle(train_vi)
    rng.shuffle(val_vi)
    rng.shuffle(test_vi)

    write_csv(os.path.join(TEXT_DIR, "train_vi_only.csv"), TEXT_SCHEMA, train_vi)
    write_csv(os.path.join(TEXT_DIR, "val_vi.csv"), TEXT_SCHEMA, val_vi)
    write_csv(os.path.join(TEXT_DIR, "test_vi_internal.csv"), TEXT_SCHEMA, test_vi)

    stats = {
        "raw": len(raw_rows),
        "clean_unique": len(clean_rows),
        "conflicting_groups_dropped": conflicting_groups,
        "dups_dropped": duplicate_rows_dropped,
        "train": (len(train_vi), Counter(r["label"] for r in train_vi)),
        "val": (len(val_vi), Counter(r["label"] for r in val_vi)),
        "test": (len(test_vi), Counter(r["label"] for r in test_vi)),
    }
    return train_vi, val_vi, test_vi, stats


def build_p1_en_aux(forbidden_norms):
    rng = random.Random(SEED)
    aux_rows = []
    seen = set(forbidden_norms)

    # 1. Mishra & Soni (Option 1: drop 489 spam, keep smishing->1, ham->0)
    mishra_raw = read_csv("p1_mishra_smishing/Dataset_5971.csv")
    mishra_kept = 0
    mishra_spam_dropped = 0
    mishra_dup_dropped = 0
    for idx, r in enumerate(mishra_raw):
        raw_lbl = (r.get("LABEL", "") or "").strip().lower()
        if raw_lbl == "spam":
            mishra_spam_dropped += 1
            continue
        elif raw_lbl == "smishing":
            lbl = 1
        elif raw_lbl == "ham":
            lbl = 0
        else:
            continue

        txt = sanitize_pii(r.get("TEXT", ""))
        nt = norm_text(txt)
        if not nt or nt in seen:
            mishra_dup_dropped += 1
            continue
        seen.add(nt)
        mishra_kept += 1
        aux_rows.append(
            {
                "id": f"p1_mishra_{idx}",
                "text": txt,
                "label": lbl,
                "source": "p1_mishra_en_sms",
                "lang": "en",
                "domain_type": "sms",
                "is_primary_vi": 0,
            }
        )

    # 2. BothBosu/scam-dialogue
    bb_raw = read_csv("p1_bothbosu_scam_dialogue/scam-dialogue_all.csv")
    bb_kept = 0
    bb_dup_dropped = 0
    for idx, r in enumerate(bb_raw):
        txt = sanitize_pii(r.get("dialogue", ""))
        nt = norm_text(txt)
        if not nt or nt in seen:
            bb_dup_dropped += 1
            continue
        seen.add(nt)
        lbl = int(str(r.get("label", "")).strip())
        bb_kept += 1
        aux_rows.append(
            {
                "id": f"p1_bothbosu_{idx}",
                "text": txt,
                "label": lbl,
                "source": "p1_bothbosu_en_dialogue",
                "lang": "en",
                "domain_type": "dialogue",
                "is_primary_vi": 0,
            }
        )

    rng.shuffle(aux_rows)
    write_csv(os.path.join(TEXT_DIR, "train_aux_en_p1.csv"), TEXT_SCHEMA, aux_rows)

    stats = {
        "mishra_raw": len(mishra_raw),
        "mishra_spam_dropped": mishra_spam_dropped,
        "mishra_dup_dropped": mishra_dup_dropped,
        "mishra_kept": mishra_kept,
        "mishra_labels": Counter(r["label"] for r in aux_rows if r["source"] == "p1_mishra_en_sms"),
        "bb_raw": len(bb_raw),
        "bb_dup_dropped": bb_dup_dropped,
        "bb_kept": bb_kept,
        "bb_labels": Counter(r["label"] for r in aux_rows if r["source"] == "p1_bothbosu_en_dialogue"),
        "total_en_aux": len(aux_rows),
        "total_en_labels": Counter(r["label"] for r in aux_rows),
    }
    return aux_rows, stats


def build_p2_vispam_aux(forbidden_norms):
    rng = random.Random(SEED)
    raw_rows = read_csv("p2_vispamreviews/ViSpamReviews.csv")
    seen = set(forbidden_norms)

    nospam_pool = []
    promo_pool = []

    for idx, r in enumerate(raw_rows):
        if (r.get("type", "") or "").strip().lower() != "train":
            continue
        txt = sanitize_pii(r.get("Comment", ""))
        nt = norm_text(txt)
        if not nt or len(nt) < 10 or nt in seen:
            continue
        lbl = str(r.get("Label", "")).strip()
        spam_lbl = str(r.get("SpamLabel", "")).strip()
        if lbl == "0":
            seen.add(nt)
            nospam_pool.append(
                {
                    "id": f"p2_vispam_nospam_{idx}",
                    "text": txt,
                    "label": 0,
                    "source": "p2_vispam_vi_nospam",
                    "lang": "vi",
                    "domain_type": "review",
                    "is_primary_vi": 0,
                }
            )
        elif spam_lbl == "2":
            seen.add(nt)
            promo_pool.append(
                {
                    "id": f"p2_vispam_promo_{idx}",
                    "text": txt,
                    "label": 0,
                    "source": "p2_vispam_vi_promo",
                    "lang": "vi",
                    "domain_type": "review_promo",
                    "is_primary_vi": 0,
                }
            )

    rng.shuffle(nospam_pool)
    rng.shuffle(promo_pool)
    sampled = nospam_pool[:1000] + promo_pool[:500]
    rng.shuffle(sampled)

    write_csv(os.path.join(TEXT_DIR, "train_aux_vi_vispam.csv"), TEXT_SCHEMA, sampled)

    stats = {
        "nospam_sampled": min(1000, len(nospam_pool)),
        "promo_sampled": min(500, len(promo_pool)),
        "total_vispam_aux": len(sampled),
    }
    return sampled, stats


def _format_dialogue(turns):
    if not isinstance(turns, list):
        return ""
    parts = []
    for t in turns:
        if not isinstance(t, dict):
            continue
        role = str(t.get("role", "")).strip()
        content = str(t.get("content", "")).strip()
        if not content:
            continue
        parts.append(f"{role}: {content}" if role else content)
    return "\n".join(parts)


def build_p1_hoangvt_vi_aux(forbidden_norms):
    rng = random.Random(SEED)
    aux_rows = []
    seen = set(forbidden_norms)

    sources = [
        ("p1_hoangvt_data_scam/tele28k_scam.json", 1, "p1_hoangvt_vi_localized"),
        ("p1_hoangvt_data_scam/tele28k_harmless.json", 0, "p1_hoangvt_vi_localized"),
    ]
    gendata_dir = os.path.join(DATA_RAW, "p1_hoangvt_data_scam", "gendata")
    for p in sorted(glob.glob(os.path.join(gendata_dir, "*.json"))):
        rel = os.path.relpath(p, DATA_RAW)
        sources.append((rel, 1, "p1_hoangvt_vi_gendata"))

    raw_total = 0
    dups_dropped = 0
    for rel_path, lbl, src_tag in sources:
        full_path = os.path.join(DATA_RAW, rel_path)
        if not os.path.exists(full_path):
            continue
        with open(full_path, "r", encoding="utf-8") as f:
            items = json.load(f)
        slug = os.path.splitext(os.path.basename(rel_path))[0]
        for idx, item in enumerate(items):
            raw_total += 1
            raw_txt = _format_dialogue(item.get("dialogue", []))
            txt = sanitize_pii(raw_txt)
            nt = norm_text(txt)
            if not nt or nt in seen:
                dups_dropped += 1
                continue
            seen.add(nt)
            aux_rows.append(
                {
                    "id": f"p1_hoangvt_{slug}_{idx}",
                    "text": txt,
                    "label": lbl,
                    "source": src_tag,
                    "lang": "vi",
                    "domain_type": "dialogue",
                    "is_primary_vi": 0,
                }
            )

    rng.shuffle(aux_rows)
    write_csv(os.path.join(TEXT_DIR, "train_aux_vi_hoangvt.csv"), TEXT_SCHEMA, aux_rows)

    stats = {
        "raw": raw_total,
        "dups_dropped": dups_dropped,
        "kept": len(aux_rows),
        "labels": Counter(r["label"] for r in aux_rows),
        "sources": Counter(r["source"] for r in aux_rows),
    }
    return aux_rows, stats


def build_url_lookup():
    phishvn_raw = read_csv("p0_phishvn/data/dataset_url.csv")
    dups_raw = read_csv("p0_phishvn/data/url_duplicates.csv")
    drop_ids = set(r["drop_id"] for r in dups_raw if r.get("drop_id"))

    phishvn_cols = [
        "id",
        "url",
        "url_norm",
        "domain",
        "tld",
        "label",
        "tier",
        "source",
        "scenario",
        "impersonated_org",
        "split",
        "collected_at",
    ]
    phishvn_clean = []
    phish_lookup_rows = []
    seen_phish_domains = set()

    for r in phishvn_raw:
        if r.get("id") in drop_ids:
            continue
        clean_rec = {k: r.get(k, "") for k in phishvn_cols}
        phishvn_clean.append(clean_rec)

        if (r.get("label", "") or "").strip().lower() == "phishing":
            dom = (r.get("domain", "") or "").strip().lower()
            if dom.startswith("www."):
                dom = dom[4:]
            if dom:
                seen_phish_domains.add(dom)
            tier = (r.get("tier", "") or "").strip().lower()
            conf_tier = "verified_core" if tier in ("gold", "silver") else "community_bronze"
            phish_lookup_rows.append(
                {
                    "domain": dom,
                    "url_norm": r.get("url_norm", ""),
                    "confidence_tier": conf_tier,
                    "orig_tier": tier,
                    "source": f"phishvn:{r.get('source', '')}",
                    "scenario": r.get("scenario", ""),
                    "impersonated_org": r.get("impersonated_org", ""),
                }
            )

    write_csv(os.path.join(URL_DIR, "phishvn_urls_clean.csv"), phishvn_cols, phishvn_clean)

    # Supplement with Vietnam-relevant active domains from Phishing.Database (deduped against PhishVN)
    pdb_path = os.path.join(DATA_RAW, "p2_phishing_database/phishing-domains-ACTIVE.txt")
    pdb_added = 0
    pdb_seen = set()
    with open(pdb_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            d = line.strip().lower()
            if not d or d.startswith("#"):
                continue
            if d.startswith("www."):
                d = d[4:]
            if d in seen_phish_domains or d in pdb_seen:
                continue
            if RE_VN_DOMAIN_STRICT.search(d):
                pdb_seen.add(d)
                pdb_added += 1
                phish_lookup_rows.append(
                    {
                        "domain": d,
                        "url_norm": "",
                        "confidence_tier": "community_active",
                        "orig_tier": "active",
                        "source": "phishing_database",
                        "scenario": "unknown",
                        "impersonated_org": "",
                    }
                )

    lookup_cols = [
        "domain",
        "url_norm",
        "confidence_tier",
        "orig_tier",
        "source",
        "scenario",
        "impersonated_org",
    ]
    write_csv(os.path.join(URL_DIR, "phishing_lookup_vn.csv"), lookup_cols, phish_lookup_rows)

    tier_counts = Counter(r["confidence_tier"] for r in phish_lookup_rows)
    return {
        "phishvn_raw": len(phishvn_raw),
        "phishvn_clean": len(phishvn_clean),
        "phishvn_clean_labels": Counter(r["label"] for r in phishvn_clean),
        "lookup_total": len(phish_lookup_rows),
        "lookup_tiers": tier_counts,
        "pdb_vn_added": pdb_added,
    }


def build_templates():
    templates = [
        (
            os.path.join(TPL_DIR, "manual_test_template.csv"),
            ["id", "text", "label", "scam_pattern", "has_no_diacritics_or_teencode", "author", "notes"],
        ),
        (
            os.path.join(TPL_DIR, "hard_negatives_template.csv"),
            ["id", "text", "label", "category", "anonymized_verified", "author", "notes"],
        ),
        (
            os.path.join(TPL_DIR, "simulated_campaigns_template.csv"),
            [
                "report_id",
                "campaign_id",
                "campaign_name",
                "timestamp",
                "text",
                "shared_entity_type",
                "shared_entity_placeholder",
                "channel",
                "notes",
            ],
        ),
    ]
    for path, cols in templates:
        if not os.path.exists(path):
            write_csv(path, cols, [])


def main():
    os.makedirs(TEXT_DIR, exist_ok=True)
    os.makedirs(URL_DIR, exist_ok=True)
    os.makedirs(TPL_DIR, exist_ok=True)

    # 1. Build P0 Vietnamese SMS clean splits
    train_vi, val_vi, test_vi, p0_stats = build_p0_vi_sms()

    val_norms = set(norm_text(r["text"]) for r in val_vi)
    test_norms = set(norm_text(r["text"]) for r in test_vi)
    train_vi_norms = set(norm_text(r["text"]) for r in train_vi)
    forbidden_for_aux = val_norms | test_norms | train_vi_norms

    # 2. Build P1 English auxiliary train-only set
    aux_en, p1_stats = build_p1_en_aux(forbidden_for_aux)

    # 3. Build P2 ViSpamReviews auxiliary train-only set
    aux_vispam, p2_stats = build_p2_vispam_aux(forbidden_for_aux)

    # 3b. Build P1 hoangvt2501/data_scam Vietnamese localized/gendata train-only set
    aux_hoangvt, hoangvt_stats = build_p1_hoangvt_vi_aux(
        forbidden_for_aux
        | set(norm_text(r["text"]) for r in aux_en)
        | set(norm_text(r["text"]) for r in aux_vispam)
    )

    # 4. Build combined train_combined_ready.csv
    rng = random.Random(SEED)
    train_combined = list(train_vi) + list(aux_vispam) + list(aux_hoangvt) + list(aux_en)
    rng.shuffle(train_combined)
    write_csv(os.path.join(TEXT_DIR, "train_combined_ready.csv"), TEXT_SCHEMA, train_combined)

    # 5. Build URL lookup tables
    url_stats = build_url_lookup()

    # 6. Build team templates
    build_templates()

    # 7. MANDATORY AUTOMATED ASSERTIONS (Zero leakage, valid labels, zero PII)
    comb_norms = set(norm_text(r["text"]) for r in train_combined)
    assert len(comb_norms & val_norms) == 0, "LEAKAGE: train_combined overlaps val_vi!"
    assert len(comb_norms & test_norms) == 0, "LEAKAGE: train_combined overlaps test_vi_internal!"
    assert len(val_norms & test_norms) == 0, "LEAKAGE: val_vi overlaps test_vi_internal!"

    pii_audit = {}
    for name, dataset in [
        ("train_vi_only.csv", train_vi),
        ("val_vi.csv", val_vi),
        ("test_vi_internal.csv", test_vi),
        ("train_aux_en_p1.csv", aux_en),
        ("train_aux_vi_vispam.csv", aux_vispam),
        ("train_aux_vi_hoangvt.csv", aux_hoangvt),
        ("train_combined_ready.csv", train_combined),
    ]:
        for r in dataset:
            assert r["label"] in (0, 1), f"Invalid label in {name}: {r['label']}"
            assert len(r["text"].strip()) > 0, f"Empty text in {name}"
        hits = check_pii_hits(dataset)
        pii_audit[name] = hits
        assert hits["email"] == 0, f"PII EMAIL leak in {name}: {hits}"
        assert hits["vn_phone"] == 0, f"PII VN_PHONE leak in {name}: {hits}"
        assert hits["long_digits"] == 0, f"PII LONG_DIGITS leak in {name}: {hits}"

    assert url_stats["phishvn_clean"] == 36261, f"Unexpected PhishVN clean count: {url_stats['phishvn_clean']}"

    # 8. Write DATA_SUMMARY.md
    comb_labels = Counter(r["label"] for r in train_combined)
    comb_sources = Counter(r["source"] for r in train_combined)

    summary_lines = [
        "# DATA PROCESSED SUMMARY — SCAM RADAR",
        "",
        f"**Generated At:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        "**Builder Script:** `scripts/build_processed_datasets.py` (`seed=42`, deterministic, `data_raw/` untouched)  ",
        "**Decisions Applied:** `DEC-010` (Option A1), P1 English kept native for multilingual `BAAI/bge-m3` baseline (Option A), Mishra `spam` dropped (Choice 1).",
        "",
        "---",
        "",
        "## 1. Automated Hygiene & Leakage Assertions (`Fact`)",
        "",
        "- **Train ↔ Val overlap (normalized text):** **0** (`PASS`)",
        "- **Train ↔ Internal Test overlap (normalized text):** **0** (`PASS`)",
        "- **Val ↔ Internal Test overlap (normalized text):** **0** (`PASS`)",
        "- **PII Regex Audit across ALL `data_processed/text/*.csv`:** **0** VN phone numbers, **0** 9–16 digit STK/CCCD sequences, **0** raw emails (`PASS`)",
        "- **Invalid labels / empty texts:** **0** (`PASS`)",
        "",
        "---",
        "",
        "## 2. Text Datasets for Binary Risk % Model (`data_processed/text/`)",
        "",
        "| File | Rows | Label `0` (Normal) | Label `1` (Scam) | % Scam | Language & Role |",
        "|---|---:|---:|---:|---:|---|",
        f"| `train_vi_only.csv` | {p0_stats['train'][0]:,} | {p0_stats['train'][1][0]:,} | {p0_stats['train'][1][1]:,} | {100*p0_stats['train'][1][1]/p0_stats['train'][0]:.1f}% | VI only (P0) — **Baseline 1 Train** |",
        f"| `val_vi.csv` | {p0_stats['val'][0]:,} | {p0_stats['val'][1][0]:,} | {p0_stats['val'][1][1]:,} | {100*p0_stats['val'][1][1]/p0_stats['val'][0]:.1f}% | VI only (P0) — **Validation & Calibration** |",
        f"| `test_vi_internal.csv` | {p0_stats['test'][0]:,} | {p0_stats['test'][1][0]:,} | {p0_stats['test'][1][1]:,} | {100*p0_stats['test'][1][1]/p0_stats['test'][0]:.1f}% | VI only (P0) — **Internal Test (Zero Leakage)** |",
        f"| `train_aux_vi_vispam.csv` | {p2_stats['total_vispam_aux']:,} | {p2_stats['total_vispam_aux']:,} | 0 | 0.0% | VI (P2 Train-only: 1,000 NO-SPAM + 500 promo) |",
        f"| `train_aux_vi_hoangvt.csv` | {hoangvt_stats['kept']:,} | {hoangvt_stats['labels'][0]:,} | {hoangvt_stats['labels'][1]:,} | {100*hoangvt_stats['labels'][1]/max(1, hoangvt_stats['kept']):.1f}% | VI (P1 Train-only: `hoangvt2501/data_scam` localized + gendata dialogues) |",
        f"| `train_aux_en_p1.csv` | {p1_stats['total_en_aux']:,} | {p1_stats['total_en_labels'][0]:,} | {p1_stats['total_en_labels'][1]:,} | {100*p1_stats['total_en_labels'][1]/p1_stats['total_en_aux']:.1f}% | EN (P1 Train-only: Mishra no-spam + BothBosu) |",
        f"| `train_combined_ready.csv` | {len(train_combined):,} | {comb_labels[0]:,} | {comb_labels[1]:,} | {100*comb_labels[1]/len(train_combined):.1f}% | **Combined Train (use `source`/`is_primary_vi` for ablation & weighting)** |",
        "",
        "### Cleaning Reconciliation (`Fact`)",
        f"- **P0 `p0_vietnamese_sms`:** {p0_stats['raw']:,} raw → dropped {p0_stats['dups_dropped']:,} duplicates (including {p0_stats['conflicting_groups_dropped']} conflicting-label pair) → **{p0_stats['clean_unique']:,}** clean unique SMS.",
        f"- **P1 `hoangvt2501/data_scam` (`localization/` + `gendata/`):** {hoangvt_stats['raw']:,} raw → dropped {hoangvt_stats['dups_dropped']:,} duplicates → **{hoangvt_stats['kept']:,}** kept (`0`: {hoangvt_stats['labels'][0]:,}, `1`: {hoangvt_stats['labels'][1]:,}). *(License: `null` — experimental Train-only; do NOT redistribute raw files in submission ZIP.)*",
        f"- **P1 `Mishra & Soni`:** {p1_stats['mishra_raw']:,} raw → dropped **{p1_stats['mishra_spam_dropped']:,}** `spam` rows + {p1_stats['mishra_dup_dropped']:,} duplicates → **{p1_stats['mishra_kept']:,}** kept (`0`: {p1_stats['mishra_labels'][0]:,}, `1`: {p1_stats['mishra_labels'][1]:,}).",
        f"- **P1 `BothBosu`:** {p1_stats['bb_raw']:,} raw → dropped {p1_stats['bb_dup_dropped']:,} duplicates → **{p1_stats['bb_kept']:,}** kept (`0`: {p1_stats['bb_labels'][0]:,}, `1`: {p1_stats['bb_labels'][1]:,}).",
        f"- **Combined Train source breakdown:** " + ", ".join(f"`{k}`: {v:,}" for k, v in comb_sources.most_common()),
        "",
        "---",
        "",
        "## 3. URL Lookup Datasets (`data_processed/url_lookup/`)",
        "",
        f"- **`phishvn_urls_clean.csv`:** **{url_stats['phishvn_clean']:,}** unique URLs (from {url_stats['phishvn_raw']:,} raw after removing 16,855 rows in `url_duplicates.csv`) — `phishing`: {url_stats['phishvn_clean_labels']['phishing']:,}, `benign`: {url_stats['phishvn_clean_labels']['benign']:,}.",
        f"- **`phishing_lookup_vn.csv`:** **{url_stats['lookup_total']:,}** phishing URL/domain lookup records:",
        f"  - `verified_core` (PhishVN gold/silver): **{url_stats['lookup_tiers']['verified_core']:,}**",
        f"  - `community_bronze` (PhishVN bronze): **{url_stats['lookup_tiers']['community_bronze']:,}**",
        f"  - `community_active` (Phishing.Database strict `.vn` + VN brands, deduped vs PhishVN): **{url_stats['pdb_vn_added']:,}**",
        "",
        "---",
        "",
        "## 4. Team Manual Data Templates (`data_processed/templates/`)",
        "",
        "- `manual_test_template.csv` — for ~150 manually written Vietnamese test messages (no LLM).",
        "- `hard_negatives_template.csv` — for ~50–100 real anonymized OTP / bank balance / delivery SMS.",
        "- `simulated_campaigns_template.csv` — for ~100–200 controlled multi-report scam campaigns (`campaign_id`) to evaluate Unsupervised Clustering (Silhouette, B-cubed F1, ARI).",
    ]

    with open(os.path.join(DATA_PROC, "DATA_SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")

    print("ALL ASSERTIONS PASSED. Summary written to data_processed/DATA_SUMMARY.md")


if __name__ == "__main__":
    main()
