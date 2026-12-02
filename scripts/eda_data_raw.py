#!/usr/bin/env python3
"""
Step 2 EDA & Data Hygiene Audit for Scam Radar (data_raw/).
Uses Python 3 standard library only. Read-only on data_raw/*; outputs data_raw/EDA_REPORT.md.
"""

import csv
import hashlib
import os
import re
import statistics
import sys
from collections import Counter
from datetime import datetime
from urllib.parse import urlparse

csv.field_size_limit(sys.maxsize)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(ROOT, "data_raw")
REPORT_PATH = os.path.join(DATA_RAW, "EDA_REPORT.md")


def norm_text(s: str) -> str:
    if s is None:
        return ""
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def read_csv_rows(rel_path: str):
    path = os.path.join(DATA_RAW, rel_path)
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        rows = list(reader)
    return cols, rows


def length_stats(texts):
    lens = [len(t or "") for t in texts]
    if not lens:
        return {"min": 0, "median": 0, "mean": 0, "p95": 0, "max": 0}
    lens_sorted = sorted(lens)
    p95 = lens_sorted[int(0.95 * (len(lens_sorted) - 1))]
    return {
        "min": lens_sorted[0],
        "median": int(statistics.median(lens_sorted)),
        "mean": round(statistics.mean(lens_sorted), 1),
        "p95": p95,
        "max": lens_sorted[-1],
    }


def mask_digits(val: str) -> str:
    if len(val) <= 4:
        return "*" * len(val)
    return val[:2] + "*" * (len(val) - 4) + val[-2:]


def audit_pii(texts):
    # VN mobile phone: 03/05/07/08/09 + 8 digits, or +84/84 + 9 digits
    re_vn_phone = re.compile(r"(?<!\d)(?:\+?84|0)(?:3|5|7|8|9)\d{8}(?!\d)")
    # Hotlines: 1800/1900 + 4-6 digits
    re_hotline = re.compile(r"(?<!\d)1[89]00\d{4,6}(?!\d)")
    # Long digit sequences 9-16 digits (potential bank account / CCCD / phone)
    re_long_digits = re.compile(r"(?<!\d)\d{9,16}(?!\d)")
    # Email
    re_email = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
    # URL
    re_url = re.compile(r"(?:https?://|www\.)[^\s,;\"'<>]+", re.IGNORECASE)
    # Placeholders like [PHONE], [BANK_ACC], <URL>, etc.
    re_placeholder = re.compile(r"\[[A-Z0-9_]{2,25}\]")

    vn_phone_rows = 0
    hotline_rows = 0
    long_digit_rows = 0
    email_rows = 0
    url_rows = 0
    placeholder_counts = Counter()

    vn_phone_samples = []
    long_digit_samples = []
    email_samples = []
    url_samples = []

    for idx, t in enumerate(texts):
        if not t:
            continue
        for ph in re_placeholder.findall(t):
            placeholder_counts[ph] += 1

        phones = re_vn_phone.findall(t)
        if phones:
            vn_phone_rows += 1
            if len(vn_phone_samples) < 5:
                vn_phone_samples.append((idx, [mask_digits(p) for p in phones[:2]]))

        if re_hotline.search(t):
            hotline_rows += 1

        longs = [m for m in re_long_digits.findall(t) if not re_vn_phone.fullmatch(m) and not re_hotline.fullmatch(m)]
        if longs:
            long_digit_rows += 1
            if len(long_digit_samples) < 5:
                long_digit_samples.append((idx, [mask_digits(x) for x in longs[:2]]))

        emails = re_email.findall(t)
        if emails:
            email_rows += 1
            if len(email_samples) < 5:
                email_samples.append((idx, [e.split("@")[0][:2] + "***@" + e.split("@")[1] for e in emails[:2]]))

        urls = re_url.findall(t)
        if urls:
            url_rows += 1
            if len(url_samples) < 5:
                url_samples.append((idx, urls[:2]))

    return {
        "vn_phone_rows": vn_phone_rows,
        "vn_phone_samples": vn_phone_samples,
        "hotline_rows": hotline_rows,
        "long_digit_rows": long_digit_rows,
        "long_digit_samples": long_digit_samples,
        "email_rows": email_rows,
        "email_samples": email_samples,
        "url_rows": url_rows,
        "url_samples": url_samples,
        "placeholder_counts": placeholder_counts,
    }


def analyze_p0_vietnamese_sms():
    full_cols, full_rows = read_csv_rows("p0_vietnamese_sms/full_dataset.csv")
    train_cols, train_rows = read_csv_rows("p0_vietnamese_sms/train.csv")
    test_cols, test_rows = read_csv_rows("p0_vietnamese_sms/test.csv")
    s300_cols, s300_rows = read_csv_rows("p0_vietnamese_sms/sample_300.csv")

    full_texts = [r.get("message", "") for r in full_rows]
    train_texts = [r.get("message", "") for r in train_rows]
    test_texts = [r.get("message", "") for r in test_rows]
    s300_texts = [r.get("text", "") for r in s300_rows]

    full_norm = [norm_text(t) for t in full_texts]
    train_norm = [norm_text(t) for t in train_texts]
    test_norm = [norm_text(t) for t in test_texts]
    s300_norm = [norm_text(t) for t in s300_texts]

    full_set = set(full_norm)
    train_set = set(train_norm)
    test_set = set(test_norm)
    s300_set = set(s300_norm)

    # Check label consistency for normalized duplicate texts in full_dataset
    text_to_labels = {}
    for r in full_rows:
        nt = norm_text(r.get("message", ""))
        text_to_labels.setdefault(nt, set()).add(r.get("label", ""))
    conflicting_labels = sum(1 for v in text_to_labels.values() if len(v) > 1)

    pii = audit_pii(full_texts)

    return {
        "full_cols": full_cols,
        "full_count": len(full_rows),
        "full_empty": sum(1 for t in full_norm if not t),
        "full_unique_norm": len(full_set),
        "full_dups_norm": len(full_rows) - len(full_set),
        "full_conflicting_labels": conflicting_labels,
        "full_labels": Counter(r.get("label", "") for r in full_rows),
        "full_len": length_stats(full_texts),
        "train_count": len(train_rows),
        "train_labels": Counter(r.get("label", "") for r in train_rows),
        "train_unique_norm": len(train_set),
        "test_count": len(test_rows),
        "test_labels": Counter(r.get("label", "") for r in test_rows),
        "test_unique_norm": len(test_set),
        "train_test_overlap_norm": len(train_set & test_set),
        "s300_count": len(s300_rows),
        "s300_cols": s300_cols,
        "s300_unique_norm": len(s300_set),
        "s300_overlap_full_norm": len(s300_set & full_set),
        "s300_overlap_full_id": len(
            set(r.get("message_id", "") for r in s300_rows)
            & set(r.get("message_id", "") for r in full_rows)
        ),
        "pii": pii,
    }


def extract_domain(url: str) -> str:
    if not url:
        return ""
    u = url.strip().lower()
    if "://" not in u:
        u = "http://" + u
    try:
        host = urlparse(u).hostname or ""
    except Exception:
        host = ""
    if host.startswith("www."):
        host = host[4:]
    return host


def analyze_p0_phishvn():
    phishvn_dir = os.path.join(DATA_RAW, "p0_phishvn")
    all_files = []
    for dp, _, fns in os.walk(phishvn_dir):
        for fn in fns:
            all_files.append(os.path.relpath(os.path.join(dp, fn), phishvn_dir))
    all_files.sort()

    cols, rows = read_csv_rows("p0_phishvn/data/dataset_url.csv")
    dup_cols, dup_rows = read_csv_rows("p0_phishvn/data/url_duplicates.csv")

    label_counts = Counter(r.get("label", "") for r in rows)
    tier_col = next((c for c in cols if "tier" in c.lower() or "confidence" in c.lower()), None)
    tier_counts = Counter(r.get(tier_col, "") for r in rows) if tier_col else Counter()
    source_counts = Counter(r.get("source", "") for r in rows)
    scenario_counts = Counter(r.get("scenario", "") for r in rows)
    org_counts = Counter(r.get("impersonated_org", "") for r in rows)
    split_col = next((c for c in cols if "split" in c.lower()), None)
    split_counts = Counter(r.get(split_col, "") for r in rows) if split_col else Counter()

    # Cross-tab label x tier
    label_tier = Counter((r.get("label", ""), r.get(tier_col, "")) for r in rows) if tier_col else Counter()

    url_col = next((c for c in cols if c.lower() in ("url", "raw_url", "url_raw", "canonical_url")), None)
    if not url_col:
        url_col = next((c for c in cols if "url" in c.lower()), None)
    domain_col = next((c for c in cols if "domain" in c.lower()), None)

    phishvn_domains = set()
    phishvn_phish_domains = set()
    for r in rows:
        d = (r.get(domain_col, "") if domain_col else "") or extract_domain(r.get(url_col, "") if url_col else "")
        d = d.strip().lower()
        if d.startswith("www."):
            d = d[4:]
        if d:
            phishvn_domains.add(d)
            if str(r.get("label", "")).lower() in ("1", "phishing", "malicious", "scam", "true"):
                phishvn_phish_domains.add(d)

    # Check splits folder if exists
    split_files_counts = {}
    for rel in all_files:
        if rel.startswith("splits/") and rel.endswith(".csv"):
            _, srows = read_csv_rows(os.path.join("p0_phishvn", rel))
            split_files_counts[rel] = len(srows)

    return {
        "all_files": all_files,
        "cols": cols,
        "count": len(rows),
        "dup_count": len(dup_rows),
        "unique_after_drop": len(rows) - len(dup_rows),
        "label_counts": label_counts,
        "tier_col": tier_col,
        "tier_counts": tier_counts,
        "label_tier": label_tier,
        "source_counts": source_counts,
        "scenario_counts": scenario_counts,
        "org_top15": org_counts.most_common(15),
        "split_col": split_col,
        "split_counts": split_counts,
        "split_files_counts": split_files_counts,
        "url_col": url_col,
        "domain_col": domain_col,
        "unique_domains": len(phishvn_domains),
        "phish_domains_set": phishvn_phish_domains,
        "all_domains_set": phishvn_domains,
    }


def analyze_p1_mishra():
    cols, rows = read_csv_rows("p1_mishra_smishing/Dataset_5971.csv")
    raw_labels = Counter(r.get("LABEL", "") for r in rows)
    norm_labels = Counter((r.get("LABEL", "") or "").strip().lower() for r in rows)
    texts = [r.get("TEXT", "") for r in rows]
    norms = [norm_text(t) for t in texts]
    return {
        "cols": cols,
        "count": len(rows),
        "empty": sum(1 for n in norms if not n),
        "unique_norm": len(set(norms)),
        "dups_norm": len(rows) - len(set(norms)),
        "raw_labels": raw_labels,
        "norm_labels": norm_labels,
        "len": length_stats(texts),
    }


def analyze_p1_bothbosu():
    cols, all_rows = read_csv_rows("p1_bothbosu_scam_dialogue/scam-dialogue_all.csv")
    _, tr_rows = read_csv_rows("p1_bothbosu_scam_dialogue/scam-dialogue_train.csv")
    _, te_rows = read_csv_rows("p1_bothbosu_scam_dialogue/scam-dialogue_test.csv")

    all_texts = [r.get("dialogue", "") for r in all_rows]
    all_norms = [norm_text(t) for t in all_texts]
    tr_norms = set(norm_text(r.get("dialogue", "")) for r in tr_rows)
    te_norms = set(norm_text(r.get("dialogue", "")) for r in te_rows)

    return {
        "cols": cols,
        "all_count": len(all_rows),
        "train_count": len(tr_rows),
        "test_count": len(te_rows),
        "empty": sum(1 for n in all_norms if not n),
        "unique_norm": len(set(all_norms)),
        "dups_norm": len(all_rows) - len(set(all_norms)),
        "train_test_overlap": len(tr_norms & te_norms),
        "labels": Counter(r.get("label", "") for r in all_rows),
        "types": Counter(r.get("type", "") for r in all_rows),
        "label_x_type": Counter((r.get("label", ""), r.get("type", "")) for r in all_rows),
        "len": length_stats(all_texts),
    }


def analyze_p2_vispamreviews():
    cols, rows = read_csv_rows("p2_vispamreviews/ViSpamReviews.csv")
    texts = [r.get("Comment", "") for r in rows]
    norms = [norm_text(t) for t in texts]
    return {
        "cols": cols,
        "count": len(rows),
        "empty": sum(1 for n in norms if not n),
        "unique_norm": len(set(norms)),
        "dups_norm": len(rows) - len(set(norms)),
        "split_counts": Counter(r.get("type", "") for r in rows),
        "label_counts": Counter(r.get("Label", "") for r in rows),
        "spam_label_counts": Counter(r.get("SpamLabel", "") for r in rows),
        "len": length_stats(texts),
    }


def analyze_p2_phishing_db(phishvn_all_domains, phishvn_phish_domains):
    vn_kw_re = re.compile(
        r"(?:\.vn(?:$|/|:)|\bmomo\b|vietcombank|vcb|techcombank|bidv|agribank|vietinbank|"
        r"mbbank|vpbank|sacombank|acb|tpbank|zalopay|vnpay|viettel|vnpt|mobifone|vinaphone|"
        r"vneid|dichvucong|bhxh|gdt|ghn|ghtk|vnpost|shopee|lazada|tiki|chotot)",
        re.IGNORECASE,
    )

    def read_lines(rel):
        path = os.path.join(DATA_RAW, rel)
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]

    domains = read_lines("p2_phishing_database/phishing-domains-ACTIVE.txt")
    ips = read_lines("p2_phishing_database/phishing-IPs-ACTIVE.txt")
    links = read_lines("p2_phishing_database/phishing-links-ACTIVE.txt")

    domains_norm = set(d.lower().lstrip("www.") if d.lower().startswith("www.") else d.lower() for d in domains)
    # Fix lstrip bug: use conditional slice
    domains_norm = set(d.lower()[4:] if d.lower().startswith("www.") else d.lower() for d in domains)
    vn_tld_domains = [d for d in domains_norm if d.endswith(".vn")]
    vn_kw_domains = [d for d in domains_norm if vn_kw_re.search(d)]
    vn_kw_links = [u for u in links if vn_kw_re.search(u)]

    overlap_all = domains_norm & phishvn_all_domains
    overlap_phish = domains_norm & phishvn_phish_domains

    return {
        "domains_total": len(domains),
        "domains_unique": len(domains_norm),
        "ips_total": len(ips),
        "ips_unique": len(set(ips)),
        "links_total": len(links),
        "links_unique": len(set(links)),
        "vn_tld_domains_count": len(vn_tld_domains),
        "vn_tld_domains_sample": sorted(vn_tld_domains)[:10],
        "vn_kw_domains_count": len(vn_kw_domains),
        "vn_kw_domains_sample": sorted(vn_kw_domains)[:10],
        "vn_kw_links_count": len(vn_kw_links),
        "overlap_phishvn_all_domains": len(overlap_all),
        "overlap_phishvn_phish_domains": len(overlap_phish),
    }


def fmt_counter(c: Counter) -> str:
    return ", ".join(f"`{k}`: {v:,}" for k, v in c.most_common())


def main():
    p0_sms = analyze_p0_vietnamese_sms()
    p0_phishvn = analyze_p0_phishvn()
    p1_mishra = analyze_p1_mishra()
    p1_bothbosu = analyze_p1_bothbosu()
    p2_vispam = analyze_p2_vispamreviews()
    p2_pdb = analyze_p2_phishing_db(
        p0_phishvn["all_domains_set"], p0_phishvn["phish_domains_set"]
    )

    lines = [
        "# EDA & DATA HYGIENE AUDIT REPORT — SCAM RADAR (`data_raw/`)",
        "",
        f"**Generated At:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        "**Script:** `scripts/eda_data_raw.py` (read-only audit on `data_raw/`)  ",
        "**Aligned Architecture:** `DEC-010` (Option A1: `BAAI/bge-m3` + calibrated Binary Risk % Model + Unsupervised Clustering + Phone/URL Lookup)",
        "",
        "---",
        "",
        "## 1. Executive Summary Table (`Fact`)",
        "",
        "| Priority | Dataset | Raw Rows / Entries | Unique (Norm) | Exact/Norm Dups | Empty | Key Role in Option A1 |",
        "|---|---|---:|---:|---:|---:|---|",
        f"| **P0** | `p0_vietnamese_sms/full_dataset.csv` | {p0_sms['full_count']:,} | {p0_sms['full_unique_norm']:,} | {p0_sms['full_dups_norm']:,} | {p0_sms['full_empty']} | Primary VN supervised binary risk data |",
        f"| **P0** | `p0_phishvn/data/dataset_url.csv` | {p0_phishvn['count']:,} | {p0_phishvn['unique_after_drop']:,} *(via `url_duplicates.csv`)* | {p0_phishvn['dup_count']:,} | 0 | VN phishing URL lookup + scenario tags |",
        f"| **P1** | `p1_mishra_smishing/Dataset_5971.csv` | {p1_mishra['count']:,} | {p1_mishra['unique_norm']:,} | {p1_mishra['dups_norm']:,} | {p1_mishra['empty']} | Train-only smishing/ham (after VN translation) |",
        f"| **P1** | `p1_bothbosu_scam_dialogue/scam-dialogue_all.csv` | {p1_bothbosu['all_count']:,} | {p1_bothbosu['unique_norm']:,} | {p1_bothbosu['dups_norm']:,} | {p1_bothbosu['empty']} | Train-only dialogues/scenarios (after localization) |",
        f"| **P2** | `p2_vispamreviews/ViSpamReviews.csv` | {p2_vispam['count']:,} | {p2_vispam['unique_norm']:,} | {p2_vispam['dups_norm']:,} | {p2_vispam['empty']} | Train-only benign/promo boundary sample |",
        f"| **P2** | `p2_phishing_database/` (ACTIVE) | {p2_pdb['domains_total']:,} domains / {p2_pdb['links_total']:,} links / {p2_pdb['ips_total']:,} IPs | {p2_pdb['domains_unique']:,} domains | — | 0 | Optional VN-filtered URL/domain lookup |",
        "",
        "---",
        "",
        "## 2. P0 — Vietnamese SMS Dataset (`p0_vietnamese_sms/`)",
        "",
        f"- **Columns (`full_dataset.csv`):** `{p0_sms['full_cols']}`",
        f"- **Label distribution (`full_dataset.csv`):** {fmt_counter(p0_sms['full_labels'])}",
        f"- **Official split files:** `train.csv` = {p0_sms['train_count']:,} ({fmt_counter(p0_sms['train_labels'])}); `test.csv` = {p0_sms['test_count']:,} ({fmt_counter(p0_sms['test_labels'])})",
        f"- **Duplicates & Leakage Check:**",
        f"  - Normalized duplicates inside `full_dataset.csv`: **{p0_sms['full_dups_norm']:,}** (conflicting labels on identical normalized text: **{p0_sms['full_conflicting_labels']}**)",
        f"  - Overlap between `train.csv` and `test.csv` (normalized text): **{p0_sms['train_test_overlap_norm']:,}**",
        f"  - `sample_300.csv` (cols: `{p0_sms['s300_cols']}`): **{p0_sms['s300_count']}** rows ({p0_sms['s300_unique_norm']} unique) — overlap with `full_dataset.csv`: **{p0_sms['s300_overlap_full_norm']}** by text, **{p0_sms['s300_overlap_full_id']}** by `message_id`.",
        f"- **Character length (`full_dataset.csv`):** min={p0_sms['full_len']['min']}, median={p0_sms['full_len']['median']}, mean={p0_sms['full_len']['mean']}, p95={p0_sms['full_len']['p95']}, max={p0_sms['full_len']['max']}",
        "",
        "### PII & Placeholder Audit (`full_dataset.csv`)",
        f"- **Existing placeholders found:** {fmt_counter(p0_sms['pii']['placeholder_counts']) if p0_sms['pii']['placeholder_counts'] else 'None'}",
        f"- **Regex PII hits (requires review before any external LLM call):**",
        f"  - Potential VN mobile numbers (`0[35789]\\d{{8}}` / `+84...`): **{p0_sms['pii']['vn_phone_rows']}** rows (masked samples: `{p0_sms['pii']['vn_phone_samples']}`)",
        f"  - Hotlines (`1800/1900...`): **{p0_sms['pii']['hotline_rows']}** rows",
        f"  - Other 9–16 digit sequences (potential STK/CCCD/order IDs): **{p0_sms['pii']['long_digit_rows']}** rows (masked samples: `{p0_sms['pii']['long_digit_samples']}`)",
        f"  - Emails: **{p0_sms['pii']['email_rows']}** rows (masked samples: `{p0_sms['pii']['email_samples']}`)",
        f"  - Raw URLs (`http/https/www`): **{p0_sms['pii']['url_rows']}** rows (samples: `{p0_sms['pii']['url_samples']}`)",
        "",
        "---",
        "",
        "## 3. P0 — PhishVN v5 (`p0_phishvn/`)",
        "",
        f"- **Archive contents ({len(p0_phishvn['all_files'])} files):** `{p0_phishvn['all_files']}`",
        f"- **Columns (`dataset_url.csv`, {len(p0_phishvn['cols'])} cols):** `{p0_phishvn['cols']}`",
        f"- **Rows:** {p0_phishvn['count']:,} total | `url_duplicates.csv`: {p0_phishvn['dup_count']:,} duplicate rows → **{p0_phishvn['unique_after_drop']:,}** unique URLs after deduplication",
        f"- **Unique normalized domains:** {p0_phishvn['unique_domains']:,}",
        f"- **Label counts:** {fmt_counter(p0_phishvn['label_counts'])}",
        f"- **Confidence tier (`{p0_phishvn['tier_col']}`):** {fmt_counter(p0_phishvn['tier_counts'])}",
        f"- **Label × Tier:** {fmt_counter(p0_phishvn['label_tier'])}",
        f"- **Sources:** {fmt_counter(p0_phishvn['source_counts'])}",
        f"- **Scenarios:** {fmt_counter(p0_phishvn['scenario_counts'])}",
        f"- **Top 15 Impersonated Orgs:** `{p0_phishvn['org_top15']}`",
        f"- **Official split column (`{p0_phishvn['split_col']}`):** {fmt_counter(p0_phishvn['split_counts']) if p0_phishvn['split_counts'] else 'Not in dataset_url.csv'}",
        f"- **Split files:** `{p0_phishvn['split_files_counts']}`",
        "",
        "---",
        "",
        "## 4. P1 — Mishra & Soni SMS Phishing (`p1_mishra_smishing/`)",
        "",
        f"- **Columns:** `{p1_mishra['cols']}`",
        f"- **Rows:** {p1_mishra['count']:,} | Unique (norm): {p1_mishra['unique_norm']:,} | Duplicates: **{p1_mishra['dups_norm']:,}** | Empty: {p1_mishra['empty']}",
        f"- **Raw `LABEL` values (case-sensitive):** {fmt_counter(p1_mishra['raw_labels'])}",
        f"- **Normalized `LABEL` values (lowercase):** {fmt_counter(p1_mishra['norm_labels'])}",
        f"- **Character length:** min={p1_mishra['len']['min']}, median={p1_mishra['len']['median']}, mean={p1_mishra['len']['mean']}, p95={p1_mishra['len']['p95']}, max={p1_mishra['len']['max']}",
        "",
        "---",
        "",
        "## 5. P1 — BothBosu Scam Dialogue (`p1_bothbosu_scam_dialogue/`)",
        "",
        f"- **Columns:** `{p1_bothbosu['cols']}`",
        f"- **Rows:** `all`={p1_bothbosu['all_count']:,} (`train`={p1_bothbosu['train_count']:,}, `test`={p1_bothbosu['test_count']:,}) | Unique (norm): {p1_bothbosu['unique_norm']:,} | Duplicates: {p1_bothbosu['dups_norm']:,} | Train/Test overlap: {p1_bothbosu['train_test_overlap']}",
        f"- **Labels:** {fmt_counter(p1_bothbosu['labels'])}",
        f"- **Types:** {fmt_counter(p1_bothbosu['types'])}",
        f"- **Label × Type:** {fmt_counter(p1_bothbosu['label_x_type'])}",
        f"- **Character length:** min={p1_bothbosu['len']['min']}, median={p1_bothbosu['len']['median']}, mean={p1_bothbosu['len']['mean']}, p95={p1_bothbosu['len']['p95']}, max={p1_bothbosu['len']['max']}",
        "",
        "---",
        "",
        "## 6. P2 — ViSpamReviews (`p2_vispamreviews/`)",
        "",
        f"- **Columns:** `{p2_vispam['cols']}`",
        f"- **Rows:** {p2_vispam['count']:,} | Unique (norm): {p2_vispam['unique_norm']:,} | Duplicates: **{p2_vispam['dups_norm']:,}** | Empty: {p2_vispam['empty']}",
        f"- **Split (`type`):** {fmt_counter(p2_vispam['split_counts'])}",
        f"- **Binary `Label`:** {fmt_counter(p2_vispam['label_counts'])}",
        f"- **Multi-class `SpamLabel`:** {fmt_counter(p2_vispam['spam_label_counts'])}",
        f"- **Character length:** min={p2_vispam['len']['min']}, median={p2_vispam['len']['median']}, mean={p2_vispam['len']['mean']}, p95={p2_vispam['len']['p95']}, max={p2_vispam['len']['max']}",
        "",
        "---",
        "",
        "## 7. P2 — Phishing.Database (`p2_phishing_database/`)",
        "",
        f"- **Active Domains:** {p2_pdb['domains_total']:,} total ({p2_pdb['domains_unique']:,} unique)",
        f"- **Active IPs:** {p2_pdb['ips_total']:,} total ({p2_pdb['ips_unique']:,} unique)",
        f"- **Active Links:** {p2_pdb['links_total']:,} total ({p2_pdb['links_unique']:,} unique)",
        f"- **Vietnam-Relevant Slice:**",
        f"  - `.vn` TLD domains: **{p2_pdb['vn_tld_domains_count']:,}** (samples: `{p2_pdb['vn_tld_domains_sample']}`)",
        f"  - Domains matching `.vn` or VN bank/e-wallet/brand keywords: **{p2_pdb['vn_kw_domains_count']:,}** (samples: `{p2_pdb['vn_kw_domains_sample']}`)",
        f"  - Links matching `.vn` or VN keywords: **{p2_pdb['vn_kw_links_count']:,}**",
        f"- **Domain Overlap with PhishVN:** {p2_pdb['overlap_phishvn_all_domains']:,} (all PhishVN domains) / {p2_pdb['overlap_phishvn_phish_domains']:,} (PhishVN phishing domains)",
        "",
        "---",
        "",
        "## 8. Actionable Cleaning Rules Derived for Step 3 (`data_processed/`)",
        "",
        "1. **Primary VN Binary Text (`p0_vietnamese_sms`):** Deduplicate normalized text before splitting; drop `sample_300.csv` if redundant/unlabeled; resolve any conflicting labels; run extra PII regex sanitization if any raw phone/STK/email hits were found.",
        "2. **PhishVN Lookup Table (`p0_phishvn`):** Remove duplicate rows listed in `url_duplicates.csv`; retain `tier` (`gold`/`silver` vs `bronze`) and `scenario`/`impersonated_org` metadata for lookup confidence & clustering evaluation.",
        "3. **P1 English Sources (`p1_mishra_smishing`, `p1_bothbosu_scam_dialogue`):** Normalize `LABEL` casing in Mishra (`Smishing`/`smishing` → `scam`, `ham` → `normal`, decide handling of `spam`); deduplicate before any translation; strictly tag `source=translated` and restrict to **Train only**.",
        "4. **P2 Benign/Promo Boundary (`p2_vispamreviews`):** Sample clean `NO-SPAM` / promo rows (e.g., 1,000–2,000 deduplicated rows) for **Train only** so the model learns that harmless VN e-commerce text ≠ financial scam.",
        "5. **P2 Phishing.Database Lookup (`p2_phishing_database`):** Filter to `.vn` + VN-keyword domains/links and deduplicate against `PhishVN` to keep the lookup table lightweight and Vietnam-relevant.",
    ]

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"EDA report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
