#!/usr/bin/env python3
"""
Step 5: Process V4 Targeted LLM Data (data_raw/p1_v4_targeted/raw_llm_v4.csv)
and sanitize/clean the 56 real Vietnamese hard negatives (data_processed/templates/hard_negatives_template.csv).
- Python 3 standard library only, deterministic.
- Enforces 0% overlap with val_vi.csv & test_vi_internal.csv, 0 raw PII, valid binary labels.
"""

import csv
import io
import os
import re
import sys
from collections import Counter

csv.field_size_limit(sys.maxsize)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(ROOT, "data_raw")
DATA_PROC = os.path.join(ROOT, "data_processed")
TEXT_DIR = os.path.join(DATA_PROC, "text")
TPL_DIR = os.path.join(DATA_PROC, "templates")

RE_EMAIL = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
RE_VN_PHONE = re.compile(r"(?<!\d)(?:\+?84|0)(?:3|5|7|8|9)\d{8}(?!\d)")
RE_HOTLINE = re.compile(r"(?<!\d)1[89]00\d{4,6}(?!\d)")
RE_LONG_DIGITS = re.compile(r"(?<!\d)\d{9,16}(?!\d)")
RE_VI_ACCENT = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)


def norm_text(s: str) -> str:
    if not s:
        return ""
    return re.sub(r"\s+", " ", s.strip().lower())


def sanitize_pii(text: str) -> str:
    if not text:
        return ""
    t = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n").strip()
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
    email_hits = phone_hits = long_digit_hits = 0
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


def load_norms(csv_path):
    norms = set()
    with open(csv_path, "r", encoding="utf-8-sig", errors="replace") as f:
        for r in csv.DictReader(f):
            nt = norm_text(r.get("text", ""))
            if nt:
                norms.add(nt)
    return norms


def write_csv(path, fieldnames, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def process_v4_targeted(val_norms, test_norms):
    raw_path = os.path.join(DATA_RAW, "p1_v4_targeted", "raw_llm_v4.csv")
    with open(raw_path, "r", encoding="utf-8-sig", errors="replace") as f:
        raw_text = f.read()

    # Strip inline BOM characters and parse CSV rows
    cleaned_raw = raw_text.replace("\ufeff", "")
    reader = csv.reader(io.StringIO(cleaned_raw))

    header_rows_skipped = 0
    raw_data_rows = []
    for row in reader:
        if not row or all(not c.strip() for c in row):
            continue
        if [c.strip().lower() for c in row[:5]] == ["text", "label", "scenario", "style", "source"]:
            header_rows_skipped += 1
            continue
        if len(row) < 5:
            raise ValueError(f"Malformed row (<5 cols): {row}")
        raw_data_rows.append(row[:5])

    raw_label_counts = Counter(r[1].strip() for r in raw_data_rows)
    seen = set()
    clean_rows = []
    dups_dropped = 0
    leak_dropped = 0
    unacc_with_accent_count = 0

    for idx, (text, label, scenario, style, source) in enumerate(raw_data_rows):
        txt = sanitize_pii(text)
        nt = norm_text(txt)
        if not nt:
            continue
        if nt in val_norms or nt in test_norms:
            leak_dropped += 1
            continue
        if nt in seen:
            dups_dropped += 1
            continue
        seen.add(nt)

        lbl = int(label.strip())
        assert lbl in (0, 1), f"Invalid label: {label}"
        scen = scenario.strip()
        sty = style.strip()
        src = source.strip()

        if sty == "unaccented" and RE_VI_ACCENT.search(txt):
            unacc_with_accent_count += 1

        clean_rows.append(
            {
                "id": f"v4_tgt_{len(clean_rows):04d}",
                "text": txt,
                "label": lbl,
                "scenario": scen,
                "style": sty,
                "source": src,
                "lang": "vi",
                "domain_type": "sms_targeted_llm",
                "is_primary_vi": 0,
            }
        )

    out_fields = ["id", "text", "label", "scenario", "style", "source", "lang", "domain_type", "is_primary_vi"]
    out_path = os.path.join(TEXT_DIR, "train_aux_vi_targeted_v4.csv")
    write_csv(out_path, out_fields, clean_rows)

    # Assertions
    out_norms = set(norm_text(r["text"]) for r in clean_rows)
    assert len(out_norms & val_norms) == 0, "LEAKAGE: V4 overlaps val_vi!"
    assert len(out_norms & test_norms) == 0, "LEAKAGE: V4 overlaps test_vi_internal!"
    pii = check_pii_hits(clean_rows)
    assert pii["email"] == 0 and pii["vn_phone"] == 0 and pii["long_digits"] == 0, f"PII leak in V4: {pii}"

    print("=== V4 TARGETED AUDIT ===")
    print(f"Header rows skipped: {header_rows_skipped}")
    print(f"Raw data rows: {len(raw_data_rows)} | Raw labels: {dict(raw_label_counts)}")
    print(f"Duplicates dropped: {dups_dropped} | Val/Test overlap dropped: {leak_dropped}")
    print(f"Clean unique rows saved to {out_path}: {len(clean_rows)}")
    print("Clean labels:", dict(Counter(r["label"] for r in clean_rows)))
    print("Clean by source:", dict(Counter(r["source"] for r in clean_rows)))
    print("Clean by label x scenario:", dict(Counter((r["label"], r["scenario"]) for r in clean_rows)))
    print("Clean by label x style:", dict(Counter((r["label"], r["style"]) for r in clean_rows)))
    print(f"Quality flag -> style=='unaccented' rows still containing accented Vietnamese chars: {unacc_with_accent_count}")
    print("PII hits after sanitization:", pii)
    return clean_rows


def process_real_hard_negatives(val_norms, test_norms):
    in_path = os.path.join(TPL_DIR, "hard_negatives_template.csv")
    with open(in_path, "r", encoding="utf-8-sig", errors="replace") as f:
        rows = list(csv.DictReader(f))

    seen = set()
    clean_rows = []
    dups = 0
    for idx, r in enumerate(rows):
        txt = sanitize_pii(r.get("text", ""))
        nt = norm_text(txt)
        if not nt:
            continue
        if nt in seen:
            dups += 1
            continue
        seen.add(nt)
        lbl = int((r.get("label", "0") or "0").strip())
        assert lbl in (0, 1)
        clean_rows.append(
            {
                "id": (r.get("id", "") or f"hn_real_{idx:03d}").strip(),
                "text": txt,
                "label": lbl,
                "category": (r.get("category", "") or "").strip(),
                "source": "real_hard_negatives_team",
                "lang": "vi",
                "domain_type": "sms_real_hard_neg",
                "is_primary_vi": 1,
            }
        )

    out_fields = ["id", "text", "label", "category", "source", "lang", "domain_type", "is_primary_vi"]
    out_path = os.path.join(TEXT_DIR, "hard_negatives_real_clean.csv")
    write_csv(out_path, out_fields, clean_rows)

    pii = check_pii_hits(clean_rows)
    assert pii["email"] == 0 and pii["vn_phone"] == 0 and pii["long_digits"] == 0, f"PII leak in HN: {pii}"

    hn_norms = set(norm_text(r["text"]) for r in clean_rows)
    print("\n=== REAL HARD NEGATIVES (56) AUDIT ===")
    print(f"Raw rows: {len(rows)} | Duplicates dropped: {dups} | Clean unique saved to {out_path}: {len(clean_rows)}")
    print("Labels:", dict(Counter(r["label"] for r in clean_rows)))
    print("Categories:", dict(Counter(r["category"] for r in clean_rows)))
    print(f"Overlap with val_vi: {len(hn_norms & val_norms)} | Overlap with test_vi_internal: {len(hn_norms & test_norms)}")
    print("PII hits after sanitization:", pii)
    return clean_rows


def main():
    val_norms = load_norms(os.path.join(TEXT_DIR, "val_vi.csv"))
    test_norms = load_norms(os.path.join(TEXT_DIR, "test_vi_internal.csv"))
    process_v4_targeted(val_norms, test_norms)
    process_real_hard_negatives(val_norms, test_norms)
    print("\nALL STEP 5 ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
