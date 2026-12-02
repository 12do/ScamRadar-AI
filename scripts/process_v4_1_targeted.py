#!/usr/bin/env python3
"""
Step 6: Process V4.1 Targeted LLM Data (data_raw/p1_v4_1_targeted/raw_llm_v4_1.csv).
- Python 3 standard library only, deterministic.
- Enforces 0% overlap with val_vi.csv, test_vi_internal.csv, and train_aux_vi_targeted_v4.csv.
- Enforces 0 raw PII hits (emails, VN phones, 9-16 digit sequences excluding 1800/1900 hotlines).
- Verifies valid binary labels (0/1), style=='unaccented' diacritic cleanliness, and (TB)/[TB] balance.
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

RE_EMAIL = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
RE_VN_PHONE = re.compile(r"(?<!\d)(?:\+?84|0)(?:3|5|7|8|9)\d{8}(?!\d)")
RE_HOTLINE = re.compile(r"(?<!\d)1[89]00\d{4,6}(?!\d)")
RE_LONG_DIGITS = re.compile(r"(?<!\d)\d{9,16}(?!\d)")
RE_VI_ACCENT = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)
RE_TB_PREFIX = re.compile(r"^\s*(?:\(TB\)|\[TB\])", re.IGNORECASE)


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
    if not os.path.exists(csv_path):
        return norms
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


def process_v4_1_targeted(val_norms, test_norms, v4_norms, train_vi_norms):
    raw_path = os.path.join(DATA_RAW, "p1_v4_1_targeted", "raw_llm_v4_1.csv")
    with open(raw_path, "r", encoding="utf-8-sig", errors="replace") as f:
        raw_text = f.read()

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
    v4_overlap_dropped = 0
    unacc_with_accent_rows = []

    for text, label, scenario, style, source in raw_data_rows:
        txt = sanitize_pii(text)
        nt = norm_text(txt)
        if not nt:
            continue
        if nt in val_norms or nt in test_norms:
            leak_dropped += 1
            continue
        if nt in v4_norms:
            v4_overlap_dropped += 1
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
            unacc_with_accent_rows.append((len(clean_rows), txt[:80]))

        clean_rows.append(
            {
                "id": f"v4_1_tgt_{len(clean_rows):04d}",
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
    out_path = os.path.join(TEXT_DIR, "train_aux_vi_targeted_v4_1.csv")
    write_csv(out_path, out_fields, clean_rows)

    # Assertions
    out_norms = set(norm_text(r["text"]) for r in clean_rows)
    assert len(out_norms & val_norms) == 0, "LEAKAGE: V4.1 overlaps val_vi!"
    assert len(out_norms & test_norms) == 0, "LEAKAGE: V4.1 overlaps test_vi_internal!"
    assert len(out_norms & v4_norms) == 0, "OVERLAP: V4.1 overlaps train_aux_vi_targeted_v4!"
    pii = check_pii_hits(clean_rows)
    assert pii["email"] == 0 and pii["vn_phone"] == 0 and pii["long_digits"] == 0, f"PII leak in V4.1: {pii}"

    train_vi_overlap = len(out_norms & train_vi_norms)
    tb_by_label = Counter(r["label"] for r in clean_rows if RE_TB_PREFIX.search(r["text"]))
    accented_by_label = Counter(
        (r["label"], "accented" if RE_VI_ACCENT.search(r["text"]) else "no_accent") for r in clean_rows
    )

    print("=== V4.1 TARGETED AUDIT ===")
    print(f"Header rows skipped: {header_rows_skipped}")
    print(f"Raw data rows: {len(raw_data_rows)} | Raw labels: {dict(raw_label_counts)}")
    print(
        f"Duplicates dropped: {dups_dropped} | Val/Test overlap dropped: {leak_dropped} "
        f"| V4 overlap dropped: {v4_overlap_dropped}"
    )
    print(f"Clean unique rows saved to {out_path}: {len(clean_rows)}")
    print("Clean labels:", dict(Counter(r["label"] for r in clean_rows)))
    print("Clean by source:", dict(Counter(r["source"] for r in clean_rows)))
    print("Clean by label x scenario:")
    for (lbl, scen), cnt in sorted(Counter((r["label"], r["scenario"]) for r in clean_rows).items()):
        print(f"  label={lbl} | {scen}: {cnt}")
    print("Clean by label x style:")
    for (lbl, sty), cnt in sorted(Counter((r["label"], r["style"]) for r in clean_rows).items()):
        print(f"  label={lbl} | {sty}: {cnt}")
    print("Actual diacritic split (label x accented/no_accent):", dict(sorted(accented_by_label.items())))
    print("(TB)/[TB] prefix count by label:", dict(sorted(tb_by_label.items())))
    print(f"Overlap with train_vi_only.csv: {train_vi_overlap}")
    print(f"Quality flag -> style=='unaccented' rows still containing accented Vietnamese chars: {len(unacc_with_accent_rows)}")
    for idx, sample in unacc_with_accent_rows[:5]:
        print(f"  [!] row {idx}: {sample}")
    print("PII hits after sanitization:", pii)
    return clean_rows


def main():
    val_norms = load_norms(os.path.join(TEXT_DIR, "val_vi.csv"))
    test_norms = load_norms(os.path.join(TEXT_DIR, "test_vi_internal.csv"))
    v4_norms = load_norms(os.path.join(TEXT_DIR, "train_aux_vi_targeted_v4.csv"))
    train_vi_norms = load_norms(os.path.join(TEXT_DIR, "train_vi_only.csv"))
    process_v4_1_targeted(val_norms, test_norms, v4_norms, train_vi_norms)
    print("\nALL V4.1 ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
