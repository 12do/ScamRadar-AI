#!/usr/bin/env python3
"""
Build deterministic simulated campaign benchmark dataset for Scam Radar Campaign Engine.

Input (immutable):
    data_raw/sms_v8_train.csv

Output:
    data_processed/campaigns/simulated_campaigns_v8.csv

Implements the 5-point specification in PROJECT_STATE.md (Section 3):
1. Separate labels cleanly:
   - `lua_dao` (label=1.0, 2,936 rows) -> primary campaign ground truth
     (`record_role='campaign_scam'`, `campaign_gt_id=template_id`,
     `topic_gt=chu_de`, `group_gt=nhom_chu_de`).
   - Stratified noise slice (150 `hop_le` + 150 `nghi_ngo` = 300 rows) ->
     explicitly flagged (`noise_hop_le`, `noise_nghi_ngo`, `campaign_gt_id=''`)
     for False-Merge Rate evaluation. Never mixes `label=NaN` into campaign GT.
2. Start from `text_raw` (NOT `text` which pre-masks URLs as `[LINK]`).
   Extract entities from `text_raw`, then apply `ml.features.sanitize_pii()`.
3. Strip trailing punctuation (`.,;:!?)]}>"'`) and normalize URLs/domains
   before HMAC-SHA256 hashing (`DEC-005`). Zero raw PII stored in output.
4. Inject controlled deterministic simulation signals (`seed=42`):
   - 14-day ISO-8601 `timestamp` + simulated `reporter_id` across 3 balanced
     temporal profiles (`burst_48h`, `steady_14d`, `decaying_old`).
   - Controlled shared suspicious entity HMACs for 30-50% of reports within
     ~70% of scam campaigns (keeping ~30% semantic-only and 0% noise leakage).
5. Generate normalized `ctfidf_text` view (zero-width stripped, diacritic-stripped,
   lowercased, PII tags removed) and run strict hygiene assertions.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import math
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Set, Tuple
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.features import (  # noqa: E402
    RE_EMAIL,
    RE_HOTLINE,
    RE_LONG_DIGITS,
    RE_URL,
    RE_VN_PHONE,
    sanitize_pii,
    strip_vietnamese_diacritics,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
RAW_CSV = ROOT / "data_raw" / "sms_v8_train.csv"
OUT_CSV = ROOT / "data_processed" / "campaigns" / "simulated_campaigns_v8.csv"

# Deterministic benchmark-only HMAC key (NOT a production secret)
BENCHMARK_HMAC_KEY = b"SCAM_RADAR_BENCHMARK_HMAC_KEY_V8"

NOISE_HOP_LE_COUNT = 150
NOISE_NGHI_NGO_COUNT = 150

# 14-day simulation window ending 2026-11-28T23:59:59Z
REF_END_UTC = datetime(2026, 11, 28, 23, 59, 59, tzinfo=timezone.utc)
WINDOW_DAYS = 14

# ~70% of campaigns receive controlled shared entities (30-50% of their reports)
INJECT_CAMPAIGN_RATIO = 0.70
INJECT_MIN_FRAC = 0.30
INJECT_MAX_FRAC = 0.50
REPEAT_REPORTER_PROB = 0.08

TRAILING_URL_PUNCT = ".,;:!?)]}>\"'`"
RE_ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
RE_PII_TAGS = re.compile(r"\[(?:PHONE|NUMBER|EMAIL)\]", re.IGNORECASE)
# Catch formatted Vietnamese phones with any dot/dash/space grouping (e.g. 0912.345.678, 090-000-041-7)
RE_FORMATTED_VN_PHONE = re.compile(
    r"(?<!\d)(?:\+?84|0)(?:3|5|7|8|9)(?:[\s.\-]?\d){8}(?!\d)"
)
RE_SPACED_HOTLINE = re.compile(r"(?<!\d)1[89]00[\s.\-]\d{4,6}(?!\d)")

OUTPUT_COLUMNS = [
    "report_id",
    "campaign_gt_id",
    "topic_gt",
    "topic_name_gt",
    "group_gt",
    "record_role",
    "nhan",
    "label",
    "channel",
    "style",
    "bien_doi",
    "timestamp",
    "temporal_profile",
    "reporter_id",
    "sanitized_text",
    "ctfidf_text",
    "entity_injected",
    "extracted_phones_hmac",
    "extracted_accounts_hmac",
    "extracted_urls_hmac",
    "extracted_domains_hmac",
    "entity_count",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def strip_zero_width(text: str) -> str:
    if not text:
        return ""
    s = RE_ZERO_WIDTH.sub("", text)
    return "".join(ch for ch in s if unicodedata.category(ch) != "Cf")


def hmac_hash(entity_type: str, canonical_value: str) -> str:
    msg = f"{entity_type}:{canonical_value}".encode("utf-8")
    return hmac.new(BENCHMARK_HMAC_KEY, msg, hashlib.sha256).hexdigest()


def normalize_vn_phone(raw_phone: str) -> str:
    digits = re.sub(r"\D", "", raw_phone)
    if digits.startswith("84") and len(digits) == 11:
        digits = "0" + digits[2:]
    return digits


def clean_and_normalize_url(raw_url: str) -> Tuple[str, str]:
    """
    Strip trailing punctuation and normalize URL + domain.
    Returns (normalized_url, normalized_domain).
    """
    cleaned = raw_url.strip()
    while cleaned and cleaned[-1] in TRAILING_URL_PUNCT:
        cleaned = cleaned[:-1]
    if not cleaned:
        return "", ""

    # Prepend scheme for parsing if missing
    has_scheme = bool(re.match(r"^https?://", cleaned, re.IGNORECASE))
    parse_target = cleaned if has_scheme else f"https://{cleaned}"
    parsed = urlparse(parse_target)

    host = (parsed.hostname or "").lower().strip(".")
    if not host or "." not in host:
        return "", ""

    domain = host[4:] if host.startswith("www.") else host
    path = parsed.path or ""
    if path == "/":
        path = ""
    query = f"?{parsed.query}" if parsed.query else ""
    norm_url = f"{domain}{path}{query}"
    return norm_url, domain


def extract_entities_from_raw(text_raw: str) -> Dict[str, Set[str]]:
    """
    Extract canonical entities from `text_raw` (after stripping zero-width chars
    for reliable matching) and return HMAC-SHA256 sets.
    """
    clean_raw = strip_zero_width(text_raw or "")

    phones_norm: Set[str] = set()
    for m in RE_VN_PHONE.findall(clean_raw):
        phones_norm.add(normalize_vn_phone(m))
    for m in RE_FORMATTED_VN_PHONE.findall(clean_raw):
        phones_norm.add(normalize_vn_phone(m))

    accounts_norm: Set[str] = set()
    for m in RE_LONG_DIGITS.findall(clean_raw):
        if RE_HOTLINE.fullmatch(m):
            continue
        if normalize_vn_phone(m) in phones_norm:
            continue
        accounts_norm.add(m)

    urls_norm: Set[str] = set()
    domains_norm: Set[str] = set()
    raw_urls = RE_URL.findall(clean_raw)
    for ru in raw_urls:
        norm_url, domain = clean_and_normalize_url(ru)
        if norm_url and domain:
            assert norm_url[-1] not in TRAILING_URL_PUNCT, (
                f"Trailing punctuation survived URL cleaning: {norm_url}"
            )
            urls_norm.add(norm_url)
            domains_norm.add(domain)

    return {
        "phones": {hmac_hash("phone", p) for p in phones_norm},
        "accounts": {hmac_hash("account", a) for a in accounts_norm},
        "urls": {hmac_hash("url", u) for u in urls_norm},
        "domains": {hmac_hash("domain", d) for d in domains_norm},
    }


def sanitize_text_strict(text_raw: str) -> str:
    """
    Apply `ml.features.sanitize_pii()` plus catch formatted VN phones
    (e.g., 0912.345.678 / 0912-345-678 / 0912 345 678) so 0 raw PII leaks.
    """
    t = sanitize_pii(text_raw)
    t = RE_FORMATTED_VN_PHONE.sub("[PHONE]", t)
    return t


def build_ctfidf_text(sanitized_text: str) -> str:
    """
    Produce normalized text for c-TF-IDF keyword extraction:
    - remove zero-width/invisible chars
    - remove PII placeholder tags ([PHONE], [NUMBER], [EMAIL])
    - strip Vietnamese diacritics
    - lowercase and collapse whitespace
    """
    t = strip_zero_width(sanitized_text)
    t = RE_PII_TAGS.sub(" ", t)
    t = strip_vietnamese_diacritics(t).lower()
    t = re.sub(r"\s+", " ", t).strip()
    return t


def stratified_sample(
    rows: List[Dict[str, str]],
    n_target: int,
    group_key: str,
    rng: random.Random,
) -> List[Dict[str, str]]:
    """Deterministic round-robin stratified sampling across `group_key`."""
    buckets: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        buckets[r.get(group_key, "") or "_unknown"].append(r)

    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])
    rng.shuffle(keys)

    selected: List[Dict[str, str]] = []
    idx_map = {k: 0 for k in keys}
    while len(selected) < n_target:
        progressed = False
        for k in keys:
            if len(selected) >= n_target:
                break
            if idx_map[k] < len(buckets[k]):
                selected.append(buckets[k][idx_map[k]])
                idx_map[k] += 1
                progressed = True
        if not progressed:
            break
    return selected


def sample_timestamp(profile: str, rng: random.Random) -> datetime:
    """Generate a deterministic UTC timestamp within the 14-day window."""
    if profile == "burst_48h":
        # Concentrated in the last 48h (70% in last 24h, 30% in 24-48h ago)
        if rng.random() < 0.70:
            offset_sec = rng.uniform(0, 24 * 3600)
        else:
            offset_sec = rng.uniform(24 * 3600, 48 * 3600)
        return REF_END_UTC - timedelta(seconds=offset_sec)

    if profile == "steady_14d":
        offset_sec = rng.uniform(0, WINDOW_DAYS * 24 * 3600)
        return REF_END_UTC - timedelta(seconds=offset_sec)

    if profile == "decaying_old":
        # Concentrated 8 to 14 days ago (decayed / old campaign)
        offset_sec = rng.uniform(8 * 24 * 3600, WINDOW_DAYS * 24 * 3600)
        return REF_END_UTC - timedelta(seconds=offset_sec)

    # noise_uniform_14d
    offset_sec = rng.uniform(0, WINDOW_DAYS * 24 * 3600)
    return REF_END_UTC - timedelta(seconds=offset_sec)


def choose_injection_count(n_rows: int, rng: random.Random) -> int:
    """
    Pick an integer count inside [0.30 * n_rows, 0.50 * n_rows] when possible,
    ensuring at least 2 reports share the entity if n_rows >= 4.
    """
    lo = math.ceil(n_rows * INJECT_MIN_FRAC)
    hi = math.floor(n_rows * INJECT_MAX_FRAC)
    if lo <= hi:
        k = rng.randint(lo, hi)
        if n_rows >= 4 and k < 2:
            k = min(2, hi)
        return k
    # Fallback for tiny campaigns (e.g. n_rows < 4)
    return min(n_rows, max(1, round(n_rows * 0.40)))


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    rng = random.Random(SEED)

    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Missing raw input file: {RAW_CSV}")

    with RAW_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        all_rows = list(reader)

    print(f"[INFO] Loaded {len(all_rows):,} rows from {RAW_CSV.relative_to(ROOT)}")

    scam_rows: List[Dict[str, str]] = []
    hop_le_rows: List[Dict[str, str]] = []
    nghi_ngo_rows: List[Dict[str, str]] = []

    for r in all_rows:
        nhan = (r.get("nhan") or "").strip()
        lbl = (r.get("label") or "").strip()
        if nhan == "lua_dao" and lbl in ("1", "1.0"):
            scam_rows.append(r)
        elif nhan == "hop_le" and lbl in ("0", "0.0"):
            hop_le_rows.append(r)
        elif nhan == "nghi_ngo" and lbl == "":
            nghi_ngo_rows.append(r)
        else:
            raise ValueError(f"Unexpected (nhan={nhan!r}, label={lbl!r}) at id={r.get('id')}")

    assert len(scam_rows) == 2936, f"Expected 2936 lua_dao rows, got {len(scam_rows)}"
    assert len(hop_le_rows) == 2048, f"Expected 2048 hop_le rows, got {len(hop_le_rows)}"
    assert len(nghi_ngo_rows) == 902, f"Expected 902 nghi_ngo rows, got {len(nghi_ngo_rows)}"

    # Step 1: Group scam rows by template_id and sample noise slices
    campaigns: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in scam_rows:
        tid = (r.get("template_id") or "").strip()
        assert tid, f"Empty template_id for lua_dao row id={r.get('id')}"
        campaigns[tid].append(r)

    campaign_ids = sorted(campaigns.keys())
    assert len(campaign_ids) == 156, f"Expected 156 campaigns, got {len(campaign_ids)}"

    noise_hop_le = stratified_sample(hop_le_rows, NOISE_HOP_LE_COUNT, "chu_de", rng)
    noise_nghi_ngo = stratified_sample(nghi_ngo_rows, NOISE_NGHI_NGO_COUNT, "chu_de", rng)
    assert len(noise_hop_le) == NOISE_HOP_LE_COUNT
    assert len(noise_nghi_ngo) == NOISE_NGHI_NGO_COUNT

    # Step 2: Assign balanced temporal profiles across 156 campaigns
    shuffled_cids = list(campaign_ids)
    rng.shuffle(shuffled_cids)
    profiles = ["burst_48h", "steady_14d", "decaying_old"]
    campaign_profile: Dict[str, str] = {}
    profile_buckets: Dict[str, List[str]] = defaultdict(list)
    for idx, cid in enumerate(shuffled_cids):
        prof = profiles[idx % 3]
        campaign_profile[cid] = prof
        profile_buckets[prof].append(cid)

    # Step 3: Select ~70% of campaigns with >=5 rows (stratified by temporal profile) for shared entity injection
    injected_campaigns: Set[str] = set()
    for prof in profiles:
        eligible = [c for c in profile_buckets[prof] if len(campaigns[c]) >= 5]
        n_inject = round(len(eligible) * INJECT_CAMPAIGN_RATIO)
        injected_campaigns.update(eligible[:n_inject])

    # Pre-assign which row indices inside each injected campaign get shared entities
    injected_row_ids: Dict[str, Tuple[str, Set[str]]] = {}  # report_id -> (etype, {campaign_id})
    campaign_shared_entities: Dict[str, Dict[str, List[str]]] = {}
    injection_rates: List[Tuple[str, int, int, float]] = []

    entity_type_pool = ["url_domain", "phone", "account"]
    for idx, cid in enumerate(sorted(injected_campaigns)):
        c_rows = campaigns[cid]
        k = choose_injection_count(len(c_rows), rng)
        chosen_rows = rng.sample(c_rows, k)
        etype = entity_type_pool[idx % len(entity_type_pool)]

        shared_map: Dict[str, List[str]] = {
            "phones": [],
            "accounts": [],
            "urls": [],
            "domains": [],
        }
        if etype == "phone":
            shared_map["phones"].append(hmac_hash("phone", f"sim_shared_phone_{cid}"))
        elif etype == "account":
            shared_map["accounts"].append(hmac_hash("account", f"sim_shared_account_{cid}"))
        else:
            # Shared domain + shared URL (so both URL-level and domain-level matching work)
            shared_map["domains"].append(hmac_hash("domain", f"sim-shared-{cid}.vn"))
            shared_map["urls"].append(hmac_hash("url", f"sim-shared-{cid}.vn/xac-thuc"))

        campaign_shared_entities[cid] = shared_map
        for cr in chosen_rows:
            injected_row_ids[cr["id"]] = (etype, {cid})

        injection_rates.append((cid, k, len(c_rows), k / len(c_rows)))

    # Step 4: Process all selected rows
    output_rows: List[Dict[str, str]] = []
    reporter_counter = 0

    def next_reporter_id() -> str:
        nonlocal reporter_counter
        reporter_counter += 1
        return f"rep_{reporter_counter:05d}"

    # 4a. Scam campaign rows
    for cid in campaign_ids:
        c_rows = campaigns[cid]
        prof = campaign_profile[cid]
        campaign_reporters: List[str] = []

        for r in c_rows:
            rid = r["id"].strip()
            text_raw = r.get("text_raw") or ""
            sanitized = sanitize_text_strict(text_raw)
            ctfidf = build_ctfidf_text(sanitized)
            ents = extract_entities_from_raw(text_raw)

            is_injected = 0
            if rid in injected_row_ids:
                is_injected = 1
                shared = campaign_shared_entities[cid]
                for key in ("phones", "accounts", "urls", "domains"):
                    ents[key].update(shared[key])

            if campaign_reporters and rng.random() < REPEAT_REPORTER_PROB:
                rep_id = rng.choice(campaign_reporters)
            else:
                rep_id = next_reporter_id()
                campaign_reporters.append(rep_id)

            ts = sample_timestamp(prof, rng)
            entity_count = (
                len(ents["phones"])
                + len(ents["accounts"])
                + len(ents["urls"])
                + len(ents["domains"])
            )

            output_rows.append(
                {
                    "report_id": rid,
                    "campaign_gt_id": cid,
                    "topic_gt": (r.get("chu_de") or "").strip(),
                    "topic_name_gt": (r.get("ten_chu_de") or "").strip(),
                    "group_gt": (r.get("nhom_chu_de") or "").strip(),
                    "record_role": "campaign_scam",
                    "nhan": "lua_dao",
                    "label": "1",
                    "channel": (r.get("kenh") or "").strip(),
                    "style": (r.get("style") or "").strip(),
                    "bien_doi": (r.get("bien_doi") or "").strip(),
                    "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "temporal_profile": prof,
                    "reporter_id": rep_id,
                    "sanitized_text": sanitized,
                    "ctfidf_text": ctfidf,
                    "entity_injected": str(is_injected),
                    "extracted_phones_hmac": "|".join(sorted(ents["phones"])),
                    "extracted_accounts_hmac": "|".join(sorted(ents["accounts"])),
                    "extracted_urls_hmac": "|".join(sorted(ents["urls"])),
                    "extracted_domains_hmac": "|".join(sorted(ents["domains"])),
                    "entity_count": str(entity_count),
                }
            )

    # 4b. Noise rows (hop_le + nghi_ngo)
    for role_name, lbl_val, batch in (
        ("noise_hop_le", "0", noise_hop_le),
        ("noise_nghi_ngo", "", noise_nghi_ngo),
    ):
        for r in batch:
            rid = r["id"].strip()
            text_raw = r.get("text_raw") or ""
            sanitized = sanitize_text_strict(text_raw)
            ctfidf = build_ctfidf_text(sanitized)
            ents = extract_entities_from_raw(text_raw)
            ts = sample_timestamp("noise_uniform_14d", rng)
            rep_id = next_reporter_id()
            entity_count = (
                len(ents["phones"])
                + len(ents["accounts"])
                + len(ents["urls"])
                + len(ents["domains"])
            )

            output_rows.append(
                {
                    "report_id": rid,
                    "campaign_gt_id": "",
                    "topic_gt": (r.get("chu_de") or "").strip(),
                    "topic_name_gt": (r.get("ten_chu_de") or "").strip(),
                    "group_gt": (r.get("nhom_chu_de") or "").strip(),
                    "record_role": role_name,
                    "nhan": (r.get("nhan") or "").strip(),
                    "label": lbl_val,
                    "channel": (r.get("kenh") or "").strip(),
                    "style": (r.get("style") or "").strip(),
                    "bien_doi": (r.get("bien_doi") or "").strip(),
                    "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "temporal_profile": "noise_uniform_14d",
                    "reporter_id": rep_id,
                    "sanitized_text": sanitized,
                    "ctfidf_text": ctfidf,
                    "entity_injected": "0",
                    "extracted_phones_hmac": "|".join(sorted(ents["phones"])),
                    "extracted_accounts_hmac": "|".join(sorted(ents["accounts"])),
                    "extracted_urls_hmac": "|".join(sorted(ents["urls"])),
                    "extracted_domains_hmac": "|".join(sorted(ents["domains"])),
                    "entity_count": str(entity_count),
                }
            )

    # Sort chronologically by timestamp (tie-break by report_id for full determinism)
    output_rows.sort(key=lambda x: (x["timestamp"], x["report_id"]))

    # -----------------------------------------------------------------------
    # Step 5: Strict Hygiene & Integrity Assertions
    # -----------------------------------------------------------------------
    assert len(output_rows) == 2936 + NOISE_HOP_LE_COUNT + NOISE_NGHI_NGO_COUNT
    assert len({r["report_id"] for r in output_rows}) == len(output_rows), "Duplicate report_id!"

    pii_leaks = 0
    link_tag_hits = 0
    zero_width_ctfidf = 0
    scam_shared_hmacs: Set[str] = set()
    noise_hmacs: Set[str] = set()

    for cid, shared in campaign_shared_entities.items():
        for vals in shared.values():
            scam_shared_hmacs.update(vals)

    for r in output_rows:
        st = r["sanitized_text"]
        ct = r["ctfidf_text"]
        assert st, f"Empty sanitized_text for {r['report_id']}"
        assert ct, f"Empty ctfidf_text for {r['report_id']}"

        if "[LINK]" in st:
            link_tag_hits += 1

        # Check PII leaks in sanitized_text
        if (
            RE_EMAIL.search(st)
            or RE_VN_PHONE.search(st)
            or RE_FORMATTED_VN_PHONE.search(st)
        ):
            pii_leaks += 1
        for m in RE_LONG_DIGITS.findall(st):
            if not RE_HOTLINE.fullmatch(m):
                pii_leaks += 1

        if RE_ZERO_WIDTH.search(ct):
            zero_width_ctfidf += 1

        if r["record_role"] == "campaign_scam":
            assert r["label"] == "1" and r["nhan"] == "lua_dao"
            assert r["campaign_gt_id"] != ""
        else:
            assert r["campaign_gt_id"] == ""
            assert r["entity_injected"] == "0"
            for col in (
                "extracted_phones_hmac",
                "extracted_accounts_hmac",
                "extracted_urls_hmac",
                "extracted_domains_hmac",
            ):
                if r[col]:
                    noise_hmacs.update(r[col].split("|"))

    assert pii_leaks == 0, f"Detected {pii_leaks} raw PII leaks in sanitized_text!"
    assert link_tag_hits == 0, f"Detected {link_tag_hits} [LINK] artifacts in sanitized_text!"
    assert zero_width_ctfidf == 0, f"Detected {zero_width_ctfidf} zero-width chars in ctfidf_text!"
    assert len(scam_shared_hmacs & noise_hmacs) == 0, "Shared scam entity leaked into noise rows!"

    for cid, k, n, frac in injection_rates:
        if n >= 4:
            assert INJECT_MIN_FRAC - 1e-9 <= frac <= INJECT_MAX_FRAC + 1e-9, (
                f"Campaign {cid} injection rate {frac:.3f} ({k}/{n}) outside [0.30, 0.50]"
            )

    # Write output CSV
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)

    # -----------------------------------------------------------------------
    # Audit Summary
    # -----------------------------------------------------------------------
    role_counts = Counter(r["record_role"] for r in output_rows)
    profile_counts = Counter(r["temporal_profile"] for r in output_rows)
    camp_profile_counts = Counter(campaign_profile.values())
    injected_rows_total = sum(1 for r in output_rows if r["entity_injected"] == "1")
    rows_with_any_entity = sum(1 for r in output_rows if int(r["entity_count"]) > 0)
    scam_rows_with_entity = sum(
        1 for r in output_rows if r["record_role"] == "campaign_scam" and int(r["entity_count"]) > 0
    )

    # Count shared entity occurrences across scam reports
    entity_doc_freq: Counter = Counter()
    for r in output_rows:
        if r["record_role"] != "campaign_scam":
            continue
        row_ents: Set[str] = set()
        for col in (
            "extracted_phones_hmac",
            "extracted_accounts_hmac",
            "extracted_urls_hmac",
            "extracted_domains_hmac",
        ):
            if r[col]:
                row_ents.update(r[col].split("|"))
        for e in row_ents:
            entity_doc_freq[e] += 1

    multi_report_entities = sum(1 for _, c in entity_doc_freq.items() if c >= 2)
    avg_inj_frac = (
        sum(frac for _, _, _, frac in injection_rates) / len(injection_rates)
        if injection_rates
        else 0.0
    )

    print("\n=== SIMULATED CAMPAIGNS V8 AUDIT SUMMARY ===")
    print(f"Output file:              {OUT_CSV.relative_to(ROOT)}")
    print(f"Total rows:               {len(output_rows):,}")
    print(f"By record_role:           {dict(role_counts)}")
    print(f"Scam campaigns (GT):      {len(campaign_ids)} (injected: {len(injected_campaigns)}, semantic-only: {len(campaign_ids) - len(injected_campaigns)})")
    print(f"Campaigns by profile:     {dict(camp_profile_counts)}")
    print(f"Rows by profile:          {dict(profile_counts)}")
    print(f"Entity-injected rows:     {injected_rows_total:,} / 2,936 scam rows ({injected_rows_total/2936:.1%})")
    print(f"Avg inject rate/campaign: {avg_inj_frac:.1%} (range: {min(f for _,_,_,f in injection_rates):.1%} - {max(f for _,_,_,f in injection_rates):.1%})")
    print(f"Rows with >=1 entity:     {rows_with_any_entity:,} total ({scam_rows_with_entity:,} scam = {scam_rows_with_entity/2936:.1%})")
    print(f"Entities in >=2 reports:  {multi_report_entities:,}")
    print(f"Unique reporters:         {len({r['reporter_id'] for r in output_rows}):,} / {len(output_rows):,} rows")
    print(f"Timestamp range:          {output_rows[0]['timestamp']} -> {output_rows[-1]['timestamp']}")
    print(f"Hygiene assertions:       PASS (0 PII leaks, 0 [LINK], 0 zero-width in ctfidf, 0 noise entity leakage)")


if __name__ == "__main__":
    main()
