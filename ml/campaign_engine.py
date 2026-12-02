#!/usr/bin/env python3
"""
Scam Radar — Unsupervised Campaign Engine & Lightweight Hybrid Campaign Summarizer.

Implements DEC-010 (Unsupervised Campaign Clustering + Campaign Engine + Gemini
auto-naming/categorization/summarization) and DEC-005 (HMAC-SHA256 entity storage
and strict zero-PII enforcement before any external LLM call).

Core components:
  1. EntityExtractor: Extracts phones, bank accounts (9-16 digits, excluding
     1800/1900 hotlines), URLs (cleaning trailing punctuation), domains, and
     emails; normalizes & hashes via HMAC-SHA256; enforces zero raw PII for LLM.
  2. ActionExtractor: Accent-insensitive structured scam action/CTA extraction
     and Jaccard similarity `B(r_i, r_j)`.
  3. CampaignEngine: Multi-signal linkage score `S = w_E*E + w_C*C + w_B*B + w_T*T`,
     online Incremental Centroid/Graph Linking with reporter deduplication &
     90-day expiry, optional batch HDBSCAN re-clustering, and Priority Score (0-100).
  4. HybridCampaignSummarizer:
     - Tier 1 (instant, zero-cost): c-TF-IDF distinctive cluster phrases fallback.
     - Tier 2 (for clusters >= 5 independent reporters or burst): 5-8 diverse
       anonymized medoid reports + top c-TF-IDF keywords + anonymized metadata
       -> Google Gemini API structured JSON output.
  5. Evaluation utilities: Exact B-cubed P/R/F1, ARI, NMI, and False-Merge Rate.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

import numpy as np

# Ensure sibling import of `features.py` works regardless of CWD
_ML_DIR = os.path.dirname(os.path.abspath(__file__))
if _ML_DIR not in sys.path:
    sys.path.insert(0, _ML_DIR)

from features import (  # noqa: E402
    RE_EMAIL,
    RE_HOTLINE,
    RE_LONG_DIGITS,
    RE_URL,
    RE_VN_PHONE,
    sanitize_pii,
    strip_vietnamese_diacritics,
)

# ---------------------------------------------------------------------------
# 1. Privacy Guard & Entity Extraction (HMAC-SHA256, DEC-005)
# ---------------------------------------------------------------------------

# Catch formatted VN mobile numbers such as 090-000-0417, 090.000.0417, 090 000 0417
RE_VN_PHONE_FORMATTED = re.compile(
    r"(?<!\d)(?:\+?84|0)(?:3|5|7|8|9)(?:[\s.\-]?\d){8}(?!\d)"
)
# Catch space/dash-grouped bank account numbers (e.g., 1903 1234 5678 90)
RE_LONG_DIGITS_FORMATTED = re.compile(r"(?<!\d)(?:\d[\s.\-]?){9,16}(?!\d)")

_URL_TRAILING_PUNCT = ".,;:!?)]}\"'”’…>*"

# Benign/generic domains that should not force entity-level linking across unrelated scams
_GENERIC_DOMAINS: Set[str] = {
    "google.com",
    "facebook.com",
    "fb.com",
    "zalo.me",
    "t.me",
    "telegram.me",
    "youtube.com",
    "youtu.be",
    "tiktok.com",
    "bit.ly",
    "tinyurl.com",
    "shorturl.at",
    "bom.so",
    "page.link",
}


def sanitize_for_llm(text: str) -> str:
    """
    Apply `ml.features.sanitize_pii()` plus an extra pass for formatted VN phones
    (e.g. `090-000-041-7`) so zero raw PII can ever reach an external LLM API.
    """
    if not text:
        return ""
    t = sanitize_pii(text)
    t = RE_VN_PHONE_FORMATTED.sub("[PHONE]", t)

    def _mask_grouped_digits(m: re.Match) -> str:
        raw = m.group(0)
        digits = re.sub(r"\D", "", raw)
        if len(digits) < 9 or len(digits) > 16:
            return raw
        if RE_HOTLINE.fullmatch(digits):
            return raw
        return "[NUMBER]"

    t = RE_LONG_DIGITS_FORMATTED.sub(_mask_grouped_digits, t)
    return t


def find_raw_pii_leaks(text: str) -> List[str]:
    """Return a list of detected raw PII categories in `text` (empty == clean)."""
    if not text:
        return []
    leaks: List[str] = []
    if RE_EMAIL.search(text):
        leaks.append("raw_email")
    if RE_VN_PHONE.search(text) or RE_VN_PHONE_FORMATTED.search(text):
        leaks.append("raw_phone")
    for m in RE_LONG_DIGITS.finditer(text):
        val = m.group(0)
        if not RE_HOTLINE.fullmatch(val):
            leaks.append("raw_long_digits")
            break
    return leaks


def assert_no_raw_pii(text: str, context: str = "LLM payload") -> None:
    """Hard privacy guard (DEC-005): raise ValueError if raw PII is detected."""
    leaks = find_raw_pii_leaks(text)
    if leaks:
        raise ValueError(
            f"DEC-005 Privacy Violation: raw PII detected in {context}: {leaks}"
        )


def parse_hmac_field(val: Any) -> Set[str]:
    """Parse pipe/comma/semicolon-separated HMAC strings from CSV into a set."""
    if val is None:
        return set()
    if isinstance(val, (set, list, tuple)):
        return {str(x).strip() for x in val if str(x).strip()}
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return set()
    return {tok.strip() for tok in re.split(r"[|,;]", s) if tok.strip()}


@dataclass
class ExtractedEntities:
    phones: Set[str] = field(default_factory=set)
    accounts: Set[str] = field(default_factory=set)
    urls: Set[str] = field(default_factory=set)
    domains: Set[str] = field(default_factory=set)
    emails: Set[str] = field(default_factory=set)

    @property
    def strong_entities(self) -> Set[str]:
        """High-specificity entities: phone, bank account, full URL, email."""
        return self.phones | self.accounts | self.urls | self.emails

    @property
    def all_entities(self) -> Set[str]:
        return self.strong_entities | self.domains

    def is_empty(self) -> bool:
        return len(self.all_entities) == 0


class EntityExtractor:
    """
    Extracts and normalizes suspicious entities from raw text, then hashes them
    with HMAC-SHA256 so raw PII is never stored in the campaign graph.
    """

    def __init__(self, hmac_secret: Optional[str] = None) -> None:
        secret = hmac_secret or os.environ.get(
            "SCAM_RADAR_HMAC_KEY", "scam-radar-dev-hmac-key"
        )
        self._secret_bytes = secret.encode("utf-8")

    def hmac_hash(self, namespace: str, normalized_value: str) -> str:
        msg = f"{namespace}:{normalized_value}".encode("utf-8")
        return hmac.new(self._secret_bytes, msg, hashlib.sha256).hexdigest()

    @staticmethod
    def _normalize_phone(raw: str) -> str:
        digits = re.sub(r"\D", "", raw)
        if digits.startswith("84") and len(digits) == 11:
            digits = "0" + digits[2:]
        return digits

    @staticmethod
    def _clean_url_and_domain(raw_url: str) -> Tuple[str, str]:
        cleaned = raw_url.strip().rstrip(_URL_TRAILING_PUNCT)
        candidate = cleaned if re.match(r"^https?://", cleaned, re.I) else f"http://{cleaned}"
        parsed = urlparse(candidate)
        domain = (parsed.netloc or "").lower().strip()
        if domain.startswith("www."):
            domain = domain[4:]
        if ":" in domain:
            domain = domain.split(":", 1)[0]
        path = (parsed.path or "").rstrip("/")
        norm_url = f"{domain}{path}" if domain else cleaned.lower()
        return norm_url, domain

    def extract_hmac(self, raw_text: str) -> ExtractedEntities:
        """Extract all entities from raw text and return HMAC-SHA256 sets."""
        out = ExtractedEntities()
        if not raw_text:
            return out
        t = str(raw_text)

        # 1. Emails
        for em in RE_EMAIL.findall(t):
            out.emails.add(self.hmac_hash("email", em.strip().lower()))

        # 2. URLs & domains
        for u in RE_URL.findall(t):
            norm_url, domain = self._clean_url_and_domain(u)
            if norm_url:
                out.urls.add(self.hmac_hash("url", norm_url))
            if domain and domain not in _GENERIC_DOMAINS:
                out.domains.add(self.hmac_hash("domain", domain))

        # 3. Phones (both compact and formatted)
        phone_digits_seen: Set[str] = set()
        for m in RE_VN_PHONE_FORMATTED.finditer(t):
            norm_p = self._normalize_phone(m.group(0))
            if len(norm_p) == 10 and norm_p.startswith("0"):
                phone_digits_seen.add(norm_p)
                out.phones.add(self.hmac_hash("phone", norm_p))

        # 4. Bank accounts / 9-16 digit sequences (excluding hotlines & seen phones)
        for m in RE_LONG_DIGITS.finditer(t):
            val = m.group(0)
            if RE_HOTLINE.fullmatch(val):
                continue
            if val in phone_digits_seen:
                continue
            out.accounts.add(self.hmac_hash("account", val))

        return out

    @staticmethod
    def from_precomputed_row(row: Dict[str, Any]) -> ExtractedEntities:
        """Load precomputed HMAC entity columns from `simulated_campaigns_v8.csv`."""
        return ExtractedEntities(
            phones=parse_hmac_field(row.get("extracted_phones_hmac")),
            accounts=parse_hmac_field(row.get("extracted_accounts_hmac")),
            urls=parse_hmac_field(row.get("extracted_urls_hmac")),
            domains=parse_hmac_field(row.get("extracted_domains_hmac")),
            emails=parse_hmac_field(row.get("extracted_emails_hmac")),
        )


# ---------------------------------------------------------------------------
# 2. Action / CTA Extraction (`B`)
# ---------------------------------------------------------------------------

ACTION_LEXICON: Dict[str, Tuple[str, ...]] = {
    "click_link": (
        "http://",
        "https://",
        "www.",
        ".apk",
        ".xyz",
        ".top",
        ".click",
        ".site",
        ".online",
        ".cc",
        "truy cap",
        "bam vao",
        "nhan vao",
        "an vao",
        "vao link",
        "mo link",
        "duong link",
        "click",
        "dang nhap tai",
    ),
    "install_app": (
        ".apk",
        "tai app",
        "tai ung dung",
        "cai dat",
        "cap nhat ung dung",
        "ban moi",
        "vneid",
        "vssid",
        "dich vu cong",
        "download",
    ),
    "transfer_money": (
        "chuyen khoan",
        "chuyen tien",
        "nap tien",
        "dat coc",
        "chuyen coc",
        "dong phi",
        "phi ship",
        "phi mo khoa",
        "phi xu ly",
        "phi ho so",
        "phi giu suat",
        "so tai khoan",
        "stk",
        "thanh toan",
        "gui tien",
        "muon tam",
        "dong truoc",
        "chi phi",
    ),
    "share_otp_secret": (
        "otp",
        "mat khau",
        "ma pin",
        "ma xac nhan",
        "ma xac thuc",
        "doc ma",
        "gui ma",
        "nhap ma",
        "cung cap ma",
    ),
    "provide_identity": (
        "cccd",
        "cmnd",
        "can cuoc",
        "sinh trac hoc",
        "so bhxh",
        "ma so thue",
        "thong tin ca nhan",
        "giay to",
        "chup anh",
        "chup mat",
        "ngay sinh",
    ),
    "add_zalo_telegram": (
        "zalo",
        "telegram",
        "ket ban",
        "kb ",
        "nhan tin",
        "inbox",
        "ib ",
        "nhom kin",
        "vao nhom",
    ),
    "call_contact": (
        "goi ngay",
        "lien he ngay",
        "goi lai",
        "tong dai",
        "hotline",
        "[phone]",
        "so dien thoai",
        "alo ",
    ),
    "urgency_threat": (
        "khan cap",
        "khoa tai khoan",
        "tam khoa",
        "phong toa",
        "dinh chi",
        "cong an",
        "toa an",
        "vien kiem sat",
        "lenh bat",
        "khoi to",
        "phat nguoi",
        "trong 24h",
        "trong 24 gio",
        "het han",
        "ngay lap tuc",
        "cuong che",
        "vi pham",
    ),
    "lure_reward_job": (
        "trung thuong",
        "trung minigame",
        "nhan qua",
        "qua tang",
        "mien phi",
        "hoa hong",
        "cong tac vien",
        "ctv",
        "lam nhiem vu",
        "chot don",
        "viec nhe",
        "luong cao",
        "lai suat",
        "loi nhuan",
        "giai ngan",
        "vay nhanh",
        "hoan tien",
        "doi diem",
        "chiet khau",
    ),
}

HIGH_SEVERITY_ACTIONS: Set[str] = {
    "share_otp_secret",
    "transfer_money",
    "install_app",
    "urgency_threat",
    "provide_identity",
}


class ActionExtractor:
    """Extracts structured scam action tags from text (accent-insensitive)."""

    def __init__(self, lexicon: Optional[Dict[str, Tuple[str, ...]]] = None) -> None:
        self.lexicon = lexicon or ACTION_LEXICON

    def extract(self, text: str) -> Set[str]:
        if not text:
            return set()
        norm = " " + " ".join(strip_vietnamese_diacritics(str(text)).lower().split()) + " "
        actions: Set[str] = set()
        for action_name, phrases in self.lexicon.items():
            for p in phrases:
                if p in norm:
                    actions.add(action_name)
                    break
        if RE_URL.search(str(text)):
            actions.add("click_link")
        return actions

    @staticmethod
    def jaccard(a: Set[str], b: Set[str]) -> float:
        if not a and not b:
            return 0.0
        union = len(a | b)
        return (len(a & b) / union) if union > 0 else 0.0


# ---------------------------------------------------------------------------
# 3. Data Structures & Multi-Signal Linkage Formula
# ---------------------------------------------------------------------------

def parse_timestamp(ts: Any) -> datetime:
    if isinstance(ts, datetime):
        return ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
    s = str(ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


@dataclass
class ReportItem:
    report_id: str
    sanitized_text: str
    embedding: np.ndarray  # 1024-dim L2-normalized float32
    timestamp: datetime
    reporter_id: str
    entities: ExtractedEntities = field(default_factory=ExtractedEntities)
    actions: Set[str] = field(default_factory=set)
    ctfidf_text: str = ""
    channel: str = "unknown"
    risk_probability: float = 0.90  # default high when coming from verified scam feed
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CampaignEngineConfig:
    # Multi-signal linkage weights: S = w_E*E + w_C*C + w_B*B + w_T*T
    w_entity: float = 0.40
    w_semantic: float = 0.40
    w_action: float = 0.10
    w_temporal: float = 0.10

    # When neither report nor campaign shares an entity (E == 0), renormalize
    # (w_C, w_B, w_T) so entity-free / rotated-entity campaigns can still link.
    renormalize_when_no_entity: bool = True

    # Online incremental linking thresholds (tuned on Kaggle GPU benchmark, DEC-015)
    link_threshold: float = 0.74
    variant_threshold: float = 0.60  # y <= S < x spawns a child variant cluster
    entity_strong_override_min_semantic: float = 0.45  # strong entity match + moderate semantic
    domain_overlap_score: float = 0.75

    # Temporal dynamics
    temporal_tau_days: float = 7.0
    expiry_days: float = 90.0

    # Anti-spam, review promotion & summarization thresholds
    reporter_dedup_hours: float = 24.0
    min_reporters_for_review: int = 5  # 5 in prod (can set 3 for hackathon demo)
    min_reports_for_llm: int = 5
    burst_48h_threshold: int = 5


def compute_entity_similarity(
    e1: ExtractedEntities,
    e2: ExtractedEntities,
    domain_score: float = 0.75,
) -> float:
    """Return 1.0 on strong entity match (phone/account/url/email), `domain_score` on domain match, else 0.0."""
    if e1.is_empty() or e2.is_empty():
        return 0.0
    if e1.strong_entities & e2.strong_entities:
        return 1.0
    if e1.domains & e2.domains:
        return float(domain_score)
    return 0.0


def compute_temporal_similarity(
    t1: datetime,
    t2: datetime,
    tau_days: float = 7.0,
    expiry_days: float = 90.0,
) -> float:
    delta_days = abs((t1 - t2).total_seconds()) / 86400.0
    if delta_days > expiry_days:
        return 0.0
    return float(math.exp(-delta_days / max(tau_days, 1e-6)))


def compute_linkage_score(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    ent_a: ExtractedEntities,
    ent_b: ExtractedEntities,
    act_a: Set[str],
    act_b: Set[str],
    ts_a: datetime,
    ts_b: datetime,
    cfg: CampaignEngineConfig,
) -> Tuple[float, Dict[str, float]]:
    """
    Compute multi-signal linkage score `S` in [0, 1] and component breakdown.
    """
    e_sim = compute_entity_similarity(ent_a, ent_b, domain_score=cfg.domain_overlap_score)
    c_sim = float(np.clip(np.dot(emb_a, emb_b), 0.0, 1.0))
    b_sim = ActionExtractor.jaccard(act_a, act_b)
    t_sim = compute_temporal_similarity(
        ts_a, ts_b, tau_days=cfg.temporal_tau_days, expiry_days=cfg.expiry_days
    )

    if e_sim > 0.0 or not cfg.renormalize_when_no_entity:
        w_sum = cfg.w_entity + cfg.w_semantic + cfg.w_action + cfg.w_temporal
        score = (
            cfg.w_entity * e_sim
            + cfg.w_semantic * c_sim
            + cfg.w_action * b_sim
            + cfg.w_temporal * t_sim
        ) / max(w_sum, 1e-9)
    else:
        # Entity-free or rotated-entity pair: score cleanly on C, B, T
        w_cbt = cfg.w_semantic + cfg.w_action + cfg.w_temporal
        score = (
            cfg.w_semantic * c_sim
            + cfg.w_action * b_sim
            + cfg.w_temporal * t_sim
        ) / max(w_cbt, 1e-9)

    # Strong entity match with reasonable semantic alignment guarantees linking
    if e_sim >= 1.0 and c_sim >= cfg.entity_strong_override_min_semantic:
        score = max(score, cfg.link_threshold + 0.05)

    return float(np.clip(score, 0.0, 1.0)), {
        "E": round(e_sim, 4),
        "C": round(c_sim, 4),
        "B": round(b_sim, 4),
        "T": round(t_sim, 4),
    }


# ---------------------------------------------------------------------------
# 4. Campaign State, Priority Score (0-100), Online Linking & Batch HDBSCAN
# ---------------------------------------------------------------------------

@dataclass
class CampaignCluster:
    campaign_id: str
    centroid: np.ndarray  # L2-normalized float32
    report_ids: List[str] = field(default_factory=list)
    reports: List[ReportItem] = field(default_factory=list)
    entities: ExtractedEntities = field(default_factory=ExtractedEntities)
    action_counts: Counter = field(default_factory=Counter)
    channel_counts: Counter = field(default_factory=Counter)
    reporter_last_seen: Dict[str, datetime] = field(default_factory=dict)
    first_seen: Optional[datetime] = None
    last_seen: Optional[datetime] = None
    _emb_sum: Optional[np.ndarray] = None
    summary: Optional[Dict[str, Any]] = None
    # Lifecycle state machine (DEC-015): emerging | pending_review | verified | rejected
    status: str = "emerging"
    parent_campaign_id: Optional[str] = None
    is_variant: bool = False
    needs_llm_summary: bool = False
    needs_human_review: bool = False

    @property
    def unique_reporter_count(self) -> int:
        return len(self.reporter_last_seen)

    @property
    def report_count(self) -> int:
        return len(self.reports)

    @property
    def dominant_actions(self) -> Set[str]:
        if not self.action_counts:
            return set()
        min_hits = max(1, int(math.ceil(0.25 * len(self.reports))))
        return {k for k, v in self.action_counts.items() if v >= min_hits}

    def add_report(self, report: ReportItem, dedup_hours: float = 24.0) -> bool:
        """
        Add report to cluster. Returns False if duplicate spam from same reporter
        within `dedup_hours` (still attaches report_id? No — skips inflating stats).
        """
        prev_ts = self.reporter_last_seen.get(report.reporter_id)
        if prev_ts is not None:
            if abs((report.timestamp - prev_ts).total_seconds()) < dedup_hours * 3600.0:
                return False

        self.reports.append(report)
        self.report_ids.append(report.report_id)
        self.reporter_last_seen[report.reporter_id] = max(
            prev_ts, report.timestamp
        ) if prev_ts else report.timestamp

        if self.first_seen is None or report.timestamp < self.first_seen:
            self.first_seen = report.timestamp
        if self.last_seen is None or report.timestamp > self.last_seen:
            self.last_seen = report.timestamp

        # Running L2-normalized centroid
        if self._emb_sum is None:
            self._emb_sum = report.embedding.astype(np.float64).copy()
        else:
            self._emb_sum += report.embedding.astype(np.float64)
        norm = float(np.linalg.norm(self._emb_sum))
        self.centroid = (
            (self._emb_sum / max(norm, 1e-12)).astype(np.float32)
        )

        # Merge entities, actions, channels
        self.entities.phones |= report.entities.phones
        self.entities.accounts |= report.entities.accounts
        self.entities.urls |= report.entities.urls
        self.entities.domains |= report.entities.domains
        self.entities.emails |= report.entities.emails
        for act in report.actions:
            self.action_counts[act] += 1
        self.channel_counts[report.channel] += 1
        return True

    def count_reports_in_window(self, ref_time: datetime, hours: float) -> int:
        cutoff = ref_time - timedelta(hours=hours)
        return sum(1 for r in self.reports if cutoff <= r.timestamp <= ref_time)


def compute_priority_score(
    cluster: CampaignCluster,
    reference_time: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Compute interpretable Campaign Priority Score in [0, 100]:
      - volume_score   (0..30): log-scaled independent reporters
      - burst_score    (0..30): 48h burst ratio + recency decay
      - severity_score (0..25): mean risk probability + high-severity actions
      - spread_score   (0..15): multi-channel & multi-entity footprint
    """
    ref = reference_time or cluster.last_seen or datetime.now(timezone.utc)
    n_rep = cluster.unique_reporter_count
    n_48h = cluster.count_reports_in_window(ref, hours=48.0)
    n_14d = max(cluster.count_reports_in_window(ref, hours=14.0 * 24.0), 1)

    # 1. Volume (0..30), saturating smoothly around ~35 independent reporters
    volume_score = 30.0 * min(1.0, math.log1p(n_rep) / math.log1p(35.0))

    # 2. Burst / Growth & Recency (0..30)
    age_days = max(0.0, (ref - (cluster.last_seen or ref)).total_seconds() / 86400.0)
    recency_factor = math.exp(-age_days / 5.0)  # decays smoothly if inactive
    burst_ratio = n_48h / n_14d  # 1.0 if all reports occurred in last 48h
    burst_volume_boost = min(1.0, math.log1p(n_48h) / math.log1p(10.0))
    burst_score = 30.0 * recency_factor * (0.60 * burst_ratio + 0.40 * burst_volume_boost)

    # 3. Severity (0..25)
    mean_risk = (
        float(np.mean([r.risk_probability for r in cluster.reports]))
        if cluster.reports
        else 0.0
    )
    high_sev_hits = len(cluster.dominant_actions & HIGH_SEVERITY_ACTIONS)
    action_sev = min(1.0, high_sev_hits / 2.0)
    severity_score = 25.0 * (0.70 * mean_risk + 0.30 * action_sev)

    # 4. Spread (0..15): distinct channels + distinct suspicious entities
    n_channels = len([c for c in cluster.channel_counts if c and c != "unknown"])
    n_entities = len(cluster.entities.all_entities)
    channel_part = min(1.0, n_channels / 4.0)
    entity_part = min(1.0, math.log1p(n_entities) / math.log1p(8.0))
    spread_score = 15.0 * (0.50 * channel_part + 0.50 * entity_part)

    total = float(np.clip(volume_score + burst_score + severity_score + spread_score, 0.0, 100.0))
    return {
        "priority_score": round(total, 1),
        "components": {
            "volume": round(volume_score, 1),
            "burst": round(burst_score, 1),
            "severity": round(severity_score, 1),
            "spread": round(spread_score, 1),
        },
        "unique_reporters": n_rep,
        "reports_48h": n_48h,
        "reports_14d": n_14d,
        "recency_days": round(age_days, 2),
    }


class CampaignEngine:
    """
    Online Incremental Campaign Engine + Optional Batch HDBSCAN Re-clustering.
    """

    def __init__(self, config: Optional[CampaignEngineConfig] = None) -> None:
        self.cfg = config or CampaignEngineConfig()
        self.campaigns: Dict[str, CampaignCluster] = {}
        self._entity_index: Dict[str, Set[str]] = defaultdict(set)
        self._next_id = 1

    def _new_campaign_id(self) -> str:
        cid = f"CAMP-{self._next_id:04d}"
        self._next_id += 1
        return cid

    def _index_entities(self, cid: str, entities: ExtractedEntities) -> None:
        for h in entities.all_entities:
            self._entity_index[h].add(cid)

    def mark_campaign_verified(self, campaign_id: str) -> None:
        """Promote a campaign to `verified` after Fraud Ops human approval."""
        camp = self.campaigns[campaign_id]
        camp.status = "verified"
        camp.needs_human_review = False

    def mark_campaign_rejected(self, campaign_id: str) -> None:
        """Mark a campaign as `rejected` (dismissed by Fraud Ops)."""
        camp = self.campaigns[campaign_id]
        camp.status = "rejected"
        camp.needs_human_review = False

    def ingest_report_detailed(self, report: ReportItem) -> Dict[str, Any]:
        """
        4-Branch Online Lifecycle Engine (DEC-015):
          1. S >= link_threshold (0.74) vs `verified`:
             Silently absorb into verified campaign (updates stats, Priority Score,
             HMAC entities; does NOT re-queue for human review or LLM).
          2. S >= link_threshold (0.74) vs `pending_review` / `emerging`:
             Merge report; promote `emerging` -> `pending_review` & flag
             `needs_llm_summary=True` once `unique_reporters >= min_reporters_for_review`.
          3. variant_threshold (0.60) <= S < link_threshold (0.74) vs `verified` / `pending_review`:
             Create child Variant cluster (`is_variant=True`, `parent_campaign_id=best_cid`)
             starting in `emerging` (c-TF-IDF fallback; no LLM/review until threshold).
          4. S < variant_threshold (0.60):
             Create new `emerging` cluster (c-TF-IDF fallback; no LLM/review until threshold).
        """
        best_cid: Optional[str] = None
        best_score = -1.0
        best_parts: Dict[str, float] = {"E": 0.0, "C": 0.0, "B": 0.0, "T": 0.0}

        for cid, camp in self.campaigns.items():
            if camp.status == "rejected":
                continue
            # Enforce 90-day expiry window
            if camp.last_seen is not None:
                delta_days = abs((report.timestamp - camp.last_seen).total_seconds()) / 86400.0
                if delta_days > self.cfg.expiry_days:
                    continue

            score, parts = compute_linkage_score(
                emb_a=report.embedding,
                emb_b=camp.centroid,
                ent_a=report.entities,
                ent_b=camp.entities,
                act_a=report.actions,
                act_b=camp.dominant_actions,
                ts_a=report.timestamp,
                ts_b=camp.last_seen or report.timestamp,
                cfg=self.cfg,
            )
            if score > best_score:
                best_score = score
                best_cid = cid
                best_parts = parts

        # Branch 1 & 2: Strong match (S >= link_threshold)
        if best_cid is not None and best_score >= self.cfg.link_threshold:
            camp = self.campaigns[best_cid]
            added = camp.add_report(report, dedup_hours=self.cfg.reporter_dedup_hours)
            self._index_entities(best_cid, report.entities)

            if camp.status == "verified":
                return {
                    "campaign_id": best_cid,
                    "action_taken": "merged_verified",
                    "score": round(best_score, 4),
                    "score_breakdown": best_parts,
                    "created_new": False,
                    "deduplicated": not added,
                    "status": camp.status,
                    "parent_campaign_id": camp.parent_campaign_id,
                    "needs_llm_summary": False,
                    "needs_human_review": False,
                }

            # Pending or Emerging
            promoted = False
            if (
                camp.status == "emerging"
                and camp.unique_reporter_count >= self.cfg.min_reporters_for_review
            ):
                camp.status = "pending_review"
                camp.needs_human_review = True
                if not camp.summary or camp.summary.get("source") == "ctfidf_fallback":
                    camp.needs_llm_summary = True
                promoted = True

            return {
                "campaign_id": best_cid,
                "action_taken": "promoted_to_pending" if promoted else f"merged_{camp.status}",
                "score": round(best_score, 4),
                "score_breakdown": best_parts,
                "created_new": False,
                "deduplicated": not added,
                "status": camp.status,
                "parent_campaign_id": camp.parent_campaign_id,
                "needs_llm_summary": camp.needs_llm_summary,
                "needs_human_review": camp.needs_human_review,
            }

        # Branch 3: Variant match (variant_threshold <= S < link_threshold vs verified/pending)
        parent_cid: Optional[str] = None
        is_variant = False
        if (
            best_cid is not None
            and best_score >= self.cfg.variant_threshold
            and self.campaigns[best_cid].status in ("verified", "pending_review")
        ):
            parent_cid = best_cid
            is_variant = True

        # Branch 3 (Variant) or Branch 4 (New Emerging)
        new_cid = self._new_campaign_id()
        camp = CampaignCluster(
            campaign_id=new_cid,
            centroid=report.embedding.copy(),
            status="emerging",
            parent_campaign_id=parent_cid,
            is_variant=is_variant,
            needs_llm_summary=False,
            needs_human_review=False,
        )
        camp.add_report(report, dedup_hours=self.cfg.reporter_dedup_hours)
        self.campaigns[new_cid] = camp
        self._index_entities(new_cid, report.entities)

        return {
            "campaign_id": new_cid,
            "action_taken": "created_variant" if is_variant else "created_emerging",
            "score": round(best_score, 4) if is_variant else 1.0,
            "score_breakdown": best_parts if is_variant else {"E": 0.0, "C": 1.0, "B": 1.0, "T": 1.0},
            "created_new": True,
            "deduplicated": False,
            "status": camp.status,
            "parent_campaign_id": parent_cid,
            "needs_llm_summary": False,
            "needs_human_review": False,
        }

    def ingest_report(self, report: ReportItem) -> Tuple[str, float, Dict[str, float], bool]:
        """
        Backward-compatible wrapper around `ingest_report_detailed()`.
        Returns: (campaign_id, best_score, score_breakdown, created_new)
        """
        res = self.ingest_report_detailed(report)
        return (
            res["campaign_id"],
            float(res["score"]),
            res["score_breakdown"],
            bool(res["created_new"]),
        )

    def ingest_batch(self, reports: Sequence[ReportItem]) -> List[str]:
        """Ingest a chronologically sorted batch of reports; return assigned campaign IDs."""
        assigned: List[str] = []
        for r in reports:
            cid, _, _, _ = self.ingest_report(r)
            assigned.append(cid)
        return assigned

    def get_ranked_campaigns(
        self,
        reference_time: Optional[datetime] = None,
        min_reporters: int = 1,
    ) -> List[Tuple[CampaignCluster, Dict[str, Any]]]:
        """Return active campaigns sorted descending by Priority Score."""
        ranked: List[Tuple[CampaignCluster, Dict[str, Any]]] = []
        for camp in self.campaigns.values():
            if camp.unique_reporter_count < min_reporters:
                continue
            p_info = compute_priority_score(camp, reference_time=reference_time)
            ranked.append((camp, p_info))
        ranked.sort(key=lambda x: x[1]["priority_score"], reverse=True)
        return ranked

    @staticmethod
    def build_hybrid_distance_matrix(
        reports: Sequence[ReportItem],
        cfg: CampaignEngineConfig,
    ) -> np.ndarray:
        """
        Compute symmetric N x N distance matrix `D = 1 - S` for batch HDBSCAN.
        Vectorized on embeddings (`C`) and timestamps (`T`) for speed.
        """
        n = len(reports)
        if n == 0:
            return np.zeros((0, 0), dtype=np.float64)

        # 1. Semantic cosine matrix (N x N)
        embs = np.vstack([r.embedding for r in reports]).astype(np.float32)
        c_mat = np.clip(embs @ embs.T, 0.0, 1.0).astype(np.float64)

        # 2. Temporal decay matrix (N x N)
        ts_sec = np.array([r.timestamp.timestamp() for r in reports], dtype=np.float64)
        delta_days = np.abs(ts_sec[:, None] - ts_sec[None, :]) / 86400.0
        t_mat = np.where(
            delta_days <= cfg.expiry_days,
            np.exp(-delta_days / max(cfg.temporal_tau_days, 1e-6)),
            0.0,
        )

        # 3. Action Jaccard matrix (N x N)
        all_actions = sorted({a for r in reports for a in r.actions})
        if all_actions:
            act_idx = {a: i for i, a in enumerate(all_actions)}
            act_bin = np.zeros((n, len(all_actions)), dtype=np.float32)
            for i, r in enumerate(reports):
                for a in r.actions:
                    act_bin[i, act_idx[a]] = 1.0
            inter = act_bin @ act_bin.T
            counts = act_bin.sum(axis=1)
            union = counts[:, None] + counts[None, :] - inter
            b_mat = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float64)
        else:
            b_mat = np.zeros((n, n), dtype=np.float64)

        # 4. Entity similarity matrix (N x N) via inverted index (sparse & fast)
        e_mat = np.zeros((n, n), dtype=np.float64)
        strong_inv: Dict[str, List[int]] = defaultdict(list)
        dom_inv: Dict[str, List[int]] = defaultdict(list)
        for i, r in enumerate(reports):
            for h in r.entities.strong_entities:
                strong_inv[h].append(i)
            for h in r.entities.domains:
                dom_inv[h].append(i)
        for idxs in dom_inv.values():
            if len(idxs) > 1:
                ix = np.array(idxs)
                e_mat[np.ix_(ix, ix)] = np.maximum(e_mat[np.ix_(ix, ix)], cfg.domain_overlap_score)
        for idxs in strong_inv.values():
            if len(idxs) > 1:
                ix = np.array(idxs)
                e_mat[np.ix_(ix, ix)] = 1.0
        np.fill_diagonal(e_mat, 1.0)

        # 5. Combine S
        w_sum = cfg.w_entity + cfg.w_semantic + cfg.w_action + cfg.w_temporal
        w_cbt = cfg.w_semantic + cfg.w_action + cfg.w_temporal
        s_full = (
            cfg.w_entity * e_mat
            + cfg.w_semantic * c_mat
            + cfg.w_action * b_mat
            + cfg.w_temporal * t_mat
        ) / max(w_sum, 1e-9)

        if cfg.renormalize_when_no_entity:
            s_no_e = (
                cfg.w_semantic * c_mat
                + cfg.w_action * b_mat
                + cfg.w_temporal * t_mat
            ) / max(w_cbt, 1e-9)
            s_mat = np.where(e_mat > 0.0, s_full, s_no_e)
        else:
            s_mat = s_full

        # Apply strong-entity boost
        strong_mask = (e_mat >= 1.0) & (c_mat >= cfg.entity_strong_override_min_semantic)
        s_mat = np.where(strong_mask, np.maximum(s_mat, cfg.link_threshold + 0.05), s_mat)

        dist = np.clip(1.0 - s_mat, 0.0, 1.0)
        np.fill_diagonal(dist, 0.0)
        return dist

    @staticmethod
    def cluster_hdbscan(
        reports: Sequence[ReportItem],
        cfg: CampaignEngineConfig,
        min_cluster_size: int = 5,
        min_samples: int = 3,
        cluster_selection_epsilon: float = 0.22,
    ) -> np.ndarray:
        """Run batch HDBSCAN on the hybrid precomputed distance matrix."""
        dist = CampaignEngine.build_hybrid_distance_matrix(reports, cfg)
        try:
            import hdbscan  # type: ignore

            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                metric="precomputed",
                cluster_selection_epsilon=cluster_selection_epsilon,
            )
            return clusterer.fit_predict(dist)
        except ImportError:
            from sklearn.cluster import HDBSCAN  # type: ignore

            clusterer = HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                metric="precomputed",
                cluster_selection_epsilon=cluster_selection_epsilon,
            )
            return clusterer.fit_predict(dist)


# ---------------------------------------------------------------------------
# 5. Lightweight Hybrid Campaign Naming & Summarization (c-TF-IDF + Gemini)
# ---------------------------------------------------------------------------

VI_STOPWORDS: Set[str] = {
    "anh", "ban", "bao", "bi", "boi", "cac", "cai", "can", "cho", "chu", "chua",
    "co", "con", "cua", "cung", "da", "dang", "day", "de", "den", "di", "do",
    "duoc", "em", "giao", "gi", "giup", "hay", "het", "hoac", "khi", "khong",
    "la", "lai", "lam", "len", "luc", "ma", "minh", "moi", "mot", "muon", "nay",
    "neu", "ngay", "nguoi", "nha", "nhe", "nhieu", "nhung", "noi", "o", "ong",
    "phai", "qua", "quy", "ra", "rat", "roi", "sau", "se", "so", "tai", "tao",
    "theo", "thi", "thong", "thoi", "thu", "tien", "toi", "tra", "tren", "trong",
    "truoc", "tu", "va", "vao", "vay", "ve", "vi", "viec", "voi", "vua", "xin",
    "phone", "number", "email", "link", "http", "https", "www", "com", "vn",
    "ko", "dc", "duoc", "k", "vs", "bn", "mk", "nt", "ad", "chi", "bac", "chau",
    "oi", "khach", "hang", "ben", "nhan", "dong", "lan", "cao",
}

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def normalize_for_ctfidf(text: str) -> str:
    """Normalize text for c-TF-IDF: diacritic-fold, lowercase, strip PII tags & URLs."""
    t = strip_vietnamese_diacritics(str(text or "")).lower()
    t = RE_URL.sub(" ", t)
    t = re.sub(r"\[(?:phone|number|email|link)\]", " ", t)
    return " ".join(t.split())


def _tokenize_ngrams(norm_text: str, ngram_range: Tuple[int, int] = (1, 2)) -> List[str]:
    raw_tokens = [tok for tok in _TOKEN_RE.findall(norm_text) if tok not in VI_STOPWORDS and not tok.isdigit()]
    out: List[str] = []
    min_n, max_n = ngram_range
    if min_n <= 1 <= max_n:
        out.extend(raw_tokens)
    if max_n >= 2:
        for i in range(len(raw_tokens) - 1):
            out.append(f"{raw_tokens[i]} {raw_tokens[i + 1]}")
    return out


class CTFIDFSummarizer:
    """
    Pure-Python/NumPy class-based TF-IDF (c-TF-IDF) extractor.
    Zero external dependencies, instant fallback for small clusters (<5 reports)
    or when Gemini API is unavailable/rate-limited.
    """

    def __init__(self, ngram_range: Tuple[int, int] = (1, 2), top_k: int = 10) -> None:
        self.ngram_range = ngram_range
        self.top_k = top_k

    def extract_keywords_all(
        self,
        clusters: Sequence[CampaignCluster],
    ) -> Dict[str, List[Tuple[str, float]]]:
        """Compute top-k c-TF-IDF keywords for every cluster."""
        n_clusters = len(clusters)
        if n_clusters == 0:
            return {}

        cluster_tf: Dict[str, Counter] = {}
        df_counts: Counter = Counter()
        total_terms_per_cluster: Dict[str, int] = {}

        for camp in clusters:
            tf: Counter = Counter()
            for r in camp.reports:
                base = r.ctfidf_text if r.ctfidf_text else normalize_for_ctfidf(r.sanitized_text)
                norm = normalize_for_ctfidf(base)
                tf.update(_tokenize_ngrams(norm, self.ngram_range))
            cluster_tf[camp.campaign_id] = tf
            total_terms_per_cluster[camp.campaign_id] = max(sum(tf.values()), 1)
            for term in tf.keys():
                df_counts[term] += 1

        # Average number of tokens per class (classic BERTopic c-TF-IDF formula)
        avg_tokens = sum(total_terms_per_cluster.values()) / max(n_clusters, 1)

        results: Dict[str, List[Tuple[str, float]]] = {}
        for camp in clusters:
            cid = camp.campaign_id
            tf = cluster_tf[cid]
            scored: List[Tuple[str, float]] = []
            for term, freq in tf.items():
                # Prefer bigrams slightly when tied for readability
                idf = math.log(1.0 + (avg_tokens / max(df_counts[term], 1)))
                score = (freq / total_terms_per_cluster[cid]) * idf
                if " " in term:
                    score *= 1.15
                scored.append((term, round(score, 6)))
            scored.sort(key=lambda x: x[1], reverse=True)
            results[cid] = scored[: self.top_k]
        return results

    @staticmethod
    def build_fallback_summary(
        cluster: CampaignCluster,
        keywords: Sequence[str],
    ) -> Dict[str, Any]:
        """Construct a clean, non-definitive fallback summary without calling LLM."""
        top_phrases = list(keywords[:4])
        label_hint = ", ".join(top_phrases[:3]) if top_phrases else "mẫu tin bất thường"
        actions = sorted(cluster.dominant_actions)
        return {
            "source": "ctfidf_fallback",
            "campaign_name": f"Chiến dịch nghi vấn: {label_hint}",
            "scam_category": "Chưa phân loại chi tiết (chờ đủ báo cáo)",
            "scam_method": (
                f"Nhóm {cluster.report_count} báo cáo có cụm từ nổi bật ({label_hint}) "
                f"và dấu hiệu hành động: {', '.join(actions) if actions else 'chưa rõ'}."
            ),
            "warning_signs": [f"Xuất hiện cụm từ đặc trưng: {kw}" for kw in top_phrases[:5]],
            "recommended_actions": [
                "Không bấm vào đường link lạ và không cài đặt tệp .apk ngoài kho ứng dụng chính thức.",
                "Tuyệt đối không cung cấp mã OTP, mật khẩu, mã PIN hoặc chuyển tiền theo yêu cầu qua tin nhắn.",
                "Kiểm tra trực tiếp qua kênh tổng đài chính thức của ngân hàng hoặc cơ quan liên quan.",
            ],
            "user_warning_message": (
                f"Cảnh báo tiềm ẩn: Hệ thống ghi nhận {cluster.unique_reporter_count} báo cáo "
                f"có dấu hiệu tương đồng liên quan đến '{label_hint}'. Vui lòng kiểm chứng trước khi thực hiện."
            ),
            "ctfidf_keywords": list(keywords),
        }


def select_diverse_medoids(
    cluster: CampaignCluster,
    k: int = 6,
) -> List[ReportItem]:
    """
    Select up to `k` representative reports closest to cluster centroid while
    maximizing diversity across channels/styles (greedy MMR-like selection).
    """
    if len(cluster.reports) <= k:
        return list(cluster.reports)

    centroid = cluster.centroid
    sims = [float(np.dot(r.embedding, centroid)) for r in cluster.reports]
    # Start with closest medoid
    selected_idx: List[int] = [int(np.argmax(sims))]
    used_channels: Set[str] = {cluster.reports[selected_idx[0]].channel}

    while len(selected_idx) < k:
        best_i = -1
        best_val = -1e9
        for i, r in enumerate(cluster.reports):
            if i in selected_idx:
                continue
            max_sim_to_sel = max(
                float(np.dot(r.embedding, cluster.reports[j].embedding))
                for j in selected_idx
            )
            channel_bonus = 0.05 if r.channel not in used_channels else 0.0
            mmr = 0.65 * sims[i] - 0.35 * max_sim_to_sel + channel_bonus
            if mmr > best_val:
                best_val = mmr
                best_i = i
        if best_i < 0:
            break
        selected_idx.append(best_i)
        used_channels.add(cluster.reports[best_i].channel)

    return [cluster.reports[i] for i in selected_idx]


def build_gemini_campaign_prompt(
    cluster: CampaignCluster,
    ctfidf_keywords: Sequence[str],
    max_medoids: int = 6,
) -> str:
    """
    Build a strict zero-PII prompt for Gemini structured campaign naming & summarization.
    Raises ValueError if any raw PII is detected (DEC-005).
    """
    medoids = select_diverse_medoids(cluster, k=max_medoids)
    clean_samples: List[str] = []
    for idx, r in enumerate(medoids, 1):
        safe_txt = sanitize_for_llm(r.sanitized_text)
        assert_no_raw_pii(safe_txt, context=f"medoid #{idx} of {cluster.campaign_id}")
        clean_samples.append(f"{idx}. [Kênh: {r.channel}] {safe_txt[:350]}")

    metadata_summary = {
        "campaign_id": cluster.campaign_id,
        "total_reports": cluster.report_count,
        "unique_reporters": cluster.unique_reporter_count,
        "channels": dict(cluster.channel_counts),
        "dominant_actions": sorted(cluster.dominant_actions),
        "suspicious_entity_counts": {
            "phones_hashed": len(cluster.entities.phones),
            "accounts_hashed": len(cluster.entities.accounts),
            "urls_hashed": len(cluster.entities.urls),
            "domains_hashed": len(cluster.entities.domains),
        },
        "top_ctfidf_keywords": list(ctfidf_keywords[:10]),
    }

    prompt = (
        "Bạn là chuyên gia phân tích phòng chống lừa đảo số tại Việt Nam (hệ thống Scam Radar).\n"
        "Dưới đây là một cụm các báo cáo nghi vấn lừa đảo đã được gom nhóm tự động và ẩn danh 100% PII.\n"
        "Lưu ý: Không khẳng định tuyệt đối danh tính cá nhân; sử dụng ngôn ngữ cảnh báo trung lập, rõ ràng, dễ hiểu cho người dùng Việt Nam.\n\n"
        f"Metadata cụm (đã ẩn danh):\n{json.dumps(metadata_summary, ensure_ascii=False, indent=2)}\n\n"
        "Các tin nhắn đại diện trong cụm:\n"
        + "\n".join(clean_samples)
        + "\n\nHãy trả về DUY NHẤT một JSON object hợp lệ (không markdown) với đúng 6 khóa sau:\n"
        "{\n"
        '  "campaign_name": "Tên ngắn gọn, dễ nhớ cho chiến dịch (tối đa 12 từ)",\n'
        '  "scam_category": "Nhóm thủ đoạn (ví dụ: Giả mạo cơ quan nhà nước, Tài chính & Ngân hàng, Thương mại điện tử, Tuyển dụng & CTV, Tình cảm & Tâm lý, Công nghệ cao, Khác)",\n'
        '  "scam_method": "Tóm tắt 2-3 câu về kịch bản và thủ đoạn chính của chiến dịch",\n'
        '  "warning_signs": ["3 đến 4 dấu hiệu nhận biết ngắn gọn"],\n'
        '  "recommended_actions": ["3 khuyến nghị hành động an toàn cụ thể"],\n'
        '  "user_warning_message": "1 thông điệp cảnh báo ngắn gọn (2-3 câu) hiển thị trực tiếp cho người dùng"\n'
        "}"
    )
    assert_no_raw_pii(prompt, context=f"full Gemini prompt for {cluster.campaign_id}")
    return prompt


class HybridCampaignSummarizer:
    """
    Lightweight Hybrid Summarizer:
      - Always computes c-TF-IDF keywords (instant, zero-cost).
      - Calls Gemini API ONLY when `unique_reporters >= min_reports_for_llm`
        (or burst) AND `api_key` is available; falls back cleanly to c-TF-IDF on error.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.5-flash",
        min_reports_for_llm: int = 5,
        max_medoids: int = 6,
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.model_name = model_name
        self.min_reports_for_llm = min_reports_for_llm
        self.max_medoids = max_medoids
        self.ctfidf = CTFIDFSummarizer()

    def _call_gemini_json(self, prompt: str) -> Dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        assert_no_raw_pii(prompt, context="Gemini API request")

        # Prefer modern `google-genai` SDK; fallback to legacy `google-generativeai`
        try:
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore

            client = genai.Client(api_key=self.api_key)
            resp = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            raw = resp.text or ""
        except ImportError:
            import google.generativeai as genai_legacy  # type: ignore

            genai_legacy.configure(api_key=self.api_key)
            model = genai_legacy.GenerativeModel(
                model_name=self.model_name,
                generation_config={"response_mime_type": "application/json", "temperature": 0.2},
            )
            resp = model.generate_content(prompt)
            raw = resp.text or ""

        # Strip accidental markdown fences if any
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S)
        data = json.loads(cleaned)

        required = [
            "campaign_name",
            "scam_category",
            "scam_method",
            "warning_signs",
            "recommended_actions",
            "user_warning_message",
        ]
        for k in required:
            if k not in data:
                raise ValueError(f"Gemini JSON missing required field: {k}")
        assert_no_raw_pii(json.dumps(data, ensure_ascii=False), context="Gemini JSON output")
        return data

    def summarize_campaigns(
        self,
        clusters: Sequence[CampaignCluster],
        enable_llm: bool = True,
        max_llm_calls: Optional[int] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Summarize all clusters using Lightweight Hybrid strategy.
        """
        kw_map = self.ctfidf.extract_keywords_all(clusters)
        summaries: Dict[str, Dict[str, Any]] = {}
        llm_calls = 0

        for camp in clusters:
            keywords = [term for term, _ in kw_map.get(camp.campaign_id, [])]
            use_llm = (
                enable_llm
                and bool(self.api_key)
                and camp.unique_reporter_count >= self.min_reports_for_llm
                and (max_llm_calls is None or llm_calls < max_llm_calls)
            )

            if use_llm:
                try:
                    prompt = build_gemini_campaign_prompt(
                        camp, keywords, max_medoids=self.max_medoids
                    )
                    res = self._call_gemini_json(prompt)
                    res["source"] = f"gemini_hybrid:{self.model_name}"
                    res["ctfidf_keywords"] = keywords
                    summaries[camp.campaign_id] = res
                    camp.summary = res
                    llm_calls += 1
                    continue
                except Exception as exc:
                    fallback = self.ctfidf.build_fallback_summary(camp, keywords)
                    fallback["llm_error"] = str(exc)
                    summaries[camp.campaign_id] = fallback
                    camp.summary = fallback
                    continue

            fallback = self.ctfidf.build_fallback_summary(camp, keywords)
            summaries[camp.campaign_id] = fallback
            camp.summary = fallback

        return summaries


# ---------------------------------------------------------------------------
# 6. Pure-NumPy Clustering Evaluation Metrics (B-cubed F1, ARI, NMI, FMR)
# ---------------------------------------------------------------------------

def bcubed_precision_recall_f1(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    ignore_noise_pred: bool = False,
) -> Dict[str, float]:
    """
    Exact O(N) B-cubed Precision, Recall, and F1.
    If `ignore_noise_pred=False`, each noise point (`-1`) is treated as its own
    singleton cluster (standard fair evaluation when comparing HDBSCAN vs Incremental).
    """
    n = len(y_true)
    if n == 0:
        return {"bcubed_precision": 0.0, "bcubed_recall": 0.0, "bcubed_f1": 0.0}

    pred_norm: List[Any] = []
    for idx, p in enumerate(y_pred):
        if p == -1 or str(p) == "-1":
            pred_norm.append(f"__noise_{idx}" if not ignore_noise_pred else None)
        else:
            pred_norm.append(p)

    # Filter if ignoring noise predictions
    pairs = [(t, p) for t, p in zip(y_true, pred_norm) if p is not None]
    m = len(pairs)
    if m == 0:
        return {"bcubed_precision": 0.0, "bcubed_recall": 0.0, "bcubed_f1": 0.0}

    true_counts: Counter = Counter(t for t, _ in pairs)
    pred_counts: Counter = Counter(p for _, p in pairs)
    joint_counts: Counter = Counter(pairs)

    prec_sum = 0.0
    rec_sum = 0.0
    for (t, p), n_tp in joint_counts.items():
        # Each of the n_tp items contributes (n_tp / pred_counts[p]) to precision
        prec_sum += (n_tp * n_tp) / pred_counts[p]
        rec_sum += (n_tp * n_tp) / true_counts[t]

    precision = prec_sum / m
    recall = rec_sum / m
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "bcubed_precision": round(precision, 4),
        "bcubed_recall": round(recall, 4),
        "bcubed_f1": round(f1, 4),
    }


def _comb2(n: int) -> float:
    return float(n * (n - 1) // 2) if n >= 2 else 0.0


def adjusted_rand_index(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """Exact pure-Python Adjusted Rand Index (treats -1 as singleton clusters)."""
    n = len(y_true)
    if n < 2:
        return 0.0
    pred_norm = [f"__noise_{i}" if (p == -1 or str(p) == "-1") else p for i, p in enumerate(y_pred)]
    true_counts = Counter(y_true)
    pred_counts = Counter(pred_norm)
    joint_counts = Counter(zip(y_true, pred_norm))

    sum_comb_ij = sum(_comb2(c) for c in joint_counts.values())
    sum_comb_i = sum(_comb2(c) for c in true_counts.values())
    sum_comb_j = sum(_comb2(c) for c in pred_counts.values())
    total_pairs = _comb2(n)

    expected = (sum_comb_i * sum_comb_j) / total_pairs if total_pairs > 0 else 0.0
    max_index = 0.5 * (sum_comb_i + sum_comb_j)
    denom = max_index - expected
    if abs(denom) < 1e-12:
        return 1.0 if abs(sum_comb_ij - expected) < 1e-12 else 0.0
    return round(float((sum_comb_ij - expected) / denom), 4)


def normalized_mutual_info(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """Exact pure-Python Normalized Mutual Information (arithmetic average)."""
    n = len(y_true)
    if n == 0:
        return 0.0
    pred_norm = [f"__noise_{i}" if (p == -1 or str(p) == "-1") else p for i, p in enumerate(y_pred)]
    true_counts = Counter(y_true)
    pred_counts = Counter(pred_norm)
    joint_counts = Counter(zip(y_true, pred_norm))

    h_true = -sum((c / n) * math.log(c / n) for c in true_counts.values())
    h_pred = -sum((c / n) * math.log(c / n) for c in pred_counts.values())
    if h_true + h_pred < 1e-12:
        return 1.0

    mi = 0.0
    for (t, p), c in joint_counts.items():
        mi += (c / n) * math.log((c * n) / (true_counts[t] * pred_counts[p]))
    return round(float(2.0 * mi / (h_true + h_pred)), 4)


def evaluate_clustering_results(
    record_roles: Sequence[str],
    campaign_gt_ids: Sequence[Any],
    topic_gt_ids: Sequence[Any],
    pred_labels: Sequence[Any],
) -> Dict[str, Any]:
    """
    Comprehensive Campaign Engine benchmark metrics:
      - B-cubed P/R/F1, ARI, NMI on `campaign_gt_id` (156 fine-grained scripts)
      - B-cubed P/R/F1, ARI, NMI on `topic_gt` (65 scam topics)
      - False-Merge Rate: fraction of `noise_hop_le` and `noise_nghi_ngo` rows
        erroneously merged into a cluster containing >= 2 `campaign_scam` rows.
    """
    scam_idx = [i for i, r in enumerate(record_roles) if r == "campaign_scam"]
    y_camp_true = [campaign_gt_ids[i] for i in scam_idx]
    y_topic_true = [topic_gt_ids[i] for i in scam_idx]
    y_scam_pred = [pred_labels[i] for i in scam_idx]

    bc_camp = bcubed_precision_recall_f1(y_camp_true, y_scam_pred)
    bc_topic = bcubed_precision_recall_f1(y_topic_true, y_scam_pred)

    # Identify active scam clusters (>= 2 scam reports)
    scam_cluster_counts = Counter(
        p for p in y_scam_pred if p != -1 and str(p) != "-1"
    )
    multi_scam_clusters = {c for c, cnt in scam_cluster_counts.items() if cnt >= 2}

    hop_le_idx = [i for i, r in enumerate(record_roles) if r == "noise_hop_le"]
    nghi_ngo_idx = [i for i, r in enumerate(record_roles) if r == "noise_nghi_ngo"]

    fmr_hop_le = (
        sum(1 for i in hop_le_idx if pred_labels[i] in multi_scam_clusters) / len(hop_le_idx)
        if hop_le_idx
        else 0.0
    )
    fmr_nghi_ngo = (
        sum(1 for i in nghi_ngo_idx if pred_labels[i] in multi_scam_clusters) / len(nghi_ngo_idx)
        if nghi_ngo_idx
        else 0.0
    )

    n_clusters_ge2 = len(multi_scam_clusters)
    n_clusters_ge5 = sum(1 for cnt in scam_cluster_counts.values() if cnt >= 5)
    n_singletons = sum(1 for p in y_scam_pred if p == -1 or str(p) == "-1" or scam_cluster_counts[p] == 1)

    return {
        "campaign_bcubed_p": bc_camp["bcubed_precision"],
        "campaign_bcubed_r": bc_camp["bcubed_recall"],
        "campaign_bcubed_f1": bc_camp["bcubed_f1"],
        "campaign_ari": adjusted_rand_index(y_camp_true, y_scam_pred),
        "campaign_nmi": normalized_mutual_info(y_camp_true, y_scam_pred),
        "topic_bcubed_f1": bc_topic["bcubed_f1"],
        "topic_ari": adjusted_rand_index(y_topic_true, y_scam_pred),
        "n_clusters_ge2": n_clusters_ge2,
        "n_clusters_ge5": n_clusters_ge5,
        "scam_singleton_rate": round(n_singletons / max(len(scam_idx), 1), 4),
        "false_merge_rate_hop_le": round(fmr_hop_le, 4),
        "false_merge_rate_nghi_ngo": round(fmr_nghi_ngo, 4),
    }
