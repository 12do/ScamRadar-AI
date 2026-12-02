#!/usr/bin/env python3
"""
Shared Preprocessing, PII Sanitization, Option 1C Tag-Perturbation Augmentation,
Robustness Transforms, and Production-Safe Feature Engineering for Scam Radar.

Design Principles (DEC-005, DEC-010):
- Consistent PII sanitization with `scripts/build_processed_datasets.py`:
  masks emails -> [EMAIL], VN mobile phones -> [PHONE], 9-16 digit sequences
  (excluding 1800/1900 hotlines) -> [NUMBER].
- Anti-Shortcut Feature Engineering:
  NEVER creates features counting upstream `p0_vietnamese_sms` dataset artifacts
  such as [MONEY], [DATE], [TIME], [POINT], [NAME], [TB], [QC]. Every feature
  here is computable identically at production inference time on real user SMS.
- Zero-Leakage Augmentation (Option 1C):
  `augment_tag_perturbation()` must ONLY be applied to the training split.
"""

from __future__ import annotations

import math
import random
import re
import unicodedata
from typing import Dict, List, Sequence, Tuple

import numpy as np

try:
    from sklearn.base import BaseEstimator, TransformerMixin
except ImportError:
    class BaseEstimator:  # type: ignore[no-redef]
        pass

    class TransformerMixin:  # type: ignore[no-redef]
        pass

# ---------------------------------------------------------------------------
# 1. Regex patterns (synchronized with scripts/build_processed_datasets.py)
# ---------------------------------------------------------------------------
RE_EMAIL = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
RE_VN_PHONE = re.compile(r"(?<!\d)(?:\+?84|0)(?:3|5|7|8|9)\d{8}(?!\d)")
RE_HOTLINE = re.compile(r"(?<!\d)1[89]00\d{4,6}(?!\d)")
RE_LONG_DIGITS = re.compile(r"(?<!\d)\d{9,16}(?!\d)")

RE_URL = re.compile(
    r"(?:https?://|www\.)[^\s<>\"']+|(?<!\w)[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+/(?:[^\s<>\"']*)",
    re.IGNORECASE,
)
RE_SHORT_URL = re.compile(
    r"(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|page\.link|rb\.gy|cutt\.ly|s\.id|"
    r"bom\.so|by\.com\.vn|shorturl\.at|rebrand\.ly|ow\.ly|is\.gd|lnkd\.in|"
    r"tiny\.cc|t\.ly|v\.gd|shorten\.asia)",
    re.IGNORECASE,
)
RE_IP_URL = re.compile(
    r"(?:https?://)?(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:/[^\s]*)?",
    re.IGNORECASE,
)
RE_SUSPICIOUS_TLD = re.compile(
    r"\.(?:xyz|top|click|site|online|vip|club|icu|buzz|work|live|info|cc|tk|ml|ga|cf|gq|pw|shop)(?:/|\b)",
    re.IGNORECASE,
)

# Vietnamese accented characters for diacritic ratio calculation
_VI_ACCENTED_CHARS = set(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ"
)

# ---------------------------------------------------------------------------
# 2. Accent-insensitive Risk Lexicons (Vietnamese + English)
# ---------------------------------------------------------------------------
KW_URGENCY = (
    "khan cap",
    "khoa tai khoan",
    "tam khoa",
    "dinh chi",
    "cong an",
    "toa an",
    "vien kiem sat",
    "lenh bat",
    "vi pham",
    "phat nguoi",
    "trong 24h",
    "trong 24 gio",
    "ngay lap tuc",
    "han chot",
    "het han",
    "bi huy",
    "canh bao",
    "truy to",
    "cuong che",
    "urgent",
    "suspended",
    "immediately",
    "account locked",
    "verify now",
    "final notice",
    "legal action",
)

KW_FINANCIAL = (
    "otp",
    "mat khau",
    "ma pin",
    "chuyen khoan",
    "so tai khoan",
    "stk",
    "trung thuong",
    "qua tang",
    "nhan thuong",
    "vay nhanh",
    "giai ngan",
    "lai suat 0",
    "hoa hong",
    "viec nhe",
    "luong cao",
    "cong tac vien",
    "ctv",
    "dau tu",
    "loi nhuan",
    "hoan tien",
    "nap tien",
    "rut tien",
    "so du",
    "khuyen mai",
    "mien phi",
    "prize",
    "winner",
    "claim",
    "refund",
    "loan",
    "crypto",
    "usdt",
    "reward",
    "cashback",
)

KW_CTA = (
    "nhan vao",
    "bam vao",
    "an vao",
    "truy cap",
    "dang nhap",
    "xac minh",
    "xac thuc",
    "cap nhat thong tin",
    "tai app",
    "tai ung dung",
    "cai dat",
    "ket ban zalo",
    "zalo",
    "telegram",
    "lien he ngay",
    "gui ma",
    "cung cap ma",
    "click here",
    "log in",
    "login",
    "update now",
    "download",
    "tap the link",
)

KW_BRAND = (
    "momo",
    "vietcombank",
    "vcb",
    "techcombank",
    "bidv",
    "agribank",
    "vietinbank",
    "mbbank",
    "vpbank",
    "acb",
    "sacombank",
    "tpbank",
    "hdbank",
    "zalopay",
    "vnpay",
    "vneid",
    "bhxh",
    "bao hiem xa hoi",
    "thue",
    "tong cuc thue",
    "evn",
    "dien luc",
    "vnpost",
    "viettel",
    "mobifone",
    "vinaphone",
    "shopee",
    "lazada",
    "tiktok",
    "ghn",
    "ghtk",
    "j&t",
)

FEATURE_NAMES: List[str] = [
    "char_len_log",
    "word_count_log",
    "upper_ratio",
    "digit_ratio",
    "exclam_count",
    "question_count",
    "has_url",
    "url_count",
    "has_short_url",
    "has_ip_url",
    "has_suspicious_tld",
    "has_phone_tag",
    "has_number_tag",
    "has_email_tag",
    "has_hotline",
    "vi_diacritic_ratio",
    "kw_urgency_count",
    "kw_financial_count",
    "kw_cta_count",
    "kw_brand_count",
]


# ---------------------------------------------------------------------------
# 3. Core Text Utilities & PII Sanitization
# ---------------------------------------------------------------------------
def sanitize_pii(text: str) -> str:
    """Apply identical PII sanitization as `scripts/build_processed_datasets.py`."""
    if not text:
        return ""
    t = str(text).replace("\r\n", "\n").replace("\r", "\n").strip()
    t = RE_EMAIL.sub("[EMAIL]", t)
    t = RE_VN_PHONE.sub("[PHONE]", t)

    def _replace_long_digits(m: re.Match) -> str:
        val = m.group(0)
        if RE_HOTLINE.fullmatch(val):
            return val
        return "[NUMBER]"

    t = RE_LONG_DIGITS.sub(_replace_long_digits, t)
    return t


def strip_vietnamese_diacritics(text: str) -> str:
    """Convert Vietnamese accented text to ASCII-like unaccented lowercase."""
    if not text:
        return ""
    s = str(text).replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


# ---------------------------------------------------------------------------
# 4. Option 1C: Tag Perturbation Augmentation & Realistic Robustness Transforms
# ---------------------------------------------------------------------------
_REALISTIC_MONEY_POOL = (
    "50.000đ",
    "100.000 VND",
    "200k",
    "500.000đ",
    "1.500.000 VND",
    "2.000.000đ",
    "5 triệu",
    "0đ",
    "15.000đ",
    "350.000đ",
)
_REALISTIC_DATE_POOL = (
    "15/10/2026",
    "24/11",
    "01/12/2026",
    "30/09",
    "18/08/2026",
    "05/05",
)
_REALISTIC_TIME_POOL = (
    "08:30",
    "14:15",
    "17:00",
    "23:59",
    "09:00",
    "19:45",
)
_REALISTIC_POINT_POOL = (
    "1.500 điểm",
    "320 điểm",
    "5.000 điểm",
    "850 điểm",
)
_REALISTIC_NAME_POOL = (
    "Nguyễn Văn A",
    "Trần Thị B",
    "Quý khách",
    "Minh Anh",
)

RE_DATASET_TAGS = re.compile(r"\[(?:MONEY|DATE|TIME|POINT|NAME|TB|QC)\]")


def replace_dataset_tags_realistic(
    text: str,
    rng: random.Random,
    strip_carrier_prefix_prob: float = 0.7,
) -> str:
    """
    Replace upstream `p0_vietnamese_sms` dataset placeholder tags ([MONEY], [DATE],
    [TIME], [POINT], [NAME]) with realistic Vietnamese values, and optionally drop
    [TB]/[QC] prefixes. Preserves system PII tags ([PHONE], [NUMBER], [EMAIL]).
    """
    if not text:
        return ""
    t = str(text)
    t = re.sub(r"\[MONEY\]", lambda _: rng.choice(_REALISTIC_MONEY_POOL), t)
    t = re.sub(r"\[DATE\]", lambda _: rng.choice(_REALISTIC_DATE_POOL), t)
    t = re.sub(r"\[TIME\]", lambda _: rng.choice(_REALISTIC_TIME_POOL), t)
    t = re.sub(r"\[POINT\]", lambda _: rng.choice(_REALISTIC_POINT_POOL), t)
    t = re.sub(r"\[NAME\]", lambda _: rng.choice(_REALISTIC_NAME_POOL), t)
    if rng.random() < strip_carrier_prefix_prob:
        t = re.sub(r"^\s*\[(?:TB|QC)\]\s*", "", t)
    return re.sub(r"\s+", " ", t).strip()


def has_upstream_dataset_tags(text: str) -> bool:
    return bool(RE_DATASET_TAGS.search(text or ""))


def augment_tag_perturbation(
    texts: Sequence[str],
    labels: Sequence[int],
    seed: int = 42,
    include_unaccented_prob: float = 1.0,
) -> Tuple[List[str], List[int], List[str]]:
    """
    Option 1C (V2, TRAIN-ONLY):
    1. For every training sample with upstream `p0_vietnamese_sms` tags
       ([MONEY], [DATE], [TIME], [POINT], [NAME], [TB], [QC]), creates a
       realistic detagged variant ('detagged').
    2. Creates unaccented Vietnamese variants ('unaccented', default prob=1.0 in V2)
       to fix the V1 unaccented recall drop (Recall@1%FPR: 0.8714 -> 0.5429).

    Returns:
        aug_texts, aug_labels, aug_types ('detagged' | 'unaccented')
    """
    rng = random.Random(seed)
    aug_texts: List[str] = []
    aug_labels: List[int] = []
    aug_types: List[str] = []

    for txt, lbl in zip(texts, labels):
        base_for_unacc = txt
        if has_upstream_dataset_tags(txt):
            detagged = replace_dataset_tags_realistic(txt, rng, strip_carrier_prefix_prob=0.85)
            if detagged and detagged != txt:
                aug_texts.append(detagged)
                aug_labels.append(int(lbl))
                aug_types.append("detagged")
                base_for_unacc = detagged

        if rng.random() < include_unaccented_prob:
            no_acc = strip_vietnamese_diacritics(base_for_unacc)
            if no_acc and no_acc != base_for_unacc:
                aug_texts.append(no_acc)
                aug_labels.append(int(lbl))
                aug_types.append("unaccented")

    return aug_texts, aug_labels, aug_types


def augment_unaccented_only(
    texts: Sequence[str],
    labels: Sequence[int],
) -> Tuple[List[str], List[int]]:
    """
    Create deterministic unaccented Vietnamese variants for auxiliary VI sources
    (e.g., ViSpamReviews, team_hard_negatives) — TRAIN-ONLY.
    """
    out_texts: List[str] = []
    out_labels: List[int] = []
    for txt, lbl in zip(texts, labels):
        no_acc = strip_vietnamese_diacritics(txt)
        if no_acc and no_acc != txt:
            out_texts.append(no_acc)
            out_labels.append(int(lbl))
    return out_texts, out_labels


def build_robustness_eval_views(
    texts: Sequence[str], seed: int = 42
) -> Dict[str, List[str]]:
    """
    Create deterministic stress-test views of a validation/test set:
    - 'realistic_detagged': replaces [MONEY]/[DATE]/[TIME]/[POINT]/[NAME] with
      realistic Vietnamese strings and strips [TB]/[QC].
    - 'no_diacritics': removes all Vietnamese diacritics from realistic_detagged.
    """
    rng = random.Random(seed)
    realistic = [
        replace_dataset_tags_realistic(t, rng, strip_carrier_prefix_prob=1.0)
        for t in texts
    ]
    no_diacritics = [strip_vietnamese_diacritics(t) for t in realistic]
    return {
        "realistic_detagged": realistic,
        "no_diacritics": no_diacritics,
    }


# ---------------------------------------------------------------------------
# 5. Production-Safe Engineered Features
# ---------------------------------------------------------------------------
def _count_lexicon_hits(norm_lower_no_acc: str, lexicon: Sequence[str]) -> int:
    hits = 0
    for kw in lexicon:
        if kw in norm_lower_no_acc:
            hits += 1
    return hits


def extract_features_single(text: str, apply_sanitize: bool = False) -> np.ndarray:
    """Extract 20 production-safe numerical features from a single message."""
    t = sanitize_pii(text) if apply_sanitize else (str(text) if text else "")
    char_len = len(t)
    words = t.split()
    word_count = len(words)

    alpha_chars = [c for c in t if c.isalpha()]
    n_alpha = len(alpha_chars)
    n_upper = sum(1 for c in alpha_chars if c.isupper())
    n_digit = sum(1 for c in t if c.isdigit())
    n_vi_acc = sum(1 for c in alpha_chars if c in _VI_ACCENTED_CHARS)

    upper_ratio = (n_upper / n_alpha) if n_alpha > 0 else 0.0
    digit_ratio = (n_digit / char_len) if char_len > 0 else 0.0
    vi_diacritic_ratio = (n_vi_acc / n_alpha) if n_alpha > 0 else 0.0

    exclam_count = min(t.count("!"), 10)
    question_count = min(t.count("?"), 10)

    urls = RE_URL.findall(t)
    url_count = min(len(urls), 5)
    has_url = 1.0 if url_count > 0 else 0.0
    has_short_url = 1.0 if RE_SHORT_URL.search(t) else 0.0
    has_ip_url = 1.0 if RE_IP_URL.search(t) else 0.0
    has_suspicious_tld = 1.0 if RE_SUSPICIOUS_TLD.search(t) else 0.0

    has_phone_tag = 1.0 if "[PHONE]" in t else 0.0
    has_number_tag = 1.0 if "[NUMBER]" in t else 0.0
    has_email_tag = 1.0 if "[EMAIL]" in t else 0.0
    has_hotline = 1.0 if RE_HOTLINE.search(t) else 0.0

    norm_no_acc = strip_vietnamese_diacritics(t).lower()
    kw_urgency = min(_count_lexicon_hits(norm_no_acc, KW_URGENCY), 10)
    kw_financial = min(_count_lexicon_hits(norm_no_acc, KW_FINANCIAL), 10)
    kw_cta = min(_count_lexicon_hits(norm_no_acc, KW_CTA), 10)
    kw_brand = min(_count_lexicon_hits(norm_no_acc, KW_BRAND), 10)

    return np.array(
        [
            math.log1p(char_len),
            math.log1p(word_count),
            upper_ratio,
            digit_ratio,
            float(exclam_count),
            float(question_count),
            has_url,
            float(url_count),
            has_short_url,
            has_ip_url,
            has_suspicious_tld,
            has_phone_tag,
            has_number_tag,
            has_email_tag,
            has_hotline,
            vi_diacritic_ratio,
            float(kw_urgency),
            float(kw_financial),
            float(kw_cta),
            float(kw_brand),
        ],
        dtype=np.float32,
    )


def extract_features_batch(
    texts: Sequence[str], apply_sanitize: bool = False
) -> np.ndarray:
    """Extract (N, 20) float32 feature matrix."""
    if len(texts) == 0:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    return np.vstack(
        [extract_features_single(t, apply_sanitize=apply_sanitize) for t in texts]
    )


# ---------------------------------------------------------------------------
# 6. Zero-Leakage Centroid Cosine Similarity Feature Transformer
# ---------------------------------------------------------------------------
class CentroidSimilarityTransformer(BaseEstimator, TransformerMixin):
    """
    Fits normalized class-0 (Normal) and class-1 (Scam) centroids ONLY on
    training embeddings, outputting 3 features:
      [cos_sim_scam, cos_sim_normal, cos_sim_margin]
    """

    def __init__(self) -> None:
        self.scam_centroid_: np.ndarray | None = None
        self.normal_centroid_: np.ndarray | None = None

    @staticmethod
    def _l2_normalize(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=-1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return x / norms

    def fit(self, X_emb: np.ndarray, y: Sequence[int]) -> "CentroidSimilarityTransformer":
        X_norm = self._l2_normalize(np.asarray(X_emb, dtype=np.float32))
        y_arr = np.asarray(y, dtype=int)
        scam_vec = X_norm[y_arr == 1].mean(axis=0)
        norm_vec = X_norm[y_arr == 0].mean(axis=0)
        self.scam_centroid_ = scam_vec / max(float(np.linalg.norm(scam_vec)), 1e-12)
        self.normal_centroid_ = norm_vec / max(float(np.linalg.norm(norm_vec)), 1e-12)
        return self

    def transform(self, X_emb: np.ndarray) -> np.ndarray:
        if self.scam_centroid_ is None or self.normal_centroid_ is None:
            raise RuntimeError("CentroidSimilarityTransformer must be fitted first.")
        X_norm = self._l2_normalize(np.asarray(X_emb, dtype=np.float32))
        sim_scam = X_norm @ self.scam_centroid_
        sim_norm = X_norm @ self.normal_centroid_
        margin = sim_scam - sim_norm
        return np.column_stack([sim_scam, sim_norm, margin]).astype(np.float32)
