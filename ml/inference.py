#!/usr/bin/env python3
"""
Production Loader & Inference Helper for Scam Radar Binary Risk % Model (V2).

Solves the Kaggle Notebook `__main__` unpickling issue when loading
`risk_model_bundle_v2.joblib` inside FastAPI / uvicorn, and applies the
recommended 3-zone routing thresholds:
  - risk_prob < llm_review_low (0.35):       "No Warning Data Found", needs_llm_review=False
  - 0.35 <= risk_prob < high_conf_thr (0.75): "Potential Risk",        needs_llm_review=True
  - risk_prob >= 0.75:                        "Potential Risk",        needs_llm_review=False

Usage in FastAPI:
    from ml.inference import load_risk_bundle, predict_risk_from_embedding, RiskModelService

    # Option A (Recommended — reuse 1 shared BAAI/bge-m3 embedding for Risk + pgvector):
    bundle = load_risk_bundle("ml/artifacts/risk_model_bundle_v2.joblib")
    res = predict_risk_from_embedding(raw_text, bge_embedding_1024, bundle)

    # Option B (All-in-one service that loads BAAI/bge-m3 + bundle):
    svc = RiskModelService("ml/artifacts/risk_model_bundle_v2.joblib", device="cpu")
    res = svc.predict_risk(raw_text)
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure sibling imports (features.py, train_risk_model.py) resolve regardless of CWD
_ML_DIR = os.path.dirname(os.path.abspath(__file__))
if _ML_DIR not in sys.path:
    sys.path.insert(0, _ML_DIR)

from features import CentroidSimilarityTransformer, RE_URL, sanitize_pii, strip_vietnamese_diacritics  # noqa: E402

DEFAULT_LLM_REVIEW_LOW = 0.35
DEFAULT_HIGH_CONF_THRESHOLD = 0.80

# ---------------------------------------------------------------------------
# Transparent Safety Guardrail (Defense-in-Depth alongside Binary Risk Model)
# Never mutates the raw/calibrated ML probability; only elevates routing to
# "Potential Risk" + needs_llm_review=True when high-severity red flags fire.
# ---------------------------------------------------------------------------
_AUTHORITY_TERMS = (
    "cong an",
    "canh sat",
    "bo hinh su",
    "toa an",
    "vien kiem sat",
    "co quan dieu tra",
    "lenh bat",
    "khoi to",
)
_AUTHORITY_RISK_ACTIONS = (
    "dieu tra",
    "cung cap",
    "so tai khoan",
    "mat khau",
    "chuyen khoan",
    "chuyen tien",
    "tai khoan tam giu",
    "lien he ngay",
    "ket ban zalo",
    "ma otp",
    "ma pin",
)
_SECRET_TERMS = ("mat khau", "ma pin", "ma otp", "otp")
_SOLICIT_TERMS = (
    "cung cap",
    "gui ma",
    "gui lai",
    "nhap ma",
    "nhap mat khau",
    "doc ma",
    "chia se ma",
    "chia se mat khau",
    "xac nhan ma",
)
_NEGATION_GUARDS = (
    "khong cung cap",
    "khong chia se",
    "tuyet doi khong",
    "khong tiet lo",
    "khong doc ma",
    "khong gui ma",
    "khong yeu cau cung cap",
    "khong yeu cau chuyen",
)


def evaluate_safety_guardrail(text: str) -> List[str]:
    """
    Evaluate deterministic high-severity red-flag rules on accent-stripped text.
    Returns a list of triggered rule codes (empty if none triggered).
    """
    norm = " ".join(strip_vietnamese_diacritics(str(text or "")).lower().split())
    reasons: List[str] = []

    has_negation = any(neg in norm for neg in _NEGATION_GUARDS)

    # Rule 1: Authority / Law-enforcement impersonation + sensitive demand/threat
    if any(a in norm for a in _AUTHORITY_TERMS) and any(act in norm for act in _AUTHORITY_RISK_ACTIONS):
        if not has_negation:
            reasons.append("authority_impersonation_solicitation")

    # Rule 2: Direct solicitation of passwords / PIN / OTP (excluding genuine OTP warnings)
    if any(sec in norm for sec in _SECRET_TERMS) and any(sol in norm for sol in _SOLICIT_TERMS):
        if not has_negation:
            reasons.append("secret_credential_solicitation")

    return reasons


# Strict PSA (Anti-Scam Advisory) Routing Guard:
# Never lowers risk % or marks as safe; only routes high-risk scores to Gemini
# (`needs_llm_review=True`, band="psa_review") when text has ZERO actionable
# scam targets (no URL/phone/account/email/CTA) AND explicit protective phrasing.
_PSA_PROTECTIVE_PHRASES = (
    "tuyet doi khong cung cap",
    "tuyet doi khong",
    "khong cung cap",
    "khong chia se",
    "khong tiet lo",
    "nang cao canh giac",
    "de phong thu doan",
    "khuyen cao nguoi dan",
    "khong lam theo",
)
_PSA_DISQUALIFYING_CTA = (
    "truy cap",
    "nhan vao",
    "bam vao",
    "an vao",
    "tai app",
    "tai ung dung",
    "cai dat",
    "chuyen khoan",
    "chuyen tien",
    "ket ban",
    "zalo",
    "telegram",
    "lien he ngay",
    "dang nhap",
    "nhap ma",
    "gui ma",
)


def evaluate_psa_routing_guard(clean_text: str) -> bool:
    """
    Return True ONLY when `clean_text` (already PII-sanitized) looks like a
    pure protective anti-scam advisory with ZERO actionable scam vectors.
    """
    if not clean_text:
        return False
    # Disqualify immediately if any contact/link/account vector is present
    if any(tag in clean_text for tag in ("[PHONE]", "[NUMBER]", "[EMAIL]")):
        return False
    if RE_URL.search(clean_text):
        return False

    norm = " ".join(strip_vietnamese_diacritics(clean_text).lower().split())
    if any(cta in norm for cta in _PSA_DISQUALIFYING_CTA):
        return False
    return any(phrase in norm for phrase in _PSA_PROTECTIVE_PHRASES)


def _route_risk_decision(
    clean_text: str,
    cal_prob: float,
    llm_review_low: float,
    high_conf_threshold: float,
) -> Tuple[str, bool, str, bool, List[str], bool]:
    """Shared 3-zone routing + Safety Guardrail + PSA Routing Guard."""
    guardrail_reasons = evaluate_safety_guardrail(clean_text)
    guardrail_triggered = len(guardrail_reasons) > 0
    psa_routed = False

    if cal_prob < llm_review_low:
        if guardrail_triggered:
            result_level = "Potential Risk"
            needs_llm = True
            confidence_band = "guardrail_review"
        else:
            result_level = "No Warning Data Found"
            needs_llm = False
            confidence_band = "low_risk"
    elif cal_prob < high_conf_threshold:
        result_level = "Potential Risk"
        needs_llm = True
        confidence_band = "uncertain_review"
    else:
        if evaluate_psa_routing_guard(clean_text):
            result_level = "Potential Risk"
            needs_llm = True
            confidence_band = "psa_review"
            psa_routed = True
        else:
            result_level = "Potential Risk"
            needs_llm = False
            confidence_band = "high_risk"

    return result_level, needs_llm, confidence_band, guardrail_triggered, guardrail_reasons, psa_routed


def _get_pickle_class_map() -> Dict[str, Any]:
    """Import custom classes needed to deserialize Kaggle-exported joblib bundles."""
    from train_risk_model import (
        FeaturePipelineState,
        LGBMWrapper,
        ProbabilityCalibrator,
        TorchMLPClassifier,
    )

    return {
        "CentroidSimilarityTransformer": CentroidSimilarityTransformer,
        "FeaturePipelineState": FeaturePipelineState,
        "LGBMWrapper": LGBMWrapper,
        "ProbabilityCalibrator": ProbabilityCalibrator,
        "TorchMLPClassifier": TorchMLPClassifier,
    }


def _patch_sklearn_compat(obj: Any) -> None:
    """
    Ensure scikit-learn 1.8+ pickled LogisticRegression objects (which dropped
    `multi_class`) remain callable under scikit-learn < 1.8 in Docker/HF Spaces.
    """
    cal = obj.get("calibrator") if isinstance(obj, dict) else None
    if cal is not None and hasattr(cal, "_model") and cal._model is not None:
        if cal._model.__class__.__name__ == "LogisticRegression" and not hasattr(cal._model, "multi_class"):
            cal._model.multi_class = "auto"
    models = obj.get("models") if isinstance(obj, dict) else None
    if isinstance(models, (list, tuple)):
        for item in models:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                clf = item[1]
                if clf.__class__.__name__ == "LogisticRegression" and not hasattr(clf, "multi_class"):
                    clf.multi_class = "auto"


def load_risk_bundle(bundle_path: str) -> Dict[str, Any]:
    """
    Safely load `risk_model_bundle_v2.joblib` or `calibrator.joblib` exported
    from Kaggle Notebook even when running inside FastAPI / uvicorn / pytest.
    """
    import joblib

    if not os.path.exists(bundle_path):
        raise FileNotFoundError(f"Risk model bundle not found: {bundle_path}")

    class_map = _get_pickle_class_map()
    main_mod = sys.modules.get("__main__")
    injected: List[str] = []

    try:
        if main_mod is not None:
            for name, cls in class_map.items():
                if not hasattr(main_mod, name):
                    setattr(main_mod, name, cls)
                    injected.append(name)
        bundle = joblib.load(bundle_path)
    finally:
        if main_mod is not None:
            for name in injected:
                if hasattr(main_mod, name):
                    delattr(main_mod, name)

    _patch_sklearn_compat(bundle)
    return bundle


def predict_risk_from_embedding(
    text: str,
    embedding: np.ndarray,
    bundle: Dict[str, Any],
    llm_review_low: float = DEFAULT_LLM_REVIEW_LOW,
    high_conf_threshold: float = DEFAULT_HIGH_CONF_THRESHOLD,
    already_sanitized: bool = False,
) -> Dict[str, Any]:
    """
    Score a single message using a precomputed 1024-dim L2-normalized BAAI/bge-m3
    embedding (allows FastAPI to run bge-m3 ONCE and reuse the vector for pgvector).
    """
    clean_text = str(text) if already_sanitized else sanitize_pii(text)
    emb = np.asarray(embedding, dtype=np.float32)
    if emb.ndim == 1:
        emb = emb.reshape(1, -1)

    feat_pipe = bundle["feature_pipeline"]
    X = feat_pipe.transform(emb, [clean_text], apply_sanitize=False)

    models: Sequence[Tuple[str, Any, float]] = bundle["models"]
    total_w = sum(float(w) for _, _, w in models)
    raw_prob = (
        sum(float(clf.predict_proba(X)[0, 1]) * float(w) for _, clf, w in models)
        / max(total_w, 1e-12)
    )

    calibrator = bundle["calibrator"]
    cal_prob = float(calibrator.transform(np.array([raw_prob], dtype=float))[0])
    cal_prob = float(np.clip(cal_prob, 0.0, 1.0))
    risk_pct = round(cal_prob * 100.0, 2)

    (
        result_level,
        needs_llm,
        confidence_band,
        guardrail_triggered,
        guardrail_reasons,
        psa_routed,
    ) = _route_risk_decision(clean_text, cal_prob, llm_review_low, high_conf_threshold)

    return {
        "sanitized_text": clean_text,
        "raw_probability": round(raw_prob, 6),
        "risk_probability": round(cal_prob, 6),
        "risk_percent": risk_pct,
        "result_level": result_level,
        "needs_llm_review": needs_llm,
        "confidence_band": confidence_band,
        "guardrail_triggered": guardrail_triggered,
        "guardrail_reasons": guardrail_reasons,
        "psa_routed": psa_routed,
        "model_version": bundle.get("version", "unknown"),
    }


class RiskModelService:
    """
    All-in-one service wrapper for FastAPI startup lifespan:
    loads `BAAI/bge-m3` once + `risk_model_bundle_v2.joblib` once, and exposes
    both `encode()` (for pgvector/Campaign Engine) and `predict_risk()`.
    """

    def __init__(
        self,
        bundle_path: str,
        model_name: str = "BAAI/bge-m3",
        device: str = "cpu",
        max_length: int = 512,
        llm_review_low: float = DEFAULT_LLM_REVIEW_LOW,
        high_conf_threshold: float = DEFAULT_HIGH_CONF_THRESHOLD,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.bundle = load_risk_bundle(bundle_path)
        self.llm_review_low = float(llm_review_low)
        self.high_conf_threshold = float(high_conf_threshold)

        self.embedder = SentenceTransformer(model_name, device=device)
        self.embedder.max_seq_length = max_length

    def encode(self, text: str, already_sanitized: bool = False) -> Tuple[str, np.ndarray]:
        clean = str(text) if already_sanitized else sanitize_pii(text)
        emb = self.embedder.encode(
            [clean],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        return clean, emb[0]

    def predict_risk(self, text: str) -> Dict[str, Any]:
        clean, emb = self.encode(text, already_sanitized=False)
        res = predict_risk_from_embedding(
            text=clean,
            embedding=emb,
            bundle=self.bundle,
            llm_review_low=self.llm_review_low,
            high_conf_threshold=self.high_conf_threshold,
            already_sanitized=True,
        )
        res["embedding"] = emb  # Reuse directly for pgvector / Campaign Engine
        return res


class LoRARiskModelService:
    """
    Production service wrapper for `DEC-013` (`BAAI/bge-m3` + LoRA V4 adapter).

    Uses `merge_and_unload()` at startup (default) so every `/check` runs in
    1 SINGLE forward pass (`output_hidden_states=True`, 0% LoRA CPU overhead),
    returning BOTH:
      - Calibrated scam risk % + 3-zone routing + Safety Guardrail, AND
      - 1024-dim L2-normalized `[CLS]` embedding for `pgvector` / Campaign Engine.
    """

    def __init__(
        self,
        adapter_dir: str,
        model_name: str = "BAAI/bge-m3",
        device: str = "cpu",
        max_length: int = 256,
        merge_adapter: bool = True,
        llm_review_low: float = DEFAULT_LLM_REVIEW_LOW,
        high_conf_threshold: float = DEFAULT_HIGH_CONF_THRESHOLD,
    ) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not os.path.isdir(adapter_dir):
            raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_dir}")

        cal_path = os.path.join(adapter_dir, "calibrator.joblib")
        cal_bundle = load_risk_bundle(cal_path)
        self.calibrator = cal_bundle["calibrator"]
        self.operating_threshold = float(cal_bundle.get("threshold", 0.61))
        self.model_version = str(cal_bundle.get("version", "4.0.0-lora"))

        self.device = device
        self.max_length = int(max_length)
        self.llm_review_low = float(llm_review_low)
        self.high_conf_threshold = float(high_conf_threshold)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        base_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
        peft_model = PeftModel.from_pretrained(base_model, adapter_dir)
        self.model = peft_model.merge_and_unload() if merge_adapter else peft_model
        self.model.to(self.device)
        self.model.eval()
        self._torch = torch

    def predict_risk(self, text: str, already_sanitized: bool = False) -> Dict[str, Any]:
        torch = self._torch
        clean = str(text) if already_sanitized else sanitize_pii(text)
        enc = self.tokenizer(
            [clean],
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            out = self.model(**enc, output_hidden_states=True)
            raw_prob = float(torch.softmax(out.logits, dim=-1)[0, 1].cpu().item())
            cls_vec = out.hidden_states[-1][0, 0, :].float()
            cls_vec = torch.nn.functional.normalize(cls_vec, p=2, dim=0)
            emb = cls_vec.cpu().numpy().astype(np.float32)

        cal_prob = float(self.calibrator.transform(np.array([raw_prob], dtype=float))[0])
        cal_prob = float(np.clip(cal_prob, 0.0, 1.0))
        risk_pct = round(cal_prob * 100.0, 2)

        (
            result_level,
            needs_llm,
            confidence_band,
            guardrail_triggered,
            guardrail_reasons,
            psa_routed,
        ) = _route_risk_decision(clean, cal_prob, self.llm_review_low, self.high_conf_threshold)

        return {
            "sanitized_text": clean,
            "raw_probability": round(raw_prob, 6),
            "risk_probability": round(cal_prob, 6),
            "risk_percent": risk_pct,
            "result_level": result_level,
            "needs_llm_review": needs_llm,
            "confidence_band": confidence_band,
            "guardrail_triggered": guardrail_triggered,
            "guardrail_reasons": guardrail_reasons,
            "psa_routed": psa_routed,
            "model_version": self.model_version,
            "embedding": emb,  # 1024-dim L2-normalized [CLS] for pgvector / Campaign Engine
        }

    def encode(self, text: str, already_sanitized: bool = False) -> Tuple[str, np.ndarray]:
        res = self.predict_risk(text, already_sanitized=already_sanitized)
        return res["sanitized_text"], res["embedding"]
