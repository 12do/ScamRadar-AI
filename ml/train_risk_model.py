#!/usr/bin/env python3
"""
V2 Modular Training, Ablation, Calibration, Evaluation & Export Pipeline for
Scam Radar Binary Risk % Model (DEC-010: Frozen BAAI/bge-m3 + Calibrated Binary Classifier).

V2 Upgrades (grounded in V1 Kaggle experimental findings):
1. 100% unaccented Vietnamese augmentation (Option 1C) on train_vi_only, ViSpamReviews,
   and optional team hard negatives to fix the V1 unaccented Recall@1%FPR drop (0.87 -> 0.54).
2. Drops native EN P1 datasets by default (V1 ablation proved EN P1 degraded VI composite).
3. Adds train-only 5-fold OOF internal hard-negative mining (1.5x boost tested in ablation).
4. Multi-view validation selection across val_vi, val_vi_realistic, AND val_vi_no_diacritics.
5. Fair tabular feature scaling (tabular_scale=0.15) to match L2-normalized bge-m3 norms.
6. Low-FPR-aware operating threshold (>= 0.40 floor) with 3-zone risk mapping.

Usage (Kaggle / GPU):
    python ml/train_risk_model.py \
        --data-dir data_processed/text \
        --output-dir artifacts/risk_model_v2 \
        --cache-dir cache/embeddings_v2 \
        --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import (  # noqa: E402
    FEATURE_NAMES,
    CentroidSimilarityTransformer,
    augment_tag_perturbation,
    augment_unaccented_only,
    build_robustness_eval_views,
    extract_features_batch,
    sanitize_pii,
)

SEED = 42
MODEL_NAME = "BAAI/bge-m3"


def set_global_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# 1. Data Loading & Validation
# ---------------------------------------------------------------------------
def load_csv_rows(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_optional_csv(path: Optional[str]) -> List[Dict[str, str]]:
    if not path or not os.path.exists(path):
        return []
    rows = load_csv_rows(path)
    return [
        r
        for r in rows
        if (r.get("text") or "").strip() and str(r.get("label", "")).strip() in ("0", "1")
    ]


def norm_key(s: str) -> str:
    return " ".join((s or "").strip().lower().split())


def assert_zero_leakage(
    train_texts: Sequence[str], val_texts: Sequence[str], test_texts: Sequence[str]
) -> None:
    tr = {norm_key(t) for t in train_texts}
    va = {norm_key(t) for t in val_texts}
    te = {norm_key(t) for t in test_texts}
    assert len(tr & va) == 0, f"Leakage detected: {len(tr & va)} rows overlap train & val"
    assert len(tr & te) == 0, f"Leakage detected: {len(tr & te)} rows overlap train & test"
    assert len(va & te) == 0, f"Leakage detected: {len(va & te)} rows overlap val & test"


# ---------------------------------------------------------------------------
# 2. Embedding Extraction (BAAI/bge-m3 or Smoke-Test Pseudo-Embeddings)
# ---------------------------------------------------------------------------
class EmbeddingBackend:
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str = "auto",
        batch_size: int = 64,
        max_length: int = 512,
        cache_dir: Optional[str] = None,
        smoke_test: bool = False,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.cache_dir = cache_dir
        self.smoke_test = smoke_test
        self.device = self._resolve_device(device)
        self._model = None
        self._smoke_vectorizer = None
        self._smoke_svd = None

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def fit_smoke_encoder(self, corpus: Sequence[str]) -> None:
        self._smoke_vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
        mat = self._smoke_vectorizer.fit_transform(corpus)
        n_comp = min(64, max(2, mat.shape[1] - 1))
        self._smoke_svd = TruncatedSVD(n_components=n_comp, random_state=SEED)
        self._smoke_svd.fit(mat)

    def _load_real_model(self) -> Any:
        if self._model is not None:
            return self._model
        from sentence_transformers import SentenceTransformer

        model_kwargs = {}
        if self.device == "cuda":
            try:
                import torch

                model_kwargs["torch_dtype"] = torch.float16
            except ImportError:
                pass
        print(f"[Embedder] Loading {self.model_name} on {self.device}...")
        self._model = SentenceTransformer(
            self.model_name,
            device=self.device,
            model_kwargs=model_kwargs if model_kwargs else None,
        )
        self._model.max_seq_length = self.max_length
        return self._model

    def encode(self, texts: Sequence[str], cache_key: Optional[str] = None) -> np.ndarray:
        if len(texts) == 0:
            return np.zeros((0, 64 if self.smoke_test else 1024), dtype=np.float32)

        if cache_key and self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
            suffix = "smoke" if self.smoke_test else "bgem3_v2"
            cache_path = os.path.join(self.cache_dir, f"{cache_key}_{suffix}.npy")
            if os.path.exists(cache_path):
                arr = np.load(cache_path)
                if arr.shape[0] == len(texts):
                    print(f"[Embedder] Loaded cached {cache_key} ({arr.shape})")
                    return arr.astype(np.float32)

        if self.smoke_test:
            mat = self._smoke_vectorizer.transform(texts)
            emb = self._smoke_svd.transform(mat).astype(np.float32)
            norms = np.linalg.norm(emb, axis=-1, keepdims=True)
            emb = emb / np.where(norms == 0, 1.0, norms)
        else:
            model = self._load_real_model()
            emb = model.encode(
                list(texts),
                batch_size=self.batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32)

        if cache_key and self.cache_dir:
            np.save(cache_path, emb)
        return emb


# ---------------------------------------------------------------------------
# 3. Metrics, Multi-View Composite, Thresholding & Bootstrap CI
# ---------------------------------------------------------------------------
def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def recall_at_max_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float) -> Tuple[float, float]:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    valid = np.where(fpr <= max_fpr)[0]
    if len(valid) == 0:
        return 0.0, 1.0
    idx = valid[-1]
    return float(tpr[idx]), float(thresholds[idx])


def find_operating_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_thr: float = 0.40,
    max_fpr: float = 0.04,
) -> float:
    """
    V2 low-FPR-aware threshold selection:
    Maximizes Macro-F1 among thresholds >= min_thr that keep FPR <= max_fpr.
    Falls back to best Macro-F1 >= min_thr if no threshold satisfies max_fpr.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    neg_mask = yt == 0
    best_thr_constrained, best_f1_constrained = None, -1.0
    best_thr_fallback, best_f1_fallback = min_thr, -1.0

    for thr in np.linspace(min_thr, 0.85, 46):
        pred = (yp >= thr).astype(int)
        f1 = float(f1_score(yt, pred, average="macro", zero_division=0))
        fpr = float(pred[neg_mask].mean()) if neg_mask.any() else 0.0
        if f1 > best_f1_fallback:
            best_f1_fallback, best_thr_fallback = f1, float(thr)
        if fpr <= max_fpr and f1 > best_f1_constrained:
            best_f1_constrained, best_thr_constrained = f1, float(thr)

    return float(best_thr_constrained if best_thr_constrained is not None else best_thr_fallback)


def evaluate_predictions(
    y_true: Sequence[int], y_prob: Sequence[float], threshold: float = 0.45
) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    pred = (yp >= threshold).astype(int)
    neg_mask = yt == 0
    rec_1, thr_1 = recall_at_max_fpr(yt, yp, 0.01)
    rec_2, thr_2 = recall_at_max_fpr(yt, yp, 0.02)
    rec_5, thr_5 = recall_at_max_fpr(yt, yp, 0.05)
    return {
        "threshold": float(threshold),
        "fpr_at_threshold": float(pred[neg_mask].mean()) if neg_mask.any() else 0.0,
        "macro_f1": float(f1_score(yt, pred, average="macro", zero_division=0)),
        "scam_f1": float(f1_score(yt, pred, pos_label=1, zero_division=0)),
        "scam_precision": float(precision_score(yt, pred, pos_label=1, zero_division=0)),
        "scam_recall": float(recall_score(yt, pred, pos_label=1, zero_division=0)),
        "pr_auc": float(average_precision_score(yt, yp)),
        "roc_auc": float(roc_auc_score(yt, yp)),
        "brier": float(brier_score_loss(yt, yp)),
        "ece": compute_ece(yt, yp, n_bins=10),
        "recall_at_1pct_fpr": rec_1,
        "thr_at_1pct_fpr": thr_1,
        "recall_at_2pct_fpr": rec_2,
        "thr_at_2pct_fpr": thr_2,
        "recall_at_5pct_fpr": rec_5,
        "thr_at_5pct_fpr": thr_5,
    }


def multi_view_composite(
    m_orig: Dict[str, float], m_real: Dict[str, float], m_noacc: Dict[str, float]
) -> float:
    """V2 selection metric balancing original, realistic detagged, and unaccented VI."""
    s_orig = 0.5 * (m_orig["pr_auc"] + m_orig["macro_f1"])
    s_real = 0.5 * (m_real["pr_auc"] + m_real["macro_f1"])
    s_noacc = 0.5 * (m_noacc["pr_auc"] + m_noacc["macro_f1"])
    return float(0.40 * s_orig + 0.35 * s_real + 0.25 * s_noacc)


def bootstrap_ci(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float,
    n_boot: int = 1000,
    seed: int = SEED,
) -> Dict[str, Dict[str, float]]:
    rng = np.random.RandomState(seed)
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    n = len(yt)
    keys = ["macro_f1", "pr_auc", "brier", "recall_at_1pct_fpr", "recall_at_2pct_fpr", "recall_at_5pct_fpr"]
    samples: Dict[str, List[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        if len(np.unique(yt[idx])) < 2:
            continue
        m = evaluate_predictions(yt[idx], yp[idx], threshold=threshold)
        for k in keys:
            samples[k].append(m[k])
    return {
        k: {
            "mean": float(np.mean(v)),
            "ci95_low": float(np.percentile(v, 2.5)),
            "ci95_high": float(np.percentile(v, 97.5)),
        }
        for k, v in samples.items()
    }


# ---------------------------------------------------------------------------
# 4. Calibrators & Classifiers
# ---------------------------------------------------------------------------
class ProbabilityCalibrator:
    def __init__(self, method: str = "platt") -> None:
        self.method = method
        self._model: Any = None

    @staticmethod
    def _to_logit(p: np.ndarray) -> np.ndarray:
        p_clip = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
        return np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        if self.method == "none":
            return self
        if self.method == "platt":
            lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
            lr.fit(self._to_logit(probs), np.asarray(y_true, dtype=int))
            self._model = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(np.asarray(probs, dtype=float), np.asarray(y_true, dtype=float))
            self._model = iso
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        p = np.asarray(probs, dtype=float)
        if self.method == "none" or self._model is None:
            return np.clip(p, 0.0, 1.0)
        if self.method == "platt":
            return self._model.predict_proba(self._to_logit(p))[:, 1]
        return np.clip(self._model.predict(p), 0.0, 1.0)


class TorchMLPClassifier:
    def __init__(
        self,
        input_dim: int,
        hidden_dims: Tuple[int, int] = (256, 64),
        dropout: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        epochs: int = 40,
        batch_size: int = 128,
        patience: int = 7,
        seed: int = SEED,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.seed = seed
        self.state_dict_: Optional[Dict[str, Any]] = None
        self._fallback_sklearn = None

    def _build_net(self):
        import torch.nn as nn

        h1, h2 = self.hidden_dims
        return nn.Sequential(
            nn.Linear(self.input_dim, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(h2, 1),
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "TorchMLPClassifier":
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset
        except ImportError:
            from sklearn.neural_network import MLPClassifier

            clf = MLPClassifier(
                hidden_layer_sizes=self.hidden_dims,
                alpha=self.weight_decay,
                max_iter=200,
                early_stopping=True,
                random_state=self.seed,
            )
            clf.fit(X_train, y_train)
            self._fallback_sklearn = clf
            return self

        set_global_seed(self.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = self._build_net().to(device)

        X_tr_t = torch.tensor(X_train, dtype=torch.float32)
        y_tr_t = torch.tensor(y_train, dtype=torch.float32)
        w_tr_t = (
            torch.ones_like(y_tr_t)
            if sample_weight is None
            else torch.tensor(sample_weight, dtype=torch.float32)
        )
        pos_cnt = float(np.sum(y_train == 1))
        neg_cnt = float(np.sum(y_train == 0))
        pos_weight = torch.tensor([min(3.0, max(1.0, neg_cnt / max(pos_cnt, 1.0)))], device=device)

        loader = DataLoader(TensorDataset(X_tr_t, y_tr_t, w_tr_t), batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)

        best_val_loss, best_state, wait = float("inf"), None, 0
        X_va_t = torch.tensor(X_val, dtype=torch.float32, device=device) if X_val is not None else None
        y_va_t = torch.tensor(y_val, dtype=torch.float32, device=device) if y_val is not None else None
        val_bce = nn.BCEWithLogitsLoss()

        for _ in range(self.epochs):
            net.train()
            for xb, yb, wb in loader:
                xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
                opt.zero_grad()
                loss = (bce(net(xb).squeeze(-1), yb) * wb).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()
            if X_va_t is not None and y_va_t is not None:
                net.eval()
                with torch.no_grad():
                    v_loss = float(val_bce(net(X_va_t).squeeze(-1), y_va_t).item())
                if v_loss < best_val_loss - 1e-4:
                    best_val_loss = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    wait = 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
        self.state_dict_ = best_state or {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._fallback_sklearn is not None:
            return self._fallback_sklearn.predict_proba(X)
        import torch

        net = self._build_net()
        net.load_state_dict(self.state_dict_)
        net.eval()
        with torch.no_grad():
            p1 = torch.sigmoid(net(torch.tensor(X, dtype=torch.float32)).squeeze(-1)).numpy()
        return np.column_stack([1.0 - p1, p1])


class LGBMWrapper:
    def __init__(self, emb_dim: int, svd_dim: int = 128, seed: int = SEED) -> None:
        self.emb_dim = emb_dim
        self.svd_dim = min(svd_dim, max(8, emb_dim - 1))
        self.seed = seed
        self.svd_: Optional[TruncatedSVD] = None
        self.model_: Any = None

    def _transform_x(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        emb, extra = X[:, : self.emb_dim], X[:, self.emb_dim :]
        if fit:
            self.svd_ = TruncatedSVD(n_components=self.svd_dim, random_state=self.seed)
            emb_red = self.svd_.fit_transform(emb)
        else:
            emb_red = self.svd_.transform(emb)
        return np.hstack([emb_red, extra]).astype(np.float32) if extra.shape[1] > 0 else emb_red.astype(np.float32)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "LGBMWrapper":
        import lightgbm as lgb

        X_tr = self._transform_x(X_train, fit=True)
        model = lgb.LGBMClassifier(
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=31,
            max_depth=6,
            min_child_samples=25,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=2.0,
            class_weight="balanced",
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )
        if X_val is not None and y_val is not None:
            model.fit(
                X_tr,
                y_train,
                sample_weight=sample_weight,
                eval_set=[(self._transform_x(X_val), y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
            )
        else:
            model.fit(X_tr, y_train, sample_weight=sample_weight)
        self.model_ = model
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(self._transform_x(X))


# ---------------------------------------------------------------------------
# 5. Feature Matrix Assembler (V2: Balanced Tabular Scaling)
# ---------------------------------------------------------------------------
@dataclass
class FeaturePipelineState:
    use_eng_features: bool
    use_centroid_features: bool
    tabular_scale: float = 0.15
    eng_scaler: Optional[StandardScaler] = None
    centroid_tf: Optional[CentroidSimilarityTransformer] = None
    centroid_scaler: Optional[StandardScaler] = None

    def fit_transform(self, emb: np.ndarray, texts: Sequence[str], y: Sequence[int]) -> np.ndarray:
        blocks = [np.asarray(emb, dtype=np.float32)]
        if self.use_eng_features:
            raw_eng = extract_features_batch(texts, apply_sanitize=False)
            self.eng_scaler = StandardScaler()
            scaled_eng = self.eng_scaler.fit_transform(raw_eng) * self.tabular_scale
            blocks.append(scaled_eng.astype(np.float32))
        if self.use_centroid_features:
            self.centroid_tf = CentroidSimilarityTransformer().fit(emb, y)
            raw_cent = self.centroid_tf.transform(emb)
            self.centroid_scaler = StandardScaler()
            scaled_cent = self.centroid_scaler.fit_transform(raw_cent) * self.tabular_scale
            blocks.append(scaled_cent.astype(np.float32))
        return np.hstack(blocks).astype(np.float32)

    def transform(
        self, emb: np.ndarray, texts: Sequence[str], apply_sanitize: bool = False
    ) -> np.ndarray:
        blocks = [np.asarray(emb, dtype=np.float32)]
        if self.use_eng_features and self.eng_scaler is not None:
            raw_eng = extract_features_batch(texts, apply_sanitize=apply_sanitize)
            scaled_eng = self.eng_scaler.transform(raw_eng) * self.tabular_scale
            blocks.append(scaled_eng.astype(np.float32))
        if (
            self.use_centroid_features
            and self.centroid_tf is not None
            and self.centroid_scaler is not None
        ):
            raw_cent = self.centroid_tf.transform(emb)
            scaled_cent = self.centroid_scaler.transform(raw_cent) * self.tabular_scale
            blocks.append(scaled_cent.astype(np.float32))
        return np.hstack(blocks).astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Inference Helper (Reusable in FastAPI Backend)
# ---------------------------------------------------------------------------
def predict_risk(
    text: str,
    embed_fn: Callable[[Sequence[str]], np.ndarray],
    bundle: Dict[str, Any],
) -> Dict[str, Any]:
    clean_text = sanitize_pii(text)
    emb = np.asarray(embed_fn([clean_text]), dtype=np.float32)
    feat_pipe: FeaturePipelineState = bundle["feature_pipeline"]
    X = feat_pipe.transform(emb, [clean_text], apply_sanitize=False)

    models: List[Tuple[str, Any, float]] = bundle["models"]
    raw_prob = sum(float(clf.predict_proba(X)[0, 1]) * w for _, clf, w in models) / max(
        sum(w for _, _, w in models), 1e-12
    )
    calibrator: ProbabilityCalibrator = bundle["calibrator"]
    cal_prob = float(calibrator.transform(np.array([raw_prob]))[0])
    risk_pct = round(cal_prob * 100.0, 2)

    thr_risk = float(bundle["thresholds"]["potential_risk_threshold"])
    high_conf = float(bundle["thresholds"]["high_confidence_threshold"])

    return {
        "sanitized_text": clean_text,
        "risk_probability": cal_prob,
        "risk_percent": risk_pct,
        "result_level": "Potential Risk" if cal_prob >= thr_risk else "No Warning Data Found",
        "needs_llm_review": bool(thr_risk <= cal_prob < high_conf),
    }


# ---------------------------------------------------------------------------
# 7. Main V2 Experiment Orchestrator
# ---------------------------------------------------------------------------
def tune_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sw_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
) -> Tuple[LogisticRegression, float, Dict[str, Any]]:
    best_clf, best_score, best_cfg = None, -1.0, {}
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        for cw in (None, "balanced"):
            clf = LogisticRegression(
                C=C, class_weight=cw, max_iter=1000, solver="lbfgs", random_state=SEED
            )
            clf.fit(X_tr, y_tr, sample_weight=sw_tr)
            score = average_precision_score(y_va, clf.predict_proba(X_va)[:, 1])
            if score > best_score:
                best_score, best_clf, best_cfg = float(score), clf, {"C": C, "class_weight": cw}
    assert best_clf is not None
    return best_clf, best_score, best_cfg


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    set_global_seed(SEED)
    t0 = time.time()
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load Vietnamese-only cleaned splits (EN P1 dropped in V2 per V1 ablation evidence)
    train_vi_rows = load_csv_rows(os.path.join(args.data_dir, "train_vi_only.csv"))
    val_vi_rows = load_csv_rows(os.path.join(args.data_dir, "val_vi.csv"))
    test_vi_rows = load_csv_rows(os.path.join(args.data_dir, "test_vi_internal.csv"))
    vispam_rows = load_csv_rows(os.path.join(args.data_dir, "train_aux_vi_vispam.csv"))

    hard_neg_rows = load_optional_csv(args.hard_negatives_csv)
    manual_test_rows = load_optional_csv(args.manual_test_csv)

    train_vi_texts = [r["text"] for r in train_vi_rows]
    train_vi_y = np.array([int(r["label"]) for r in train_vi_rows], dtype=int)
    val_vi_texts = [r["text"] for r in val_vi_rows]
    val_vi_y = np.array([int(r["label"]) for r in val_vi_rows], dtype=int)
    test_vi_texts = [r["text"] for r in test_vi_rows]
    test_vi_y = np.array([int(r["label"]) for r in test_vi_rows], dtype=int)
    vispam_texts = [r["text"] for r in vispam_rows]
    vispam_y = np.array([int(r["label"]) for r in vispam_rows], dtype=int)

    assert_zero_leakage(train_vi_texts + vispam_texts, val_vi_texts, test_vi_texts)

    # V2 Option 1C: 100% detagged + 100% unaccented on train_vi_only
    aug_texts, aug_y_list, aug_types = augment_tag_perturbation(
        train_vi_texts, train_vi_y, seed=SEED, include_unaccented_prob=1.0
    )
    detag_texts = [t for t, k in zip(aug_texts, aug_types) if k == "detagged"]
    detag_y = np.array([y for y, k in zip(aug_y_list, aug_types) if k == "detagged"], dtype=int)
    unacc_texts = [t for t, k in zip(aug_texts, aug_types) if k == "unaccented"]
    unacc_y = np.array([y for y, k in zip(aug_y_list, aug_types) if k == "unaccented"], dtype=int)

    # Unaccented variants for ViSpamReviews (train-only)
    vispam_unacc_texts, vispam_unacc_y_list = augment_unaccented_only(vispam_texts, vispam_y)
    vispam_unacc_y = np.array(vispam_unacc_y_list, dtype=int)

    val_views = build_robustness_eval_views(val_vi_texts, seed=SEED)
    test_views = build_robustness_eval_views(test_vi_texts, seed=SEED + 1)

    print(
        f"[V2 Data] train_vi={len(train_vi_texts)}, detagged={len(detag_texts)}, "
        f"unaccented={len(unacc_texts)}, vispam={len(vispam_texts)}, "
        f"vispam_unacc={len(vispam_unacc_texts)}, team_hard_neg={len(hard_neg_rows)}, "
        f"manual_test={len(manual_test_rows)}"
    )

    # 2. Embeddings
    embedder = EmbeddingBackend(
        model_name=MODEL_NAME,
        device=args.device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        cache_dir=args.cache_dir,
        smoke_test=args.smoke_test,
    )
    if args.smoke_test:
        embedder.fit_smoke_encoder(train_vi_texts + detag_texts + unacc_texts + vispam_texts)

    emb_tr_vi = embedder.encode(train_vi_texts, cache_key="train_vi_only")
    emb_detag = embedder.encode(detag_texts, cache_key="train_vi_detagged")
    emb_unacc = embedder.encode(unacc_texts, cache_key="train_vi_unaccented")
    emb_vispam = embedder.encode(vispam_texts, cache_key="train_vispam")
    emb_vispam_unacc = embedder.encode(vispam_unacc_texts, cache_key="train_vispam_unaccented")
    emb_val = embedder.encode(val_vi_texts, cache_key="val_vi")
    emb_val_real = embedder.encode(val_views["realistic_detagged"], cache_key="val_vi_realistic")
    emb_val_noacc = embedder.encode(val_views["no_diacritics"], cache_key="val_vi_no_diacritics")
    emb_test = embedder.encode(test_vi_texts, cache_key="test_vi_internal")
    emb_test_real = embedder.encode(test_views["realistic_detagged"], cache_key="test_vi_realistic")
    emb_test_noacc = embedder.encode(test_views["no_diacritics"], cache_key="test_vi_no_diacritics")

    # Train-only 5-fold OOF internal hard-negative identification on train_vi_only
    oof_vi_p = np.zeros(len(train_vi_y), dtype=float)
    for tr_i, va_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(emb_tr_vi, train_vi_y):
        f_lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
        f_lr.fit(emb_tr_vi[tr_i], train_vi_y[tr_i])
        oof_vi_p[va_i] = f_lr.predict_proba(emb_tr_vi[va_i])[:, 1]
    internal_hn_mask_vi = (train_vi_y == 0) & (oof_vi_p >= 0.25)
    print(f"[V2 Internal HN Mining] Found {int(internal_hn_mask_vi.sum())} hard-negative normal rows in train_vi_only.")

    # Assemble full Vietnamese training pool
    pool_texts = list(train_vi_texts) + detag_texts + unacc_texts + vispam_texts + vispam_unacc_texts
    pool_y = np.concatenate([train_vi_y, detag_y, unacc_y, vispam_y, vispam_unacc_y])
    pool_sources = (
        ["p0_vi"] * len(train_vi_texts)
        + ["p0_vi_detagged"] * len(detag_texts)
        + ["p0_vi_unaccented"] * len(unacc_texts)
        + ["vispam"] * len(vispam_texts)
        + ["vispam_unaccented"] * len(vispam_unacc_texts)
    )
    pool_emb = np.vstack([emb_tr_vi, emb_detag, emb_unacc, emb_vispam, emb_vispam_unacc])
    pool_is_internal_hn = np.concatenate(
        [internal_hn_mask_vi, np.zeros(len(pool_y) - len(train_vi_y), dtype=bool)]
    )

    if hard_neg_rows:
        hn_texts = [sanitize_pii(r["text"]) for r in hard_neg_rows]
        hn_y = np.array([int(r["label"]) for r in hard_neg_rows], dtype=int)
        hn_unacc_texts, hn_unacc_y_list = augment_unaccented_only(hn_texts, hn_y)
        hn_unacc_y = np.array(hn_unacc_y_list, dtype=int)
        emb_hn = embedder.encode(hn_texts, cache_key="team_hard_negatives")
        emb_hn_unacc = embedder.encode(hn_unacc_texts, cache_key="team_hard_negatives_unacc")

        pool_texts.extend(hn_texts + hn_unacc_texts)
        pool_y = np.concatenate([pool_y, hn_y, hn_unacc_y])
        pool_sources.extend(
            ["team_hard_negative"] * len(hn_texts) + ["team_hn_unaccented"] * len(hn_unacc_texts)
        )
        pool_emb = np.vstack([pool_emb, emb_hn, emb_hn_unacc])
        pool_is_internal_hn = np.concatenate(
            [pool_is_internal_hn, np.zeros(len(hn_texts) + len(hn_unacc_texts), dtype=bool)]
        )

    pool_sources_arr = np.array(pool_sources)

    report: Dict[str, Any] = {
        "version": "2.0.0",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke_test": bool(args.smoke_test),
        "model_backbone": "smoke_tfidf_svd64" if args.smoke_test else MODEL_NAME,
        "experiments": {},
    }

    # 3. Stage 2 — V2 Vietnamese Data Ablation & Weighting
    ablation_configs: List[Tuple[str, Dict[str, float], float]] = [
        ("V2_0_vi_only", {"p0_vi": 1.0}, 1.0),
        ("V2_1_vi_1C_full", {"p0_vi": 1.0, "p0_vi_detagged": 0.7, "p0_vi_unaccented": 0.8}, 1.0),
        (
            "V2_2_vi_1C_vispam",
            {"p0_vi": 1.0, "p0_vi_detagged": 0.7, "p0_vi_unaccented": 0.8, "vispam": 0.3, "vispam_unaccented": 0.25},
            1.0,
        ),
        (
            "V2_3_vi_1C_vispam_high_unacc",
            {"p0_vi": 1.0, "p0_vi_detagged": 0.8, "p0_vi_unaccented": 1.0, "vispam": 0.3, "vispam_unaccented": 0.3},
            1.0,
        ),
        (
            "V2_4_vi_1C_vispam_hn_boost",
            {"p0_vi": 1.0, "p0_vi_detagged": 0.8, "p0_vi_unaccented": 1.0, "vispam": 0.3, "vispam_unaccented": 0.3},
            1.5,
        ),
    ]

    data_results: Dict[str, Any] = {}
    best_data_name, best_w_map, best_hn_boost, best_data_score = "V2_0_vi_only", {"p0_vi": 1.0}, 1.0, -1.0

    for cfg_name, src_w, hn_boost in ablation_configs:
        w_map = dict(src_w)
        if hard_neg_rows:
            w_map["team_hard_negative"] = 2.0
            w_map["team_hn_unaccented"] = 1.5
        mask = np.array([s in w_map for s in pool_sources_arr], dtype=bool)
        sw = np.array([w_map[s] for s in pool_sources_arr[mask]], dtype=np.float32)
        if hn_boost > 1.0:
            sw[pool_is_internal_hn[mask]] *= hn_boost

        clf, _, lr_cfg = tune_logreg(pool_emb[mask], pool_y[mask], sw, emb_val, val_vi_y)
        p_va = clf.predict_proba(emb_val)[:, 1]
        p_real = clf.predict_proba(emb_val_real)[:, 1]
        p_noacc = clf.predict_proba(emb_val_noacc)[:, 1]
        thr = find_operating_threshold(val_vi_y, p_va)
        m_va = evaluate_predictions(val_vi_y, p_va, thr)
        m_real = evaluate_predictions(val_vi_y, p_real, thr)
        m_noacc = evaluate_predictions(val_vi_y, p_noacc, thr)
        comp = multi_view_composite(m_va, m_real, m_noacc)

        data_results[cfg_name] = {
            "weights": w_map,
            "internal_hn_boost": hn_boost,
            "n_train": int(mask.sum()),
            "val_vi": m_va,
            "val_vi_realistic": m_real,
            "val_vi_no_diacritics": m_noacc,
            "composite_3view": comp,
        }
        print(
            f"[V2 Data {cfg_name}] n={int(mask.sum())} | val_F1={m_va['macro_f1']:.4f} | "
            f"real_F1={m_real['macro_f1']:.4f} | noacc_F1={m_noacc['macro_f1']:.4f} "
            f"noacc_R@1%={m_noacc['recall_at_1pct_fpr']:.4f} | comp3={comp:.4f}"
        )
        if comp > best_data_score:
            best_data_score, best_data_name, best_w_map, best_hn_boost = comp, cfg_name, w_map, hn_boost

    report["experiments"]["stage2_data_ablation"] = data_results
    report["selected_data_config"] = best_data_name

    sel_mask = np.array([s in best_w_map for s in pool_sources_arr], dtype=bool)
    sel_texts = [t for t, m in zip(pool_texts, sel_mask) if m]
    sel_emb = pool_emb[sel_mask]
    sel_y = pool_y[sel_mask]
    sel_sw = np.array([best_w_map[s] for s in pool_sources_arr[sel_mask]], dtype=np.float32)
    if best_hn_boost > 1.0:
        sel_sw[pool_is_internal_hn[sel_mask]] *= best_hn_boost

    # 4. Stage 3 — Feature Ablation (with balanced tabular_scale=0.15)
    fe_results: Dict[str, Any] = {}
    best_fe_name, best_fe_flags, best_fe_score = "FE0_bge_only", (False, False), -1.0
    for fe_name, use_eng, use_cent in [
        ("FE0_bge_only", False, False),
        ("FE1_bge_plus_eng20_scaled", True, False),
        ("FE2_bge_plus_eng20_cent3_scaled", True, True),
    ]:
        fp = FeaturePipelineState(use_eng_features=use_eng, use_centroid_features=use_cent, tabular_scale=0.15)
        X_tr = fp.fit_transform(sel_emb, sel_texts, sel_y)
        X_va = fp.transform(emb_val, val_vi_texts)
        X_va_r = fp.transform(emb_val_real, val_views["realistic_detagged"])
        X_va_n = fp.transform(emb_val_noacc, val_views["no_diacritics"])
        clf, _, _ = tune_logreg(X_tr, sel_y, sel_sw, X_va, val_vi_y)
        p_va = clf.predict_proba(X_va)[:, 1]
        thr = find_operating_threshold(val_vi_y, p_va)
        m_va = evaluate_predictions(val_vi_y, p_va, thr)
        m_r = evaluate_predictions(val_vi_y, clf.predict_proba(X_va_r)[:, 1], thr)
        m_n = evaluate_predictions(val_vi_y, clf.predict_proba(X_va_n)[:, 1], thr)
        comp = multi_view_composite(m_va, m_r, m_n)
        fe_results[fe_name] = {"dim": int(X_tr.shape[1]), "val_vi": m_va, "val_vi_no_diacritics": m_n, "composite_3view": comp}
        if comp > best_fe_score:
            best_fe_score, best_fe_name, best_fe_flags = comp, fe_name, (use_eng, use_cent)

    report["experiments"]["stage3_feature_ablation"] = fe_results
    report["selected_feature_config"] = best_fe_name

    final_fp = FeaturePipelineState(
        use_eng_features=best_fe_flags[0], use_centroid_features=best_fe_flags[1], tabular_scale=0.15
    )
    X_tr_f = final_fp.fit_transform(sel_emb, sel_texts, sel_y)
    X_va_f = final_fp.transform(emb_val, val_vi_texts)
    X_va_r_f = final_fp.transform(emb_val_real, val_views["realistic_detagged"])
    X_va_n_f = final_fp.transform(emb_val_noacc, val_views["no_diacritics"])
    X_te_f = final_fp.transform(emb_test, test_vi_texts)
    X_te_r_f = final_fp.transform(emb_test_real, test_views["realistic_detagged"])
    X_te_n_f = final_fp.transform(emb_test_noacc, test_views["no_diacritics"])

    # 5. Stage 4 — Architecture Comparison
    lr_clf, _, lr_cfg = tune_logreg(X_tr_f, sel_y, sel_sw, X_va_f, val_vi_y)
    mlp_clf = TorchMLPClassifier(input_dim=X_tr_f.shape[1], seed=SEED).fit(X_tr_f, sel_y, sel_sw, X_va_f, val_vi_y)
    trained: Dict[str, Any] = {"logreg": lr_clf, "mlp": mlp_clf}
    has_lgbm = False
    try:
        import lightgbm  # noqa: F401

        lgbm_clf = LGBMWrapper(emb_dim=sel_emb.shape[1], svd_dim=128, seed=SEED).fit(X_tr_f, sel_y, sel_sw, X_va_f, val_vi_y)
        trained["lgbm"] = lgbm_clf
        has_lgbm = True
    except ImportError:
        pass

    def _pred(X: np.ndarray, arch: str) -> np.ndarray:
        if arch in trained:
            return trained[arch].predict_proba(X)[:, 1]
        if arch == "ens_lr_mlp":
            return 0.5 * trained["logreg"].predict_proba(X)[:, 1] + 0.5 * trained["mlp"].predict_proba(X)[:, 1]
        return (
            0.4 * trained["logreg"].predict_proba(X)[:, 1]
            + 0.4 * trained["mlp"].predict_proba(X)[:, 1]
            + 0.2 * trained["lgbm"].predict_proba(X)[:, 1]
        )

    arch_list = ["logreg", "mlp", "ens_lr_mlp"] + (["lgbm", "ens_lr_mlp_lgbm"] if has_lgbm else [])
    arch_results: Dict[str, Any] = {}
    best_arch, best_arch_score = "logreg", -1.0
    for arch in arch_list:
        p_va = _pred(X_va_f, arch)
        thr = find_operating_threshold(val_vi_y, p_va)
        m_va = evaluate_predictions(val_vi_y, p_va, thr)
        m_r = evaluate_predictions(val_vi_y, _pred(X_va_r_f, arch), thr)
        m_n = evaluate_predictions(val_vi_y, _pred(X_va_n_f, arch), thr)
        comp = multi_view_composite(m_va, m_r, m_n)
        arch_results[arch] = {"val_vi": m_va, "val_vi_realistic": m_r, "val_vi_no_diacritics": m_n, "composite_3view": comp}
        if comp > best_arch_score:
            best_arch_score, best_arch = comp, arch

    report["experiments"]["stage4_architectures"] = arch_results
    report["selected_architecture"] = best_arch

    # 6. Stage 5 — Calibration
    raw_va = _pred(X_va_f, best_arch)
    raw_va_r = _pred(X_va_r_f, best_arch)
    raw_va_n = _pred(X_va_n_f, best_arch)
    vi_mask = pool_sources_arr[sel_mask] == "p0_vi"
    X_vi_tr, y_vi_tr = X_tr_f[vi_mask], sel_y[vi_mask]
    oof_p = np.zeros(len(y_vi_tr), dtype=float)
    for ti, vi in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_vi_tr, y_vi_tr):
        flr = LogisticRegression(C=lr_cfg["C"], class_weight=lr_cfg["class_weight"], max_iter=1000, random_state=SEED)
        flr.fit(X_vi_tr[ti], y_vi_tr[ti])
        oof_p[vi] = flr.predict_proba(X_vi_tr[vi])[:, 1]

    cals = {
        "none": ProbabilityCalibrator("none").fit(raw_va, val_vi_y),
        "platt_oof": ProbabilityCalibrator("platt").fit(oof_p, y_vi_tr),
        "platt_val": ProbabilityCalibrator("platt").fit(raw_va, val_vi_y),
        "isotonic_oof": ProbabilityCalibrator("isotonic").fit(oof_p, y_vi_tr),
        "isotonic_val": ProbabilityCalibrator("isotonic").fit(raw_va, val_vi_y),
    }
    cal_results: Dict[str, Any] = {}
    best_cal_name, best_cal_loss = "platt_val", float("inf")
    for cname, cal in cals.items():
        p_c = cal.transform(raw_va)
        p_r_c = cal.transform(raw_va_r)
        p_n_c = cal.transform(raw_va_n)
        thr_c = find_operating_threshold(val_vi_y, p_c)
        m_v = evaluate_predictions(val_vi_y, p_c, thr_c)
        m_r = evaluate_predictions(val_vi_y, p_r_c, thr_c)
        m_n = evaluate_predictions(val_vi_y, p_n_c, thr_c)
        pen = 0.015 if cname == "isotonic_val" else 0.0
        loss = (m_v["brier"] + m_r["brier"] + m_n["brier"]) / 3.0 + (m_v["ece"] + m_r["ece"] + m_n["ece"]) / 3.0 + pen
        cal_results[cname] = {"val_vi": m_v, "val_vi_no_diacritics": m_n, "selection_loss": float(loss)}
        if loss < best_cal_loss:
            best_cal_loss, best_cal_name = loss, cname

    best_cal = cals[best_cal_name]
    cal_va = best_cal.transform(raw_va)
    final_thr = find_operating_threshold(val_vi_y, cal_va, min_thr=0.40, max_fpr=0.04)

    # 7. Stage 6 — Final 1-Shot Test & Export
    cal_te = best_cal.transform(_pred(X_te_f, best_arch))
    cal_te_r = best_cal.transform(_pred(X_te_r_f, best_arch))
    cal_te_n = best_cal.transform(_pred(X_te_n_f, best_arch))
    test_m = evaluate_predictions(test_vi_y, cal_te, final_thr)
    test_ci = bootstrap_ci(test_vi_y, cal_te, final_thr, n_boot=1000, seed=SEED)

    report["selected_calibration"] = best_cal_name
    report["final_evaluation"] = {
        "operating_threshold": float(final_thr),
        "test_vi_internal": test_m,
        "test_vi_internal_bootstrap_95ci": test_ci,
        "test_vi_realistic_detagged": evaluate_predictions(test_vi_y, cal_te_r, final_thr),
        "test_vi_no_diacritics": evaluate_predictions(test_vi_y, cal_te_n, final_thr),
    }

    if manual_test_rows:
        mt_texts = [sanitize_pii(r["text"]) for r in manual_test_rows]
        mt_y = np.array([int(r["label"]) for r in manual_test_rows], dtype=int)
        emb_mt = embedder.encode(mt_texts, cache_key="optional_manual_test")
        X_mt = final_fp.transform(emb_mt, mt_texts)
        report["final_evaluation"]["optional_manual_test"] = evaluate_predictions(
            mt_y, best_cal.transform(_pred(X_mt, best_arch)), final_thr
        )

    if best_arch in trained:
        bundle_models = [(best_arch, trained[best_arch], 1.0)]
    elif best_arch == "ens_lr_mlp":
        bundle_models = [("logreg", trained["logreg"], 0.5), ("mlp", trained["mlp"], 0.5)]
    else:
        bundle_models = [("logreg", trained["logreg"], 0.4), ("mlp", trained["mlp"], 0.4), ("lgbm", trained["lgbm"], 0.2)]

    bundle = {
        "version": "2.0.0",
        "backbone": report["model_backbone"],
        "selected_data_config": best_data_name,
        "selected_feature_config": best_fe_name,
        "selected_architecture": best_arch,
        "selected_calibration": best_cal_name,
        "feature_names": FEATURE_NAMES,
        "feature_pipeline": final_fp,
        "models": bundle_models,
        "calibrator": best_cal,
        "thresholds": {
            "potential_risk_threshold": float(final_thr),
            "high_confidence_threshold": 0.75,
        },
    }
    bundle_path = os.path.join(args.output_dir, "risk_model_bundle_v2.joblib")
    joblib.dump(bundle, bundle_path, compress=3)

    report["runtime_seconds"] = round(time.time() - t0, 2)
    with open(os.path.join(args.output_dir, "eval_report_v2.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(
        f"\n=== V2 FINAL TEST SUMMARY ===\n"
        f"Selected: data={best_data_name}, feat={best_fe_name}, arch={best_arch}, cal={best_cal_name}, thr={final_thr:.3f}\n"
        f"test_vi_internal:  F1={test_m['macro_f1']:.4f} | PR-AUC={test_m['pr_auc']:.4f} | R@1%FPR={test_m['recall_at_1pct_fpr']:.4f}\n"
        f"test_no_diacritics: F1={report['final_evaluation']['test_vi_no_diacritics']['macro_f1']:.4f} | "
        f"R@1%FPR={report['final_evaluation']['test_vi_no_diacritics']['recall_at_1pct_fpr']:.4f}\n"
        f"Saved: {bundle_path} ({os.path.getsize(bundle_path)/1024:.1f} KB)"
    )
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Scam Radar Binary Risk % Model V2 (DEC-010)")
    p.add_argument("--data-dir", type=str, default="data_processed/text")
    p.add_argument("--output-dir", type=str, default="artifacts/risk_model_v2")
    p.add_argument("--cache-dir", type=str, default="cache/embeddings_v2")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--hard-negatives-csv", type=str, default="data_processed/templates/hard_negatives_template.csv")
    p.add_argument("--manual-test-csv", type=str, default="data_processed/templates/manual_test_template.csv")
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
