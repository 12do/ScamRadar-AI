# Hướng dẫn Tích hợp AI vào Backend (FastAPI) — Scam Radar

Tài liệu bàn giao chính thức từ **AI/ML Team** sang **Backend Team (Member 2)** cho 2 module production đã khóa theo **`DEC-014`** và **`DEC-015`**:
1. **Binary Risk % Model (`ml/inference.py`):** `BAAI/bge-m3` + LoRA V4.1 (`merge_and_unload()`, 1 forward pass sinh đồng thời **Risk %** và **vector `[CLS]` 1024-dim**).
2. **Unsupervised Campaign Engine (`ml/campaign_engine.py`):** Gom cụm chiến dịch 2 tầng (Online 4 nhánh + Batch HDBSCAN), chấm điểm **Priority Score (0–100)**, và tự động đặt tên/tóm tắt **Lightweight Hybrid (c-TF-IDF + Gemini JSON)**.

---

## 1. Danh sách tệp bắt buộc phải có trong Backend

> **Lưu ý quan trọng:** Phải giữ đủ cả **4 file `.py`** trong cùng thư mục `ml/` (vì `inference.py` và `campaign_engine.py` có import chéo `features.py` và `train_risk_model.py` để unpickle `calibrator.joblib`).

```text
ml/
├── inference.py                     # LoRARiskModelService (Risk % + 1024-dim embedding)
├── campaign_engine.py               # CampaignEngine + EntityExtractor + ActionExtractor + Summarizer
├── features.py                      # sanitize_pii(), regex thực thể, chuẩn hóa tiếng Việt
├── train_risk_model.py              # Bắt buộc để load calibrator.joblib
└── artifacts/
    └── bge-m3 Lora V4_1/
        ├── adapter_model.safetensors
        ├── adapter_config.json
        └── calibrator.joblib

data_processed/
├── url_lookup/
│   └── phishing_lookup_vn.csv       # 20,450 URL lừa đảo VN để tra cứu trực tiếp
└── campaigns/
    └── simulated_campaigns_v8.csv   # (Tùy chọn) Seed dữ liệu chiến dịch mẫu cho demo
```

---

## 2. Thư viện Python & Biến môi trường

### 2.1. Packages cần thêm vào `requirements.txt`
```txt
torch
transformers
peft
joblib
scikit-learn
numpy
hdbscan
google-genai
```

### 2.2. Biến môi trường (`.env` / Hugging Face Spaces Secrets)
```bash
# Khóa bí mật dùng cho băm thực thể HMAC-SHA256 (tự sinh bằng: openssl rand -hex 32)
# QUAN TRỌNG: Đặt cố định 1 lần, không thay đổi sau khi đã có dữ liệu trong DB!
SCAM_RADAR_HMAC_KEY=thay-bang-chuoi-ngau-nhien-64-ky-tu

# API key của Google Gemini (dùng cho vùng uncertain_review / psa_review và tóm tắt chiến dịch)
GEMINI_API_KEY=your-gemini-api-key
```

---

## 3. Luồng tích hợp chuẩn trong FastAPI

### 3.1. Khởi tạo 1 lần khi startup (`lifespan`)
Chỉ load **1 model neural duy nhất** vào RAM (~2.3GB, chạy ổn định trong giới hạn 16GB của HF Spaces CPU):

```python
from datetime import datetime, timezone
from ml.inference import LoRARiskModelService
from ml.campaign_engine import (
    ActionExtractor,
    CampaignEngine,
    CampaignEngineConfig,
    EntityExtractor,
    HybridCampaignSummarizer,
    ReportItem,
    compute_priority_score,
)

# Khởi tạo singleton trong FastAPI lifespan
risk_svc = LoRARiskModelService(
    adapter_dir="ml/artifacts/bge-m3 Lora V4_1",
    device="cpu",
    max_length=256,
    merge_adapter=True,  # 1 forward pass, 0% LoRA overhead
)
entity_ext = EntityExtractor()  # Tự đọc SCAM_RADAR_HMAC_KEY từ env
action_ext = ActionExtractor()

# Gợi ý: đặt min_reporters_for_review=3 cho video demo, 5 cho production
engine = CampaignEngine(
    CampaignEngineConfig(
        link_threshold=0.74,          # Tối ưu thực nghiệm (DEC-015)
        variant_threshold=0.60,       # Ngưỡng tạo nhánh biến thể
        min_reporters_for_review=3,   # Đủ 3 (demo) hoặc 5 (prod) người độc lập mới gọi LLM & đẩy duyệt
    )
)
summarizer = HybridCampaignSummarizer(
    model_name="gemini-2.5-flash",
    min_reports_for_llm=3,
    max_medoids=6,
)
```

---

### 3.2. Endpoint `POST /check` (Chỉ đọc — KHÔNG tạo báo cáo)
Theo **`DEC-012`**, thao tác kiểm tra tin nhắn là **read-only**, không tự động đẩy vào Campaign Engine.

```python
def handle_check(raw_text: str) -> dict:
    # 1. Chấm điểm rủi ro + lấy vector 1024-dim trong 1 lần chạy
    res = risk_svc.predict_risk(raw_text)

    # 2. Trích xuất thực thể dạng HMAC để tra cứu DB (SĐT/STK/URL/domain đã bị báo cáo)
    entities = entity_ext.extract_hmac(raw_text)
    # TODO Backend:
    #   - Tra cứu `entities` trong bảng entity_hmac của DB + `phishing_lookup_vn.csv`
    #   - Truy vấn Top-K chiến dịch gần nhất bằng pgvector với `res["embedding"]`
    #   - Nếu `res["needs_llm_review"]` là True (vùng 35%-80%, guardrail_review, hoặc psa_review):
    #     chỉ gửi `res["sanitized_text"]` (KHÔNG BAO GIỜ gửi `raw_text`) cho Gemini giải thích thêm.

    return {
        "risk_percent": res["risk_percent"],              # 0.0 -> 100.0
        "result_level": res["result_level"],              # "No Warning Data Found" | "Potential Risk"
        "confidence_band": res["confidence_band"],        # low_risk | uncertain_review | high_risk | guardrail_review | psa_review
        "needs_llm_review": res["needs_llm_review"],      # True nếu cần gọi Gemini giải thích
        "guardrail_triggered": res["guardrail_triggered"],
        "psa_routed": res["psa_routed"],
        "sanitized_text": res["sanitized_text"],
        "model_version": res["model_version"],            # "4.1.0-lora"
    }
```

**Quy ước 3 vùng định tuyến (`DEC-014`):**
- **`< 35%` (`low_risk`):** Trả `"No Warning Data Found"` (trừ khi Safety Guardrail kích hoạt → `guardrail_review`).
- **`35% – 80%` (`uncertain_review`):** Trả `"Potential Risk"` + `needs_llm_review = True` → gọi Gemini phân tích thêm.
- **`>= 80%` (`high_risk`):** Trả `"Potential Risk"` (nếu là tin khuyến cáo chống lừa đảo thuần túy không có link/SĐT/CTA → `psa_review` + `needs_llm_review = True`).
- **Nhãn `"Verified Scam"`** CHỈ được hiển thị khi khớp chiến dịch đã được chuyên viên Fraud Ops duyệt (`status == "verified"`).

---

### 3.3. Endpoint `POST /report` (Chạy khi người dùng bấm "Gửi báo cáo")

```python
def handle_report(
    report_id: str,
    raw_text: str,
    reporter_id: str,
    channel: str = "unknown",
) -> dict:
    # 1. Chấm điểm & trích xuất vector 1024-dim (1 forward pass)
    risk = risk_svc.predict_risk(raw_text)
    entities = entity_ext.extract_hmac(raw_text)
    actions = action_ext.extract(risk["sanitized_text"])

    item = ReportItem(
        report_id=report_id,
        sanitized_text=risk["sanitized_text"],
        embedding=risk["embedding"],
        timestamp=datetime.now(timezone.utc),
        reporter_id=reporter_id,
        entities=entities,
        actions=actions,
        channel=channel,
        risk_probability=risk["risk_probability"],
    )

    # 2. Chạy State Machine 4 nhánh của Campaign Engine
    out = engine.ingest_report_detailed(item)
    camp = engine.campaigns[out["campaign_id"]]

    # 3. Gọi Lightweight Hybrid Summarizer:
    #    - Nếu cụm mới chưa đủ ngưỡng: trả ngay tên/tóm tắt c-TF-IDF (0 chi phí)
    #    - Nếu `out["needs_llm_summary"]` == True (vừa đủ ngưỡng): gọi Gemini 1 lần duy nhất
    if out["needs_llm_summary"] or camp.summary is None:
        summarizer.summarize_campaigns(
            [camp],
            enable_llm=bool(out["needs_llm_summary"]),
            max_llm_calls=1,
        )
        if camp.summary and camp.summary.get("source", "").startswith("gemini_hybrid"):
            camp.needs_llm_summary = False

    prio = compute_priority_score(camp)
    return {
        **out,
        "priority_score": prio["priority_score"],
        "unique_reporters": camp.unique_reporter_count,
        "summary": camp.summary,
    }
```

#### Giải thích 4 nhánh trả về của `out["action_taken"]`
| `action_taken` | Ý nghĩa | Hành động của Backend |
|---|---|---|
| `merged_verified` | Khớp chiến dịch đã xác minh (`S >= 0.74`) | Cập nhật ngầm `unique_reporters`, `Priority Score`, HMAC thực thể mới; **không** đẩy lại hàng chờ duyệt. |
| `merged_emerging` / `merged_pending` / `promoted_to_pending` | Khớp cụm đang gom (`S >= 0.74`) | Khi vừa đạt ngưỡng → `promoted_to_pending`, gọi Gemini 1 lần và hiển thị trên Fraud Ops Review UI. |
| `created_variant` | Giống mức biến thể (`0.60 <= S < 0.74`) với cụm `verified`/`pending_review` | Tạo cụm con gắn `parent_campaign_id`, khởi đầu ở `emerging` (c-TF-IDF fallback). |
| `created_emerging` | Không khớp cụm nào (`S < 0.60`) | Tạo cụm mới ở `emerging` (c-TF-IDF fallback), chưa gọi LLM và chưa đẩy duyệt. |

---

### 3.4. Endpoint Dashboard & Fraud Ops Review

```python
# Lấy danh sách chiến dịch xếp hạng theo Priority Score (0-100)
ranked = engine.get_ranked_campaigns(min_reporters=1)
# Filter cho Fraud Ops Review UI: [c for c, p in ranked if c.status == "pending_review"]
# Filter cho Cảnh báo công khai:  [c for c, p in ranked if c.status == "verified"]

# Khi chuyên viên Fraud Ops bấm Duyệt / Từ chối:
engine.mark_campaign_verified(campaign_id)   # status -> "verified", needs_human_review -> False
engine.mark_campaign_rejected(campaign_id)   # status -> "rejected"
```

### 3.5. Batch HDBSCAN Re-clustering định kỳ (tùy chọn cronjob mỗi 1–6 giờ)
Giúp hợp nhất các cụm `emerging` bị phân mảnh trong luồng online (đã chứng minh tăng B-cubed F1 từ `0.7352 → 0.8615` và kéo tỷ lệ gộp nhầm tin hợp lệ về `0.00%`):

```python
labels = CampaignEngine.cluster_hdbscan(
    reports=active_reports,
    cfg=engine.cfg,
    min_cluster_size=5,
    min_samples=3,
    cluster_selection_epsilon=0.22,
)
# `labels[i] == -1` là outlier/nhiễu; các nhãn >= 0 là cụm hợp nhất.
```

---

## 4. Quy tắc Bảo mật & Quyền riêng tư bắt buộc (`DEC-005`)

1. **KHÔNG BAO GIỜ** gửi `raw_text`, SĐT thô, STK thô, Email thô, OTP, mật khẩu, PIN lên Gemini API hoặc lưu thô vào DB.
2. Luôn đi qua `sanitize_for_llm()` và `assert_no_raw_pii()` (đã tích hợp sẵn trong `HybridCampaignSummarizer` — nếu phát hiện PII thô sẽ ném `ValueError` chặn cứng request).
3. Chỉ lưu mã băm **HMAC-SHA256** (`entities.phones`, `entities.accounts`, `entities.urls`, `entities.domains`, `entities.emails`) vào database.

---

## 5. Kiểm tra nhanh trước khi chạy Server

Chạy bộ unit test offline (không cần GPU, không cần API key):
```bash
python3 -m unittest tests/test_campaign_engine.py -v
```
Kết quả chuẩn: **`Ran 9 tests ... OK`** (đã kiểm chứng toàn bộ EntityExtractor, Privacy Guard 0% PII, ActionExtractor, 4 nhánh Lifecycle, Priority Score, c-TF-IDF fallback và tương thích `simulated_campaigns_v8.csv`).
