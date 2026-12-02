# Scam Radar ML — Binary Risk % Model V2 (`BAAI/bge-m3` Frozen + Calibrated Classifier)

Thư mục này chứa mã nguồn huấn luyện và đánh giá **Binary Risk % Model (0–100%)** theo quyết định **`DEC-010`**.

## 1. Các cải tiến chính ở bản V2 (dựa trên kết quả thực nghiệm V1)

1. **Khắc phục điểm yếu tiếng Việt không dấu:** Tăng Option 1C `include_unaccented_prob` từ `0.25` → **`1.0`** trên `train_vi_only`, đồng thời tạo thêm biến thể không dấu cho `ViSpamReviews` và `hard_negatives_template.csv` (chỉ tập Train).
2. **Loại bỏ dữ liệu tiếng Anh P1 mặc định:** Thực nghiệm V1 chứng minh `Mishra` và `BothBosu` làm giảm composite trên tiếng Việt (`0.9651` → `0.9430`). V2 tập trung 100% vào dữ liệu tiếng Việt, giúp chạy Kaggle nhanh hơn ~3x (~15–20 giây encode).
3. **Internal Hard-Negative Mining (OOF Train-only):** Tự động phát hiện các mẫu `label=0` dễ báo nhầm ngay trong `train_vi_only` bằng 5-fold OOF và thử nghiệm tăng trọng số `1.5x` trong ablation.
4. **Cân bằng chuẩn hóa đặc trưng bảng (`tabular_scale=0.15`):** Khắc phục lệch thang đo giữa 20 feature bảng (`StandardScaler`) và embedding `bge-m3` đã L2-normalize.
5. **Tối ưu chọn mô hình trên cả 3 góc nhìn (`val_vi`, `val_vi_realistic`, `val_vi_no_diacritics`)** & **ngưỡng vận hành 3 vùng** (`< thr`: No Warning Data Found; `[thr, 0.75)`: Potential Risk + Gemini Review; `>= 0.75`: High-Confidence Potential Risk).

## 2. Cấu trúc tệp

- `ml/features.py` — Module dùng chung giữa **Kaggle Training** và **FastAPI Backend**.
- `ml/train_risk_model.py` — Script CLI module hóa V2.
- `ml/kaggle_train_bge_m3_risk.ipynb` — **Kaggle Notebook V2 tự chạy độc lập (self-contained)**, có sẵn biểu đồ ROC/PR/Reliability Curve, bảng so sánh ablation, phân tích lỗi và cell tùy chọn **LoRA Fine-tuning** ở cuối.

## 3. Hướng dẫn chạy V2 trên Kaggle GPU

1. **Cập nhật Kaggle Dataset:**
   - Đảm bảo dataset có các file `train_vi_only.csv`, `val_vi.csv`, `test_vi_internal.csv`, `train_aux_vi_vispam.csv` (từ `data_processed/text/`).
   - Upload thêm **`hard_negatives_template.csv`** (đã điền ~50–100 tin nhắn thật ẩn danh) và **`manual_test_template.csv`** (nếu đã điền) vào cùng Kaggle Dataset.
2. **Import `ml/kaggle_train_bge_m3_risk.ipynb`** lên Kaggle Notebooks (Accelerator: **GPU T4 x2** hoặc **P100**, **Internet: On**) → nhấn **Run All**.
3. **Tải Artifact V2 về sau khi train:**
   - `/kaggle/working/artifacts/risk_model_bundle_v2.joblib`
   - `/kaggle/working/artifacts/eval_report_v2.json`
   - `/kaggle/working/artifacts/eval_plots_v2.png`
