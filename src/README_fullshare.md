# Full-sharing OCR + Strike — bản module từ notebook Kaggle

Nguồn: `D:\share-backbone-not-freeze.ipynb`. Chỉ full-sharing; không có M2/partial-sharing.
Không chạy training khi import module. Windows DataLoader được bảo vệ bằng `__main__`.

## Cấu trúc

| File | Công việc |
|---|---|
| `src/train_joint_fullshare.py` | File bấm Run trong VS Code; nhận tham số CLI |
| `src/eval_joint_fullshare.py` | Đánh giá checkpoint có sẵn, không train |
| `src/joint_fullshare/config.py` | Đường dẫn local và hyperparameters |
| `src/joint_fullshare/data.py` | Đọc annotation, preprocessing, Dataset/DataLoader |
| `src/joint_fullshare/models.py` | Shared backbone + OCR + Strike head; keys khớp notebook |
| `src/joint_fullshare/losses.py` | CTC loss, vocab và greedy decoding |
| `src/joint_fullshare/metrics.py` | OCR EM/CER/WER; Strike Acc/P/R/F1/confusion matrix |
| `src/joint_fullshare/engine.py` | Vòng lặp train/eval trích từ notebook |
| `src/joint_fullshare/train.py` | Điều phối before → joint → chọn checkpoint → after |
| `src/joint_fullshare/evaluate.py` | Điều phối eval riêng |
| `src/joint_fullshare/checkpoints.py` | Load/save, device, seed |
| `src/joint_fullshare/benchmark.py` | Hàm THOP và latency của notebook |
| `src/joint_fullshare/reporting.py` | So sánh trước/sau, đo hiệu năng và hàm saving % |

## Chạy trong VS Code

Mở folder `D:\ballot`, chọn interpreter `D:\ballot\venv\Scripts\python.exe`.
Sửa mặc định trong `src/joint_fullshare/config.py` nếu cần. `auto` dùng CUDA khi khả dụng,
nếu không thì CPU và in rõ thiết bị. `--device cuda` báo lỗi nếu CUDA không khả dụng.

```powershell
cd D:\ballot
.\venv\Scripts\python.exe .\src\train_joint_fullshare.py --help
.\venv\Scripts\python.exe .\src\train_joint_fullshare.py --device cuda
```

Mặc định: 25 epochs, batch size 32 mỗi task, 4 workers, LR OCR 1e-5, LR Strike 1e-4,
AdamW weight_decay 1e-4, lambda=1, grad clip=1; cho phép OCR EM val tụt tối đa 2 pp.
Batch ghép OCR+Strike thường có 64 ảnh. Có thể đổi bằng tham số:

```powershell
.\venv\Scripts\python.exe .\src\train_joint_fullshare.py --device cuda --batch-size 16 --num-workers 4 --epochs 25 --benchmark
```

Eval checkpoint joint đã có:

```powershell
.\venv\Scripts\python.exe .\src\eval_joint_fullshare.py --checkpoint .\models\best_joint_not_freeze.pt --device cuda --splits test --benchmark
```

Đổi `--splits test` thành `--splits train val test` để đánh giá cả ba tập.
Nếu chỉ có CPU, dùng `--device cpu`. `--num-workers 0` hữu ích khi debug lỗi đọc ảnh.
Nếu thiếu thư viện, cài bằng interpreter trên với `-m pip install -r src/requirements_fullshare.txt`.
Không thay bản PyTorch tự động; dùng bản phù hợp CUDA của máy nếu muốn chạy GPU.

## Đường dẫn mặc định

- OCR config: `D:\ballot\config_mobilenet_svtr_ctc.yml`
- OCR pretrained: `D:\ballot\models\mobilenet_svtr_ctc.pth`
- Frozen full-sharing: `D:\ballot\models\fullshare_frozen.pth`
- OCR annotation/image root: `D:\ballot\dataset` (annotation đã ghi `images/...`)
- Strike annotation/image root: `D:\ballot\strike\train_data`
- Output: một thư mục mới `D:\ballot\runs\joint_fullshare_<timestamp>` mỗi lần train.

Các root/config/checkpoint đều có thể đổi bằng CLI, xem `--help`.

## Quy trình giữ nguyên notebook

1. Load OCR gốc để dựng kiến trúc/vocab rồi strict-load toàn bộ checkpoint frozen.
2. Evaluate train/val/test trước joint, `eval()` + `no_grad()`.
3. Unfreeze OCR, AdamW hai nhóm LR; ghép batch OCR và Strike rồi forward cả hai nhánh.
4. Loss = CTC trên ảnh OCR + lambda × CE trên ảnh Strike.
5. Một epoch đi hết Strike train, lấy cùng số batch OCR. Iterator OCR tiếp tục qua các epoch.
6. Mỗi epoch evaluate validation. Chọn F1 macro cao nhất trong các epoch thỏa ràng buộc OCR;
   hòa F1 thì chọn CER thấp hơn, rồi EM cao hơn. Không dùng test để chọn checkpoint.
7. Load best và evaluate đầy đủ train/val/test, so sánh trước/sau. Nếu không epoch nào đạt
   ràng buộc OCR thì dùng last chỉ để chẩn đoán, ghi `diagnostic_only_ocr_constraint_failed`.

Preprocessing giữ đúng notebook: RGB, H/W đọc từ config (32×256), Lanczos, width capped,
chia 255, nền đen pad phải. Không đổi thành letterbox trắng/ImageNet normalization.
Labels Strike: 0=Gach_Ten, 1=Ten. OCR đọc bằng split(maxsplit=1) để giữ cả họ tên.
Ground truth được NFC/whitespace-normalize ngay trong Dataset như notebook; vì vậy `raw_*`
không phải so với nguyên văn dòng annotation. Giữ cách này để so sánh đúng với kết quả cũ.
`train_seen` là metric online trên các batch đã train; before/after train là eval toàn tập.
Seed giúp tái lập nhưng không bảo đảm số đo giống hệt Kaggle giữa GPU/PyTorch khác nhau.

## File kết quả

- `settings.json`, `ocr_config.json`: cấu hình của lần chạy.
- `before_joint_metrics.json`, `after_joint_metrics.json`: loss và toàn bộ metric từng split/task.
- `history.json`: loss/metric train_seen và validation theo epoch.
- `best_joint.pt`, `last_joint.pt`: weights + config/metadata; giống notebook, không chứa
  optimizer/RNG state nên không dùng để resume chính xác một lần train bị ngắt.
- `comparison.json`: chênh lệch metric theo điểm phần trăm.
- Khi có `--benchmark`: `efficiency.json`, `selected_weights.pth` (chỉ weights để đo size).
- Eval riêng tạo `runs/eval_fullshare_<timestamp>/metrics.json`.

THOP chỉ là ước tính, có thể thiếu functional attention; FLOPs ≈ 2 MACs. Latency đo forward
cả hai nhánh, batch=1, không gồm đọc ảnh/preprocess/decode. GPU peak memory là peak của cả
session, không phải phép đo memory inference cô lập. Muốn so B0 phải dùng cùng thiết bị,
precision, batch size và cách đo; total params gồm cả parameters đang frozen.

Chỉ đổi tổ chức file, dependency tường minh và đường dẫn; không tự động chạy train/eval.
