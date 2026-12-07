---
name: kaggle-gpu-deploy
description: >-
  Package, pre-flight validate, CPU self-test, and push Private Kaggle datasets
  and GPU T4 x2 kernels with zero wasted GPU quota. Use when preparing, staging,
  testing, or pushing Kaggle GPU training notebooks/datasets ("đóng gói kaggle",
  "push kaggle", "chạy GPU T4", "pre-flight check kaggle").
---

# kaggle-gpu-deploy

## Mục đích
Đóng gói, kiểm tra tiền kiểm (pre-flight), test offline trên CPU và push dataset/kernel **Private** lên Kaggle `GPU T4 x2` sao cho **không mắc lỗi kỹ thuật làm tốn quota GPU** và không phải chạy lại vì lỗi đóng gói.

## Phạm vi áp dụng
- **Dùng khi:** chuẩn bị stage code + dữ liệu lên Kaggle `GPU T4 x2`, sửa notebook/trainer Kaggle, hoặc chuẩn bị chạy `kaggle datasets create/version` và `kaggle kernels push`.
- **KHÔNG dùng để:** nộp bài lên competition (`kaggle competitions submit`), sửa `data/raw/*`, sửa `submissions/*.csv`, hay ghi đè kết quả nền đã chốt.

## Tài liệu tham chiếu
- [scripts/preflight_check.py](scripts/preflight_check.py) — validator tự động bắt lỗi metadata, quyền Private, `.pkl`, UTF-8 BOM, syntax, secret, T4 `bf16`, `argparse`, đường dẫn dataset thiếu và dữ liệu NaN/sai thứ tự.
- [references/pitfalls-and-templates.md](references/pitfalls-and-templates.md) — tổng hợp bẫy phần cứng T4 (`cc=7.5`), mẫu JSON Private và lệnh CLI PowerShell 5.1 chuẩn.

---

## Quy trình 6 bước bắt buộc (KHÔNG nhảy bước)

### Bước 1 — Thiết kế ngân sách thời gian & chống mất công
1. Ước lượng thời gian thực trên `GPU T4 x2` (2 worker song song, 15 fold + 3 test seed):
   - Encoder cỡ `base` (`specter2`, `scibert`): ~20–30 phút/preset.
   - Encoder cỡ `large` (`bge-large`, `e5-large`, `roberta-large`): ~105–120 phút/preset.
   - Giữ tổng kế hoạch trong `DEADLINE_EPOCH = START_TIME + 10.5 * 3600.0` (tránh bị Kaggle ngắt cứng ở mốc 12h).
2. Sắp xếp các preset theo **thứ tự ưu tiên giảm dần**, chạy `assemble` ngay sau mỗi preset, dùng lock nguyên tử (`os.O_CREAT | os.O_EXCL`) và `clear_hf_cache()` sau mỗi preset.
3. Với mô hình dễ bất ổn trên T4 (như `deberta-v3-large`): cài smoke test `fp16 -> fp32 -> skip` ở `self_test` và **Seed-0 Gate** trước khi chạy Seed 1–2.

### Bước 2 — Stage gói sạch (Dataset + Notebook Private)
1. Đặt toàn bộ file staging vào `outputs/kaggle_staging/<exp>_data/` và `outputs/kaggle_staging/<exp>_nb/`.
2. Chỉ đưa vào dataset: `.py` (UTF-8 **không BOM**, xuống dòng LF), `.csv`, `.npy`, `.npz`, `.json` và `dataset-metadata.json`.
   - **Cấm tuyệt đối:** `.pkl`/`.pickle`, `__pycache__/`, `*.lock`, `*.tmp.*`, `.env`, `kaggle.json`, token.
3. Khai báo `kernel-metadata.json` bắt buộc có `"is_private": true`, `"enable_gpu": true`, `"enable_tpu": false`, `"enable_internet": true`, `"machine_shape": "NvidiaTeslaT4"`, và `"dataset_sources"` khớp đúng `id` của dataset.
4. Trong notebook Cell 2, tìm file qua `INPUT_ROOT.rglob(...)` (không hardcode đường dẫn `/kaggle/input/<slug>/...`).

### Bước 3 — Chạy Pre-Flight Validator (`0 FAIL` mới đi tiếp)
Chạy bộ kiểm tra offline bằng Python CPU:
```powershell
.\.venv-gpu\Scripts\python.exe .claude/skills/kaggle-gpu-deploy/scripts/preflight_check.py `
  --data-dir outputs/kaggle_staging/<exp>_data `
  --nb-dir outputs/kaggle_staging/<exp>_nb
```
Nếu có **bất kỳ** dòng `[FAIL]` nào: sửa ngay ở script staging/trainer/notebook, stage lại và chạy lại validator cho đến khi in `RESULT: PREFLIGHT PASSED`.

### Bước 4 — Chạy Local CPU-Only Self-Test
Chạy chế độ `--mode self_test` của trainer với GPU local bị khóa hoàn toàn (`CUDA_VISIBLE_DEVICES="-1"` — lưu ý trên PowerShell **không** dùng `""` vì sẽ xóa biến thay vì ẩn GPU):
```powershell
.\.venv-gpu\Scripts\python.exe .claude/skills/kaggle-gpu-deploy/scripts/preflight_check.py `
  --data-dir outputs/kaggle_staging/<exp>_data `
  --nb-dir outputs/kaggle_staging/<exp>_nb `
  --run-selftest-cmd ".\.venv-gpu\Scripts\python.exe outputs/kaggle_staging/<exp>_data/scripts/<trainer>.py --mode self_test --data-dir outputs/kaggle_staging/<exp>_data/data/interim --out-dir outputs/kaggle_staging/selftest_tmp"
```
Xóa `outputs/kaggle_staging/selftest_tmp` ngay sau khi pass (`SELF-TEST PASS`).

### Bước 5 — Upload Dataset Private & Chờ `ready`
1. Tạo mới (hoặc cập nhật version) **tuyệt đối không truyền `-u` / `--public`**:
   ```powershell
   python -m kaggle datasets create -p outputs/kaggle_staging/<exp>_data -r zip
   ```
2. Kiểm tra cho đến khi trả về đúng `ready` (thường mất 10–30 giây; push kernel trước khi `ready` sẽ gây lỗi không gắn được `/kaggle/input`):
   ```powershell
   python -m kaggle datasets status <kaggle-username>/<dataset-slug>
   ```

### Bước 6 — Push Kernel `NvidiaTeslaT4` & Kiểm tra Khởi Chạy
1. Push kernel:
   ```powershell
   python -m kaggle kernels push -p outputs/kaggle_staging/<exp>_nb --accelerator NvidiaTeslaT4
   ```
2. Đợi ~30–60 giây rồi kiểm tra trạng thái:
   ```powershell
   python -m kaggle kernels status <kaggle-username>/<kernel-slug>
   ```
   - Hợp lệ: `KernelWorkerStatus.QUEUED` hoặc `KernelWorkerStatus.RUNNING`.
   - Nếu `ERROR`: tải log ngay (`python -m kaggle kernels output <kaggle-username>/<kernel-slug> -p outputs/kaggle_<exp>_err_log`), đọc lỗi gốc trước khi sửa và push lại.

---

## Checklist nhanh trước khi bấm Push
- [ ] `dataset-metadata.json` Private và `kernel-metadata.json` có `"is_private": true`, `"machine_shape": "NvidiaTeslaT4"`.
- [ ] Không có `.pkl`, `__pycache__`, token/credentials, hay UTF-8 BOM trong thư mục staging.
- [ ] `preflight_check.py` trả về `0 FAIL` và `--mode self_test` pass trên CPU (`CUDA_VISIBLE_DEVICES="-1"`).
- [ ] `kaggle datasets status` đã báo `ready` trước khi chạy `kaggle kernels push`.
- [ ] Sau `kernels push`, `kaggle kernels status` không rơi vào `ERROR`.
