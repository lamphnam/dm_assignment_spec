# Pitfalls & Templates — Kaggle `GPU T4 x2` Deploy

## 1. Bẫy phần cứng & môi trường đã gặp (EXP-006..015)

| Bẫy / Lỗi | Nguyên nhân gốc | Cách phòng tránh bắt buộc |
|---|---|---|
| **Chậm ~8× trên Tesla T4 (`cc=7.5`)** | T4 không có Tensor Core `bf16`; ép `torch.bfloat16` rơi về giả lập phần mềm | Kiểm tra `major, _ = torch.cuda.get_device_capability(0)`; chỉ dùng `bf16` khi `major >= 8`, còn lại dùng `torch.float16` + `GradScaler` |
| **DeBERTa-v3 tràn `fp16` (NaN/constant)** | `deberta-v3-large` dễ overflow ở `float16` và bị LLRD làm yếu `rel_embeddings` | Chạy smoke test 2 bước ở `self_test`: thử `fp16` → kiểm `std > 1e-5` → lỗi thì đánh dấu `deberta_fp32.txt` / `deberta_skip.txt`; giữ `rel_embeddings` ở `base_lr * 0.5`; thêm **Seed-0 Gate** trước khi chạy Seed 1–2 |
| **Xung đột `torchao` trên image Kaggle** | Gói `torchao` cài sẵn xung đột với `transformers`/`torch` | Dòng đầu notebook luôn chạy `subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)` |
| **Tràn ổ đĩa `/kaggle/working` hoặc `/tmp` (~20 GB)** | Tải nhiều HF model lớn liên tiếp làm đầy cache | Đặt `os.environ["HF_HOME"] = "/tmp/hf_cache"` và gọi `clear_hf_cache()` (`shutil.rmtree` thư mục `hub`, `xet`) sau **mỗi** model preset |
| **`.pkl` crash `NotImplementedError` trên Kaggle** | Local dùng `pandas 3.0` (`StringDtype`) còn Kaggle dùng `pandas 2.x` | **Cấm `.pkl`/`.pickle`** trong bundle Kaggle; chỉ dùng `.csv`, `.npy`, `.npz`, `.json` |
| **Lệch split `StratifiedGroupKFold` giữa máy local & Kaggle** | Phiên bản `sklearn` khác nhau chia fold khác chỉ số dù cùng seed | Không chia lại fold trên Kaggle; đóng gói sẵn `folds_15.csv` và đối chiếu theo `(seed, fold, id)` |
| **Treo hoặc dùng nhầm GPU RTX 3050 local khi test** | Trên PowerShell, `$env:CUDA_VISIBLE_DEVICES=""` **xóa** biến môi trường nên PyTorch vẫn thấy GPU local | Khi test CPU local bắt buộc đặt `$env:CUDA_VISIBLE_DEVICES="-1"` (hoặc chạy qua `preflight_check.py --run-selftest-cmd`) |
| **Kaggle CLI `zip` lồng thư mục ở `/kaggle/input`** | `kaggle datasets create -r zip` bọc thư mục con tùy theo cấu trúc staging | Không hardcode `/kaggle/input/<slug>/...`; trong Cell 2 dùng `INPUT_ROOT.rglob("<tên_file>")` để tự tìm `code_root` và `pseudo_dir` |
| **Bị kill cứng lúc 12h mất sạch output** | Vượt ngưỡng 12h phiên notebook Kaggle | Đặt `DEADLINE_EPOCH = START_TIME + 10.5 * 3600.0`, worker 2 GPU dùng lock nguyên tử `os.O_CREAT \| os.O_EXCL`, ghi file tạm rồi `os.replace`, `assemble` ngay sau mỗi model |
| **`argparse` lỗi khi truyền cờ rỗng (`--test-seeds`)** | Khai báo `nargs="+"` báo lỗi nếu gọi `--seeds 0 --test-seeds` | Mọi cờ có thể truyền rỗng phải khai báo `nargs="*"` |

---

## 2. Mẫu Metadata Private chuẩn

### `dataset-metadata.json`
```json
{
  "title": "co3029-exp015-xfpl-data",
  "id": "<kaggle-username>/<dataset-slug>",
  "licenses": [{"name": "CC0-1.0"}]
}
```

### `kernel-metadata.json`
```json
{
  "id": "<kaggle-username>/<kernel-slug>",
  "title": "<kernel-slug>",
  "code_file": "<kernel-slug>.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_tpu": false,
  "enable_internet": true,
  "keywords": ["gpu"],
  "dataset_sources": ["<kaggle-username>/<dataset-slug>"],
  "kernel_sources": [],
  "competition_sources": [],
  "model_sources": [],
  "machine_shape": "NvidiaTeslaT4"
}
```

---

## 3. Lệnh Kaggle CLI chuẩn (Windows PowerShell 5.1)

> Tuyệt đối không dùng `&&` hay `||`; dùng `;` và kiểm `$LASTEXITCODE`. Không in token.

```powershell
# 1. Tạo dataset Private lần đầu (KHÔNG dùng -u / --public)
python -m kaggle datasets create -p outputs/kaggle_staging/<exp>_data -r zip

# Hoặc cập nhật version mới nếu dataset đã tồn tại
python -m kaggle datasets version -p outputs/kaggle_staging/<exp>_data -m "Update <exp> bundle" -r zip

# 2. BẮT BUỘC chờ dataset chuyển sang "ready" trước khi push kernel
python -m kaggle datasets status <kaggle-username>/<dataset-slug>

# 3. Push kernel Private chạy trên GPU T4 x2
python -m kaggle kernels push -p outputs/kaggle_staging/<exp>_nb --accelerator NvidiaTeslaT4

# 4. Kiểm tra khởi chạy (đợi ~30-60s rồi kiểm tra lại; không được ERROR)
python -m kaggle kernels status <kaggle-username>/<kernel-slug>

# 5. Sau khi hoàn tất (COMPLETE): tải output + log về kiểm toán
python -m kaggle kernels output <kaggle-username>/<kernel-slug> -p outputs/kaggle_<exp>_raw
```
