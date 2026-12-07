## Handoff — EXP-013/EXP-014 hoàn tất, hậu kiểm & kế hoạch EXP-015 — 2026-12-07

- **Agent/công cụ:** Antigravity (Windows PowerShell 5.1)   **Commit/branch:** `main` @ `06810af` (`feat: add experiments 010 through 013 data, notebooks, and outputs`) + thay đổi cục bộ chưa commit
- **Trạng thái:** xong (EXP-013 và EXP-014 đã tải, kiểm toán, nộp tay, log đầy đủ; không có Kaggle kernel hay task nền nào đang chạy; sẵn sàng bắt đầu EXP-015)

### Mục tiêu
- Competition `assignment-data-mining-261` (CO3029 – Data Mining, team `NAM PHẠM HOÀNG`), deadline `2026-12-14 23:59:59 UTC`.
- Hiện đang giữ **Hạng #2 Public LB (`0.67799`, `submissions/exp013_v1.csv`, 13 entries)**; mục tiêu vượt **#1 `Groan tube` (`0.68281`)**, khoảng cách còn lại **`0.00482`**.

### Ràng buộc & Môi trường quan trọng
- **Máy cục bộ CHỈ chạy CPU:** không chạy fine-tune/embedding trên GPU RTX 3050 local. Mọi script local chạy bằng `.\.venv-gpu\Scripts\python.exe` với `threadpool_limits(limits=1)`. Toàn bộ tải GPU chạy trên **Kaggle Notebooks (`GPU T4 x2`)** ở chế độ **Private**.
- **Kaggle CLI:** dùng `python -m kaggle ...` (Python global 3.14 đã có gói `six` và `~/.kaggle/access_token`). **Tuyệt đối không in hay commit token/credentials.**
- **Quy tắc bất di bất dịch:**
  - Không tự nộp bài lên Kaggle, không tạo/đổi team (sinh viên tự nộp).
  - Không sửa `data/raw/*` và không sửa các file submission đã nộp (`submissions/exp001..014*.csv`).
  - Không ghi đè các file `outputs/research/joint_*` và `outputs/research/test_pred_joint_*` của **EXP-011** (chúng là trụ cột của `#2 LB 0.67799`).
  - **Q-10 & Q-07 đã được giảng viên duyệt (2026-11-25):** được dùng thứ tự `id` trong `(venue, year)`, OpenAlex, Semantic Scholar, pretrained/fine-tuned models tự do (vẫn tuân thủ 0% leakage nhãn validation, không chia sẻ ngoài nhóm 5 thành viên).
- **Tình trạng quota (tính đến 2026-12-07 09:50 VN):**
  - **Daily submissions:** đã dùng **3/3** ngày UTC `2026-12-07` (`exp014_v1/v2/v3`), tổng cá nhân **13 lượt**. Reset **3 lượt mới lúc 07:00 VN sáng 2026-12-08**.
  - **Kaggle GPU `T4 x2` tuần mới:** đã reset ngày `2026-12-05`; mới chạy 1 kernel EXP-014 nên còn rất rộng quota tuần cho EXP-015.

### File liên quan
- `AGENTS.md`, `submissions/LOG.md`, `experiments/EXPERIMENTS.md`, `docs/15-solution-guide.md`: quy tắc dự án, nhật ký nộp bài (#1–#13) và lịch sử thực nghiệm.
- `scripts/build_exp013_submission.py`, `scripts/build_exp011_submission.py`: tái tạo chính xác bộ nền `#2 Public LB` (`exp013_v1.csv` = `0.67799`, `exp011_v2.csv` = `0.67796`).
- `data/interim/exp008_texts.csv`: file text gốc sạch (`joint_text`, `sem_text`, `has_abs`, 3,090 dòng) mà EXP-011 đã dùng thắng LB — **khuyên dùng làm nguồn text chính cho EXP-015**.
- `data/interim/folds_15.csv`: chia 15 fold chuẩn (`3` seeds × `5` folds, 7,482 dòng).
- `data/interim/exp012_texts_s2.csv`, `data/interim/exp014_texts.csv`: file text có S2 abstract/TLDR (chú ý: nhánh text fine-tune dùng S2-TLDR fill-in đã **đóng** sau hậu kiểm EXP-014).
- `data/interim/emb_exp013_{qwen3_4b_s2,bge_m3_s2,specter2_s2}.npz`: 3 bộ S2 embeddings (`3,090` dòng).
- `outputs/research/`: toàn bộ OOF + `test_pred_*.npz` của:
  - EXP-005/006/007: `exp005_embed_q10`, `ft_ord_ctx_{specter2,roberta_base,roberta_large}`, `exp007_abs_specter2`, `exp007_oa_ref_knn`.
  - EXP-011 (`joint_*`): `joint_{specter2,scincl,bge_large,e5_large,modernbert_large}` và `joint_pl_{specter2,bge_large,modernbert_large}`.
  - EXP-012/013: `exp012b_embed_q10_s2_iw`, `exp012a_s2_text_lin`, `exp012_tape_concepts.csv`, `exp013_embed_q10_s2_v2_iw` (dùng trong `exp013_v1`), `s2iw_{bge_large,qwen25_3b_lora,specter2,scincl}`, `exp013_local_audit.json`.
  - EXP-014 (`s2fill_*`): `s2fill_joint_{specter2,bge_large,e5_large,pl_specter2,pl_bge_large}`, `exp014_local_audit.json`.
- `scripts/kaggle_train_joint_pl.py`: trainer Kaggle T4 x2 chuẩn của EXP-011 (LLRD + 5× MSD Cosine Head + Ordinal+RankNet + Fold-Isolated Soft Pseudo-Labeling).
- `scripts/stage_exp014_kaggle.py`, `scripts/build_exp014_submission.py`, `tools/validate_submission.py`: mẫu đóng gói dataset/kernel Kaggle private, build CSV không hòa (`to_priority_notie`) và validator chuẩn.

### Đã thay đổi (chưa commit trên `main` @ `06810af`)
- **Đã sửa:**
  - `submissions/LOG.md`: thêm lượt #10 (`exp013_v1.csv`, `0.67799`), #11–#13 (`exp014_v1/v2/v3`), backfill Kaggle submission ID #5–#9, cập nhật bảng LB (#1 `0.68281`, #2 `0.67799`).
  - `experiments/EXPERIMENTS.md`: bổ sung đầy đủ mục `## EXP-013` và toàn bộ kết quả + hậu kiểm `## EXP-014`.
- **Đã thêm mới (chưa commit):**
  - `research/exp013_audit_local.py`, `research/exp014_audit_local.py`
  - `scripts/build_exp013_submission.py`, `scripts/build_exp014_submission.py`, `scripts/pack_exp014_kaggle.py`, `scripts/kaggle_exp014_joint_s2.py`, `scripts/stage_exp014_kaggle.py`
  - `notebooks/kaggle_exp014_s2fill.ipynb`
  - `data/interim/emb_exp013_*.npz`, `data/interim/exp014_texts.csv`
  - `outputs/research/s2iw_*`, `outputs/research/s2fill_*`, `outputs/research/exp013_*`, `outputs/research/exp014_local_audit.json`
  - `submissions/exp013_v1.csv`, `submissions/exp014_v1.csv`, `submissions/exp014_v2.csv`, `submissions/exp014_v3.csv` + thư mục `outputs/exp013_v1/`, `outputs/exp014_v{1,2,3}/`, `outputs/kaggle_exp013_raw/`, `outputs/kaggle_exp014_raw/`, `outputs/kaggle_staging/`.

### Quyết định & Bài học đã kiểm chứng
1. **Công thức nền tốt nhất hiện nay (`exp013_v1`, `0.67799`):**
   - `0.97*(0.25*E4 + 0.32*ctx3 + 0.05*abs_sp2 + 0.18*(0.4*jpl_sp2 + 0.4*jpl_bge + 0.2*je5) + 0.15*eq13 + 0.05*oa_knn + 0.20z/0.23g*q10_res) + 0.03*s2_text_lin`, chọn bài với `FixedT55` (`pb >= 0.55`) và gán `to_priority_notie`.
   - Tuyệt đối giữ hệ số dương thuần túy (0% leakage) và không giảm sâu `0.32*ctx3`.
2. **Ngưỡng `t=0.55` đã đúng đỉnh trên 15-fold:** quét từ `0.40..0.65` trên `exp011_v2` cho đỉnh `0.63800` tại `0.55` (`0.54: 0.63777`, `0.56: 0.63763`). Hiệu chỉnh xác suất (`Platt` / `PureShift` / `FixedPrior -0.14`) kéo tụt Recall và làm hại `FixedT55`.
3. **Đóng nhánh S2-TLDR fill-in cho fine-tuning text (`EXP-013` & `EXP-014`):**
   - `EXP-013`: đặt `Proceedings/Prev/Next` trước `Title:` làm `SPECTER2`/`SciNCL` tụt nặng (`0.8055 → 0.7731 / 0.7531`). Riêng 3 S2 embeddings (`exp013_embed_q10_s2_v2_iw`) ghép vào `exp013_v1` nhích nhẹ LB (`0.67796 → 0.67799`).
   - `EXP-014`: nối `TLDR:/Abstract:` S2 ở cuối `joint_text` tăng mạnh CV (`T55=0.63851`, `s2fill_joint_pl_bge_large=0.62619`, `s2fill_joint_e5_large AUC=0.8062`), nhưng nộp 3 bản `exp014_v1..v3` lên LB đều **tụt mạnh (`0.67632 → 0.67487 → 0.67485`)**. Nguyên nhân hậu kiểm: giữa `v1 → v2` (`−0.00145`), nối S2 `TLDR:` đã đẩy các bài `doi=semanticscholar.org` thiếu OpenAlex abstract (`id=884` Invited Talk, `id=1208`, `id=1581`) vượt ngưỡng `0.55` thành dương tính giả, đồng thời bỏ `id=2357` (*Flipping and Forking.*) làm rơi `−0.00167` ngay ở `v1`.
4. **Các hướng đã kiểm chứng không hiệu quả (không lặp lại):** `StackQ` không ràng buộc (hệ số âm đa cộng tuyến), zero-shot `Qwen2.5-14B` Judge (`0.6947`), `Qwen3-Reranker` (`0.6416`), `Qwen2.5-3B LoRA` (`0.7884`, quá chậm), `ModernBERT-large` (`0.7589`), ngưỡng riêng từng venue (`−0.0023`).

### Thí nghiệm đã chạy (các mốc chính đến hiện tại)
| EXP / File | Thay đổi chính | 15f CV (`FixedT55` / `AUC`) | Public LB (ID) | Kết luận |
|---|---|---:|---:|---|
| `exp004_ft_ens_v1` | Baseline EXP-003 + 4 CE5 fine-tune (`t=0.60`) | `0.6302` (`0.8101`) | `0.66918` (`58322632`) | Nền cũ |
| `exp005_v1` | + `ctx_ord(sp2, rb)` + `CompactQ10Residual` (`t=0.55`) | `0.6356` (`0.8233`) | `0.67214` | Vượt mạnh EXP-004 |
| `exp006_v1` | + `roberta_large` (T4 x2) + `HybQ(C=0.05)` | `0.6366` (`0.8288`) | `0.67286` (`59278737`) | Nâng nền lên #5 |
| `exp007_v2` | + `abs_specter2` + `oa_ref_knn`, bỏ StackQ rò rỉ | `0.63768` (`0.8249`) | `0.67489` (`59305386`) | Sạch 0% leakage |
| `exp011_v1` | + `EXP-011 PL` (`jpl3`) slot `0.09` + `eq12_iw` | `0.63791` (`0.8257`) | `0.67589` (`59355988`) | Giữ #5 |
| `exp011_v2` | Tăng `jpl3` lên `0.18` + `KeepCtx 0.32` | `0.63800` (`0.8262`) | **`0.67796`** (`59356071`) | Lên **Hạng #2** |
| **`exp013_v1`** | Đổi `eq12_iw` → `eq13_iw` (3 S2 emb) | `0.63784` (`0.8261`) | **`0.67799`** (`59390655`) | **Personal Best (#2 LB)** |
| `exp014_v1` | `EXP-011` recipe + S2 fill-in (`355/596`, `+983,+1778,-2357`) | `0.63851` (`0.8266`) | `0.67632` (`59470808`) | Tụt LB; đứng #3 cá nhân |
| `exp014_v2` | Tăng `J3_14` lên `0.23` (`+1208,+884,+1778,-2357`) | `0.63802` (`0.8268`) | `0.67487` (`59470831`) | Bắt nhầm bài `s2_url` |
| `exp014_v3` | Tăng `J3_14` lên `0.26`, bỏ `abs_sp2` (`+1581,...`) | `0.63763` (`0.8270`) | `0.67485` (`59470851`) | Đóng nhánh S2-TLDR |

### Đã kiểm tra
| Kiểm tra | Lệnh | Kết quả thật |
|---|---|---|
| Audit local EXP-013 | `.\.venv-gpu\Scripts\python.exe -m research.exp013_audit_local` | Exit 0 (`1450.1s`), lưu `outputs/research/exp013_local_audit.json` |
| Build & validate `exp013_v1` | `.\.venv-gpu\Scripts\python.exe -m scripts.build_exp013_submission` | `RESULT: VALID` (`596` dòng, `354` chọn, `0` tie, SHA `12e4bb220582...`) |
| Tải & cài EXP-014 (`s2fill_`) | `python -m kaggle kernels output namphmhong1/co3029-exp014-s2fill-t4x2 -p outputs\kaggle_exp014_raw` + script verify | `5/5` preset đủ `6,114` OOF + `596` Test (`n_test_seeds=3`), 100% hữu hạn |
| Audit local EXP-014 | `.\.venv-gpu\Scripts\python.exe -m research.exp014_audit_local` | Exit 0 (`81.4s`), lưu `outputs/research/exp014_local_audit.json` |
| Build & validate `exp014_v1..v3` | `.\.venv-gpu\Scripts\python.exe -m scripts.build_exp014_submission --all` | Cả 3 file `RESULT: VALID`, `0` tie, khớp `exp011_v2` với `max\|diff\|=4.98e-07` |
| Đối chiếu submission Kaggle | `python -m kaggle competitions submissions assignment-data-mining-261` | Khớp đầy đủ ID `#5–#13` và điểm Public LB |

Chưa kiểm tra: chưa chạy thử các hướng mới cho `EXP-015` (Cross-Family Teacher Distillation trên `exp008_texts.csv` và tối ưu riêng `eg` / multi-hop graph propagation).

### Còn lại & Rủi ro đã biết
- Chưa commit các thay đổi EXP-013/014 (chỉ commit khi sinh viên yêu cầu).
- Public LB chỉ tính trên **298/596 bài (50%)**, đổi 1–2 bài biên dao động `±0.0015–0.0020`. Chỉ nên nộp khi có thay đổi mô hình/tín hiệu thực sự mạnh và khác biệt (`Spearman < 0.99`), tránh vi chỉnh quanh `exp013_v1`.
- Nhớ nhắc sinh viên chọn tay 3 Final Submissions trước `2026-12-14` nếu muốn bảo hiểm Private LB (hiện auto-top-3 là `exp013_v1`, `exp011_v2`, `exp014_v1`).

### Bước tiếp theo đề xuất (`EXP-015` — vượt `#1 0.68281`, gap `0.00482`)
1. **Kiểm tra CPU trước (nhanh, chưa tốn quota Kaggle GPU):**
   - Tối ưu riêng nhánh xếp hạng **Expected Gain (`eg`)** (ranking pairwise/listwise trên 5 nhãn `1..5` + multi-hop Citation/Co-Author/Proceedings Graph propagation), đánh giá trên 15-fold giữ nguyên `pb` của `exp013_v1` hoặc tổ hợp chọn tốt hơn.
2. **Chạy `EXP-015` trên Kaggle `GPU T4 x2` dùng `data/interim/exp008_texts.csv` gốc sạch (KHÔNG dùng S2-TLDR):**
   - Sinh bộ soft pseudo-label **strictly fold-isolated** (15 outer folds + full, 0% leakage) từ tổ hợp **đa họ hoàn chỉnh `exp011_v2` / `exp013_v1` (`AUC 0.8262`)** — làm teacher mạnh hơn hẳn Stage-1 đơn lẻ (~`0.808`) của EXP-011.
   - Fine-tune Stage-2 PL cho các backbone còn thiếu hoặc rất hợp với teacher mới: **`intfloat/e5-large-v2`** (ở EXP-011 từng đạt `lics=0.7495` mạnh nhất dù **chưa hề chạy Stage-2 PL**!), **`FacebookAI/roberta-large`** và **`microsoft/deberta-v3-large`** (LLRD + 5× MSD Cosine Head + Hybrid Ordinal-RankNet, `torch.float16` trên T4 `cc=7.5` với warmup + grad norm check cẩn thận).
3. **Kiểm toán 15-fold & kiểm tra `298-paper bootstrap` + `TestW_T55` + đa dạng Test (`Spearman`)** trước khi build `exp015_v1.csv` cho ngày nộp mới (`>= 2026-12-08 07:00 VN`).
