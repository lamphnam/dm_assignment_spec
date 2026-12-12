# Experiment log — embedding-logreg

> Mỗi thí nghiệm là một mục. Không xoá mục cũ, kể cả thí nghiệm thất bại. Không ghi token hay thông tin cá nhân.

## Thông tin chung
- **Hướng tiếp cận:** dự đoán phân phối nhãn 1–5 và P(label>1) từ metadata + embedding của title; chọn bài theo ngưỡng P(label>1), sắp thứ tự theo gain kỳ vọng E[(y−1)/4].
- **Phương pháp đã học dùng (FR-04):** classification (logistic regression multinomial + binary).
- **Dữ liệu:** SHA-256 khớp docs/05 §1: **có** (`src/data.py::verify_checksums`, chạy mỗi lần load).
- **Validation protocol (`src/validation.py`):** StratifiedGroupKFold 5 fold theo label, group = title chuẩn hoá (duplicate cùng fold), seeds 0/1/2 → 15 fold. Train trên toàn bộ fold train (kể cả `iclp`), **chấm chỉ trên bài không thuộc `iclp`** của fold validation (test không có `iclp`); mỗi fold chấm khoảng 405 bài. Không dùng `id` làm feature (Q-10).
- **Scorer:** `tools/score.py` (qua T1–T9) được dùng lại qua `src/metric.py`.
- **Mốc tham chiếu cùng protocol:** random chọn hết 0.4957 ± 0.0156; oracle chọn hết + thứ tự đúng 0.5905; oracle bỏ label 1 + thứ tự đúng 0.7579 (không đạt được).
- **Baseline (rubric tiêu chí 6):** EXP-001 điểm trung bình theo venue = 0.5247 ± 0.0125.

Ghi chú về ngưỡng: `run_experiment.py` chọn ngưỡng trên chính 15 fold rồi báo điểm ở ngưỡng đó (hơi lạc quan). `research/analysis_exp003.py` kiểm tra lại: ngưỡng chọn "trung thực" (trên 4 fold còn lại) cho đúng 0.55 ở cả 5 fold seed 0.

---

## EXP-001 — Baseline: điểm trung bình theo venue
- **Ngày:** 2026-11-14   **Commit:** cd8f9ef   **Lệnh:** `python -m scripts.run_experiment --model venue_mean --name exp001_venue_mean`
- **Giả thuyết:** venue là tín hiệu mạnh nhất (docs/05 §4), nên baseline tối thiểu là xếp theo venue.
- **Kết quả:** CV 0.5247 ± 0.0125 (Q 0.356, R 1.000). Chọn tất cả 596/596. Gần bằng random (0.496) vì trong cùng venue priority bằng nhau → Kaggle tie-break theo `id` dạng text.
- **Có nộp không?** Không.

## EXP-002 — Logistic regression trên TF-IDF title + venue + year + authors
- **Ngày:** 2026-11-14   **Commit:** cd8f9ef (file sinh trước commit, SHA-256 `84a1f29f739b…`)   **Model:** `logreg_text`
- **Kết quả:** CV 0.5768 ± 0.0111 (Q 0.451, R 0.802), ngưỡng 0.50, chọn 416/596. **Public 0.59467**.
- **Chẩn đoán OOF (seed 0):** AUC P(y>1) = 0.70. Giữ cách chọn của model, thứ tự hoàn hảo → 0.605; chọn hoàn hảo, giữ thứ tự của model → 0.730 ⇒ **điểm mất chủ yếu ở bước chọn bài**.
- **Có nộp không?** Có, lượt #1.

## Sweep 1 (2026-11-14) — biến thể TF-IDF (15 fold, ngưỡng tối ưu trên chính fold)
| Biến thể | Score |
|---|---:|
| exp002 C=1 | 0.5780 |
| C=0.3 / C=3 | 0.5714 / 0.5774 |
| + binary head riêng | 0.5790 |
| + char n-gram (3–5) | **0.5893** |
| + one-hot venue×year | 0.5746 |
| + author target stats (LOO trong fold) | 0.5771 |
| + TE + char + binary head ("I") | **0.5931** |

## Sweep 2–3 — embedding pretrained của title
| Biến thể | Score |
|---|---:|
| Chỉ MiniLM / MPNet / SPECTER (không TF-IDF, không venue) | 0.5949 / 0.5960 / 0.5958 |
| I + MPNet / I + SPECTER | 0.6082 / 0.6082 |
| I + MPNet + kNN feature | 0.6114 |
| I + gộp 3 embedding + kNN | 0.6157 |
| I + gộp 3 embedding (trọng số 2) + kNN ("V") | **0.6178** |
| Ensemble trung bình xác suất của 3 model 1-embedding | 0.6163 |

## EXP-003 — embed_v1 = cấu hình V
- **Ngày:** 2026-11-14   **Commit:** cd8f9ef   **Model:** `embed_v1` (`src/models.py::EmbedLogReg`)
- **Kết quả:** CV 0.6178 ± 0.0097 (Q 0.515, R 0.773), ngưỡng 0.55, chọn 363/596. **Public 0.64656** (+0.052 so với EXP-002; CV +0.041).
- **Tái lập:** chạy 2 lần cho file giống hệt từng byte (SHA-256 `11645f1f4e2e…`) sau khi sửa thứ tự duyệt `set` tác giả (hash randomization) và khoá BLAS 1 luồng.
- **Có nộp không?** Có, lượt #2.

## Sweep 4 — embedding lớn hơn (cấu hình V, 15 fold)
| Embedding | Score |
|---|---:|
| bge-large / e5-large / gte-large / SciNCL | 0.6090 / 0.6142 / 0.6067 / 0.6132 |
| 4 model lớn gộp | 0.6146 |
| cả 7 model gộp | 0.6158 |
| **3 model cũ (= EXP-003)** | **0.6178** |
→ Model lớn hơn không giúp; title quá ngắn.

## Sweep 5 — ablation phía dữ liệu (15 fold)
| Thay đổi | Score | Δ |
|---|---:|---:|
| TF-IDF, text gốc không clean (so với đã clean 0.5931) | 0.5919 | −0.001 |
| V, bỏ `iclp` khỏi train | 0.6139 | −0.004 |
| V, bỏ 4 dòng trùng title có nhãn mâu thuẫn | 0.6176 | −0.000 |
| V, dùng authors điền thêm của nhóm trưởng | 0.6172 | −0.001 |
→ Mọi thay đổi phía dữ liệu đều trong nhiễu (std ≈ 0.01).

## Sweep 6 — cải thiện bước chọn (ensemble head, ngưỡng theo venue, HGB)
- **Bị dừng** theo yêu cầu trước khi có kết quả. Script: `research/sweeps/sweep6.py`.

## Research 2026-11-14 — `research/analysis_exp003.py` (OOF seed 0)
Tóm tắt trong `handoff/claude/20261114-score-research.md`. Kết quả máy đọc được: `outputs/research/summary_exp003.json`.

## Research — abstract (chỉ train, 5 fold seed 0, ngưỡng trung thực) — `research/abstract_cv.py`
| Biến thể | Score | AUC |
|---|---:|---:|
| A exp003 (title) | 0.6157 ± 0.0078 | 0.788 |
| B + embedding title+abstract (MiniLM) | 0.6117 ± 0.0113 | 0.781 |
| C abstract thay embedding title (MiniLM) | 0.5920 ± 0.0131 | 0.746 |
| + title[SEP]abstract (SPECTER) | 0.6078 ± 0.0136 | 0.788 |
| SPECTER abstract thay embedding title | 0.5967 ± 0.0100 | 0.764 |
| + title+TLDR (MiniLM) | 0.6105 ± 0.0092 | 0.783 |
| TLDR thay embedding title | 0.5996 ± 0.0091 | 0.754 |
→ Abstract/TLDR không giúp.

## Research — tương tác embedding × venue — `research/venue_interaction_cv.py`
| Biến thể | Score | AUC |
|---|---:|---:|
| A exp003 | 0.6157 ± 0.0078 | 0.788 |
| + emb × venue w=1 | 0.6164 ± 0.0053 | 0.787 |
| + emb × venue w=2 | 0.6105 ± 0.0088 | 0.782 |
→ Không giúp (trong nhiễu).

## EXP-004 (research) — fine-tune encoder TRONG từng fold — `research/finetune_cv.py`, `research/finetune_combine.py`
- **Ngày:** 2026-11-14 (đêm, 03:30–05:00 giờ VN). **Môi trường:** `.venv-gpu` (torch 2.15.0+cu132, RTX 3050 Laptop 4 GB),
  các gói khác cùng phiên bản `requirements.txt`. `.venv` (CPU) giữ nguyên để tái lập EXP-003.
- **Giả thuyết:** điểm mất ở bước chọn (AUC 0.788) và model tuyến tính trên embedding đóng băng đã bão hoà;
  fine-tune encoder có giám sát sẽ tăng AUC P(y>1).
- **Chống leak:** mỗi fold load lại checkpoint pretrained và fine-tune **chỉ trên phần train của fold**; fold validation đóng vai test.
- **Protocol:** folds của `src/validation.py`, chấm bài không thuộc `iclp`, ngưỡng chọn trung thực (chọn trên các fold còn lại cùng seed,
  lưới 0.30–0.80 bước 0.025). Δ là chênh lệch **ghép cặp** từng fold so với A = exp003 (cùng fold, cùng cách chọn ngưỡng).
- **Phương pháp:** input `"<venue> <year>: <title>"`; CE = encoder + head tuyến tính, BCE trên y>1, 4 epoch, lr 2e-5 (head 1e-3), batch 32;
  CE5 = head 5 lớp, softmax CE trên nhãn 1..5 (cho cả P(y>1) và E[gain]); SF = SetFit (cặp contrastive theo y>1, CosineSimilarityLoss) + logistic head.
  Ghép: P(y>1) = sigmoid(trung bình logit); thứ tự = trung bình E[gain].
- **Tốc độ:** GPU nhanh hơn CPU ~15–30 lần (SetFit 1.6 → 0.054 s/bước; CE 0.69 → 0.046 s/bước). Một fold MiniLM (SF+CE) ~95 s.

### Seed 0 (5 fold) — từng thành phần (A = 0.6157 ± 0.0078, AUC 0.788)
| Biến thể | AUC | Score | Δ |
|---|---:|---:|---:|
| F0 MiniLM đóng băng + logistic head (tham chiếu) | 0.732 | 0.5940 | −0.022 |
| SF MiniLM 10 vòng / A+SF | 0.755 / 0.796 | 0.6191 / 0.6199 | +0.003 / +0.004 |
| SF 1 vòng, 2 vòng (A+SF) | 0.790 / 0.792 | 0.6155 / 0.6164 | −0.000 / +0.001 |
| CE MiniLM 2 / 4 / 8 epoch (A+CE) | 0.796 / 0.800 / 0.801 | 0.6180 / 0.6214 / 0.6232 | +0.002 / +0.006 / +0.008 |
| CE MiniLM không tiền tố venue/year (A+CE) | 0.802 | 0.6215 | +0.006 |
| CE riêng MiniLM / MPNet / SPECTER / SciNCL | 0.788 / 0.795 / 0.786 / 0.786 | 0.6216 / 0.6216 / 0.6155 / 0.6144 | +0.006 / +0.006 / −0.000 / −0.001 |
| A+CE MiniLM / MPNet / SPECTER / SciNCL | 0.800 / 0.805 / 0.801 / 0.801 | 0.6214 / 0.6222 / 0.6186 / 0.6241 | +0.006 / +0.007 / +0.003 / +0.008 |
| A+CE5 MiniLM / MPNet | 0.801 / 0.800 | 0.6137 / 0.6237 | −0.002 / +0.008 |
| Chỉ đổi thứ tự: eg trung bình A + CE5 (MiniLM / MPNet) | 0.788 | 0.6180 / 0.6178 | +0.002 / +0.002 |
| A[CE] / A[SF]: thay khối embedding trong exp003 bằng embedding đã fine-tune | 0.76–0.79 | 0.611–0.619 | −0.004…+0.003 |
→ CE tốt hơn SetFit; SetFit nhiễu và không ổn định theo số vòng. Thay embedding trong exp003 không giúp (feature train bị tách quá mức).
→ Score theo fold nhiễu hơn AUC nhiều: hai biến thể cùng AUC 0.801 có thể lệch 0.008 Score.

### Seed 0 — tổ hợp (`research/finetune_combine.py`)
| Tổ hợp | AUC | Score | Δ (SE), số fold tốt hơn |
|---|---:|---:|---:|
| A + 3 CE (MiniLM, MPNet, SPECTER) | 0.808 | 0.6228 | +0.007 (0.001), 5/5 |
| 3 CE, không A | 0.805 | 0.6260 | +0.010 (0.001), 5/5 |
| Chỉ thứ tự: eg = trung bình A + CE5 MiniLM + CE5 MPNet | 0.788 | 0.6183 | +0.003 (0.0005), 5/5 |
| **C1:** A + 3 CE, eg trung bình | 0.808 | 0.6253 | +0.010 (0.002), 5/5 |
| **C2:** 3 CE (không A), eg trung bình | 0.805 | 0.6305 | +0.015 (0.002), 5/5 |
| C1 với 4 CE (+SciNCL) | 0.809 | 0.6312 | +0.016 (0.003), 5/5 |
| C2 với 4 CE (+SciNCL) | 0.806 | 0.6276 | +0.012 (0.003), 5/5 |
→ C1 và C2 đổi chỗ cho nhau khi thêm/bớt một encoder: chênh lệch giữa chúng là nhiễu (±0.005). Đây là tổ hợp tốt nhất trong nhiều
tổ hợp thử trên seed 0, nên **lạc quan**; C1/C2 được chốt trước khi chạy seed 1–2 để xác nhận.

### Xác nhận seed 1–2 (10 fold mới), cấu hình chốt trước: CE 4 epoch cho 4 encoder, CE5 cho MiniLM/MPNet
A (seed 1–2) = 0.6179, AUC 0.791.
| Thành phần | A+CE AUC | A+CE Δ (seed 1–2) | Δ seed 0 |
|---|---:|---:|---:|
| MiniLM | 0.807 | +0.0060 | +0.0057 |
| MPNet | 0.802 | +0.0064 | +0.0065 |
| SPECTER | 0.802 | +0.0088 | +0.0029 |
| SciNCL | 0.807 | +0.0071 | +0.0084 |
| Chỉ thứ tự (eg + CE5 MiniLM / MPNet) | 0.791 | +0.0000 / +0.0009 | +0.0023 / +0.0021 |
→ Bước chọn: cải thiện **lặp lại** trên seed mới. Bước thứ tự (CE5): gần 0, không xác nhận được.

### 15 fold (seed 0, 1, 2) — `research/finetune_combine.py`, A = 0.6172 (ngưỡng trung thực), AUC 0.790
| Tổ hợp | AUC | Score | Δ paired (SE), fold tốt hơn |
|---|---:|---:|---:|
| A + 4 CE | 0.810 | 0.6296 | +0.0124 (0.0021), 15/15 |
| **C1 = A + 4 CE, eg trung bình A + CE5 MiniLM + CE5 MPNet** | **0.810** | **0.6307** | **+0.0135 (0.0022), 15/15** |
| C2 = 4 CE (không A), eg trung bình | 0.808 | 0.6280 | +0.0108 (0.0023), 13/15 |
| Chỉ thứ tự (eg trung bình) | 0.790 | 0.6183 | +0.0011 (0.0004), 12/15 |
| C1 + bagging (mỗi encoder thêm 1 lần fine-tune seed khác) | 0.8105 | 0.6277 | +0.0105 (0.0018), 14/15 |
→ Bagging không giúp (AUC bão hoà ~0.81). Chọn **C1 không bagging = model `ft_ens_v1`**.

Theo đúng quy trình của `run_experiment.py` (ngưỡng chọn trên chính 15 fold, lưới 0.05) áp lên OOF research
(`scripts/finalize_from_oof.py`): **A = 0.6178 ± 0.0097 (trùng khít EXP-003)**; `ft_ens_v1` = **0.6302 ± 0.0091** (Q 0.523, R 0.796),
ngưỡng 0.60, **Δ +0.0123**; bản bagging 0.6306 ± 0.0084. Chưa đạt mức +0.015 đặt ra ban đầu; sinh viên đồng ý vẫn đề cử bản tốt nhất.

## EXP-004 — `ft_ens_v1` = C1 (model production)
- **Ngày:** 2026-11-14 (05:20 giờ VN)   **Model:** `ft_ens_v1` (`src/models.py::FineTuneEnsemble`, huấn luyện ở `src/finetune.py`)
- **Lệnh:** `.venv-gpu\Scripts\python.exe -m scripts.finalize_from_oof --model ft_ens_v1 --name exp004_ft_ens_v1 --parity`
  (CV lấy từ OOF research 15 fold, chọn ngưỡng đúng như `run_experiment.py`; fit cuối trên toàn train bằng code production).
- **Thành phần:** chọn bài = sigmoid(trung bình logit) của exp003 (binary head) + CE fine-tune của MiniLM, MPNet, SPECTER, SciNCL;
  thứ tự = trung bình E[gain] của exp003 + CE5 MiniLM + CE5 MPNet. Mỗi fit = 1 logistic exp003 + 6 lần fine-tune (~4 phút trên RTX 3050).
- **Kết quả:** CV **0.6302 ± 0.0091** (Q 0.523, R 0.796), ngưỡng 0.60; EXP-003 cùng quy trình 0.6178 ± 0.0097 → **+0.0123**.
  AUC P(y>1) 0.790 → 0.810. Paired honest: +0.0135 (SE 0.0022), tốt hơn ở 15/15 fold.
- **Parity code production và code research** (seed 0, fold 0): AUC 0.815 = 0.815, Score 0.6282 = 0.6282, tương quan pb = 1.0.
- **Test:** chọn 353/596 (cav 118, kr 115, lics 84, lpnmr 36); mean pb 0.635. So với EXP-003: cùng chọn 311, bỏ 52, thêm 42;
  Spearman thứ tự trong phần chung 0.913.
- **File:** `submissions/exp004_ft_ens_v1.csv`, SHA-256 `a89e78ee4b4f…`, validator VALID. `outputs/exp004_ft_ens_v1/report.json`.
- **Có nộp không?** Có, lượt #3 (sinh viên tự nộp, 2026-11-13 22:24 UTC). **Public 0.66918** (EXP-003: 0.64656; +0.0226),
  hạng 8 lúc nộp. CV lệch LB +0.039 (EXP-003: +0.029); Public chỉ 298 bài, std ~0.015–0.02, nên mức tăng Public lớn hơn CV là bình thường.
- **Phương pháp đã học (FR-04):** classification. Fine-tune encoder là phần mở rộng ngoài môn, cần trích dẫn: sentence-transformers
  (Reimers & Gurevych, 2019), SetFit (Tunstall et al., 2022, đã thử, không dùng), các checkpoint HF trong `src/embeddings.py`.

## Sau EXP-004 — phiên 2 (2026-11-14 tối), theo `handoff/claude/20261114-score-plan.md`
- **Mốc so sánh:** **EXP-004** (`ft_ens_v1`), ghép cặp trên cùng (seed, fold). Công cụ mới `research/ens_compare.py` báo hai con số:
  *honest* (ngưỡng chọn trên các fold còn lại cùng seed, lưới 0.30–0.80 bước 0.025) và *run_exp* (đúng quy trình đã cho EXP-004 0.6302:
  một ngưỡng cho cả 15 fold, lưới 0.05). Kiểm tra công cụ: EXP-004 tái tạo **honest 0.6307, run_exp 0.6302 ± 0.0091, t = 0.60**; bagging tái tạo run_exp 0.6306.
- **Tiêu chí nộp (sinh viên quyết, 2026-11-14 tối):** "chỉ cần tốt hơn lần trước". Agent áp dụng: trên 15 fold, **cả** Δ honest ghép cặp **và**
  Δ run_exp so với EXP-004 đều > 0 (một mình mỗi thước đo có thể đổi dấu ở mức ±0.003, ví dụ bagging: honest −0.003, run_exp +0.0004).

### P1a/P1b — stacking, calibration và thứ tự (`research/stack_cv.py`, chỉ dùng OOF có sẵn, không train lại encoder)
- Biến thể khai báo trước trong docstring. Stacker = logistic regression fit **lồng**: với (seed s, fold k) fit trên OOF của 4 fold còn lại cùng seed.
- `pm` (P(y>1) của head multinomial exp003) được tính lại cho 15 fold: `outputs/research/oof_A5_s*_f*.pkl`, khớp cache (max|Δ| 3e-7).

| Biến thể | AUC | Δ honest seed 0 | Δ honest seed 1–2 | Δ honest 15 fold (SE), fold tốt hơn | Δ run_exp |
|---|---:|---:|---:|---:|---:|
| ST1: LR trên 5 logit (A + 4 CE) | 0.8099 | −0.0079 | −0.0019 | −0.0039 (0.0015), 3/15 | −0.0024 |
| ST2: ST1 + logit P(y>1) của 2 CE5 | 0.8103 | −0.0047 | −0.0053 | −0.0051 (0.0011), 2/15 | −0.0028 |
| ST3: ST1 + one-hot venue | 0.8072 | −0.0086 | −0.0050 | −0.0062 (0.0016), 3/15 | −0.0030 |
| O1: thứ tự = pb_EXP004 × trung bình E[gain \| y>1] (A, CE5×2) | 0.8101 | −0.0003 | +0.0001 | −0.0000 (0.0002), 7/15 | −0.0000 |
| O2: thứ tự = pb_EXP004 × E_A[gain \| y>1] | 0.8101 | −0.0023 | −0.0004 | −0.0010 (0.0004), 2/15 | −0.0010 |
| O1/O2 với pb của ST1–3 | | −0.005…−0.011 | −0.002…−0.006 | | |
- Stacker đúng là sửa calibration (mean pb 0.648 → 0.614 = tỉ lệ thật) và học trọng số (trung bình: A 0.25, MiniLM 0.21, SciNCL 0.13, MPNet 0.09,
  SPECTER 0.07; tổng 0.75 < 1, tức "hạ nhiệt"), nhưng **Score giảm**. Lý do khả dĩ: ngưỡng đã được tune nên calibration không đem lại gì,
  còn trọng số fit riêng từng fold thêm phương sai.
- → **P1 âm hoặc bằng 0. Giữ trung bình logit trọng số đều và thứ tự của EXP-004.** Không lặp lại.

### P2a — thêm encoder CE (`research/queue_p2a_s0.txt`, rồi `queue_p2a_s12.txt`), cùng công thức CE với EXP-004
- 7 checkpoint mới (thêm vào `src/embeddings.py::MODELS`): `e5_base` (intfloat/e5-base-v2, tiền tố "query: "), `bge_base`
  (BAAI/bge-base-en-v1.5), `gte_base` (thenlper/gte-base), `specter2` (allenai/specter2_base), `scibert` (allenai/scibert_scivocab_uncased),
  `minilm_l12` (all-MiniLM-L12-v2), `distilroberta` (all-distilroberta-v1). Tiền tố e5 được thêm cả ở `src/finetune.py` (parity production).
- **Quy tắc chốt lúc 20:06**, khi mới có seed 0 của 2/7 encoder và chưa có kết quả seed 1–2 nào: chạy seed 1–2 cho **cả 7** encoder
  (không bước chọn nào quyết định việc chạy). Hai ứng viên: **C_all** = EXP-004 + 7 encoder; **C_sel** = EXP-004 + các encoder có Δ seed 0 > 0.

Seed 0, từng encoder (A = exp003; Δ so với A, giống bảng EXP-004) và khi thêm vào EXP-004 (Δ ghép cặp honest so với **EXP-004**):
| Encoder | F0 (đóng băng) AUC | CE AUC | A+CE AUC | A+CE Δ vs A | EXP-004 + enc: AUC | Δ vs EXP-004, fold tốt hơn |
|---|---:|---:|---:|---:|---:|---:|
| (EXP-004 dùng) MiniLM / MPNet / SPECTER / SciNCL | 0.73–0.74 | 0.786–0.795 | 0.800–0.805 | +0.003…+0.008 | (0.8085) | — |
| e5_base | 0.778 | 0.794 | 0.805 | +0.0085 | 0.8098 | −0.0010, 1/5 |
| bge_base | 0.767 | 0.790 | 0.801 | +0.0024 | 0.8087 | −0.0027, 1/5 |
| gte_base | 0.759 | 0.785 | 0.799 | +0.0002 | 0.8082 | −0.0037, 0/5 |
| specter2 | 0.777 | 0.800 | 0.809 | +0.0053 | 0.8105 | **+0.0019, 4/5** |
| minilm_l12 | 0.724 | 0.791 | 0.802 | +0.0044 | 0.8088 | −0.0016, 3/5 |
| distilroberta | 0.751 | 0.804 | 0.810 | +0.0030 | 0.8118 | −0.0024, 1/5 |
| scibert | 0.783 | 0.797 | 0.808 | +0.0006 | 0.8105 | **+0.0006, 3/5** |
| C_all (EXP-004 + 7) | | | | | 0.8124 | −0.0027, 2/5 |
→ Theo quy tắc: **C_sel = EXP-004 + specter2 + scibert**. Từng encoder mới ngang hoặc hơn 4 encoder cũ, nhưng thêm vào ensemble thì gần như không đổi
(AUC +0.000…+0.004, Score trong nhiễu): **bão hoà**. Thời gian CE: ~30 s/fold (base), ~16 s/fold (MiniLM-L12, DistilRoBERTa).

### P2b — input / siêu tham số CE (seed 0, `research/queue_p2bc_s0.txt`); P2c — fine-tune với abstract (chỉ train)
Cờ mới của `research/finetune_cv.py`: `--text {title,authors,abstract,tldr}`, `--max-len`, `--freeze-below`. Mặc định giữ nguyên EXP-004.
| Biến thể (seed 0) | F0 AUC | CE AUC | A+CE Δ vs A | Thay vào EXP-004: Δ vs EXP-004 | Thêm vào EXP-004: Δ |
|---|---:|---:|---:|---:|---:|
| MiniLM, text + `" \| authors"` | 0.721 | 0.779 (title: 0.788) | +0.0037 | −0.0020, 2/5 | −0.0011, 2/5 |
| MPNet, lr 5e-5 (gốc 2e-5) | 0.736 | 0.792 (gốc 0.795) | +0.0027 | −0.0020, 2/5 | −0.0041, 1/5 |
| **P2c** MiniLM, title + abstract (fallback TLDR), max 256 token | 0.689 | **0.745** | −0.0012 | −0.0044, 1/5 | −0.0023, 1/5 |
| MPNet + authors / + abstract (256) | CUDA OOM trên 4 GB → chạy lại max 128 token (`queue_p2bc_rerun.txt`) | | | | |
→ Authors trong text và lr cao hơn: kém hơn. **Abstract làm CE kém hẳn** (AUC 0.788 → 0.745), khớp kết quả với embedding đóng băng:
**không có lý do để xin Q-07 cho abstract.** (Đo chỉ trên train; test không dùng dữ liệu ngoài.)

#### P2a — xác nhận seed 1–2 (cả 7 encoder, 10 fold mới) và 15 fold — `outputs/research/ens_compare_p2a_*.json`
| Cấu hình | AUC 15 fold | Δ honest seed 1–2 (fold tốt hơn) | Δ honest 15 fold (SE), fold tốt hơn | Δ run_exp (CV, t) |
|---|---:|---:|---:|---:|
| EXP-004 (mốc) | 0.8101 | — | — | 0.6302 ± 0.0091, t 0.60 |
| **C_sel** = EXP-004 + specter2 + scibert (chọn trên seed 0) | 0.8125 | **−0.0020 (3/10)** | −0.0008 (0.0009), 7/15 | −0.0000 |
| **C_all** = EXP-004 + 7 encoder | 0.8141 | **−0.0009 (4/10)** | −0.0015 (0.0014), 6/15 | +0.0005 (0.6306 ± 0.0090) |
| từng encoder thêm vào EXP-004 (15 fold) | 0.8100–0.8133 | −0.0011…+0.0002 | −0.0018…+0.0008 | −0.0002…+0.0010 |
→ **Không ứng viên nào đạt tiêu chí** (cần cả Δ honest và Δ run_exp > 0). C_sel được chọn trên seed 0 (+0.0016) nhưng âm trên seed 1–2: đúng kiểu chọn theo nhiễu.
AUC tăng tới +0.004 nhưng Score không tăng: ở mức AUC 0.81, thêm encoder chỉ title **không còn chuyển thành điểm**. Hướng P2a đóng lại.

### P3a-lite — encoder lớn, chỉ fine-tune 8 lớp trên (không cần `peft`), seed 0 — `research/queue_p2bc_rerun.txt`
- `--freeze-below 16`: embeddings + 16/24 lớp dưới đóng băng và **lưu ở bf16** (lần đầu để fp32 thì CUDA OOM trên 4 GB), 8 lớp trên + head
  train như CE. Khoảng 44 s/fold.
| Encoder | F0 AUC | CE AUC | A+CE Δ vs A | Thêm vào EXP-004: AUC, Δ honest (fold tốt hơn) |
|---|---:|---:|---:|---:|
| e5-large-v2, top 8 | 0.764 | 0.792 (fold 0: 0.826, các fold khác 0.775–0.793) | +0.0025 | 0.8092, −0.0043 (1/5) |
| bge-large-en-v1.5, top 8 | 0.758 | 0.789 | +0.0036 | 0.8090, −0.0042 (0/5) |
| cả hai | | | | 0.8093, −0.0002 (2/5) |
→ Không hơn encoder cỡ base. Đóng hướng. (MPNet + authors / + abstract: OOM cả ở 128 token với batch 32; không chạy lại vì bản MiniLM đã âm rõ.)

### `doi` làm feature — `research/doi_feature_cv.py` (CPU, sklearn)
- `doi` chưa từng được dùng làm feature. Feature: one-hot "series" = prefix DOI + chữ đầu hậu tố (vd. `10.4204/eptcs`, `10.24963/kr`,
  `10.1109/lics`), hoặc `s2_url` / `ceur` / `other_url`; nhóm có < 5 bài trong fold train bị bỏ. **Không** dùng số trong hậu tố
  (vị trí bài trong tập kỷ yếu, gần với artifact `id` của Q-10).
- Train: trong cùng venue, tỉ lệ y>1 khác nhau vừa phải (cav: 10.1109 0.69 (n 42), 10.1007 0.53, EPTCS 0.29 (n 14), ceur 0.11 (n 9));
  lics 10.1109/10.1145 gần như trùng với năm.
| Biến thể | AUC | Δ honest seed 0 | Δ honest seed 1–2 | Δ honest 15 fold, fold tốt hơn | Δ run_exp |
|---|---:|---:|---:|---:|---:|
| A' = exp003 + doi series, so với A | 0.7914 (A 0.7901) | −0.0016 | −0.0012 | −0.0013, 6/15 | −0.0007 |
| EXP-004 với A' thay A, so với EXP-004 | 0.8106 | +0.0002 | −0.0006 | −0.0003, 6/15 | +0.0003 |
→ Trong nhiễu, không đạt tiêu chí. Đóng hướng.

### Phân tích lỗi EXP-004 theo venue (OOF 15 fold, ngưỡng 0.60) — chất liệu cho phần Insights
| Venue | Bài/seed | Tỉ lệ y>1 | AUC A → EXP-004 | Tỉ lệ chọn | Precision | Recall | Spearman thứ tự trong phần chọn |
|---|---:|---:|---:|---:|---:|---:|---:|
| cav | 657 | 0.543 | 0.780 → 0.792 | 0.507 | 0.760 | 0.710 | 0.55 |
| kr | 661 | 0.732 | 0.773 → 0.796 | 0.794 | 0.829 | 0.899 | 0.46 |
| lics | 604 | 0.523 | 0.724 → **0.762** | 0.492 | 0.731 | 0.688 | 0.45 |
| lpnmr | 116 | 0.819 | 0.890 → 0.914 | 0.853 | 0.909 | 0.947 | 0.71 |
→ lics vẫn khó nhất nhưng là venue fine-tune giúp nhiều nhất (+0.038 AUC).
**Khoảng trống (cùng tập chọn của EXP-004):** thứ tự hoàn hảo +0.019; thứ tự ngẫu nhiên −0.053; chọn hoàn hảo +0.111.
Thứ tự hiện tại đã lấy ~74% đòn bẩy thứ tự; nút thắt là bước chọn (AUC 0.81).

### Thứ tự: thêm CE5 (`research/queue_ce5_more_s0.txt`), seed 0
- Một ứng viên khai báo trước (20:35): thứ tự = trung bình E[gain] của A + CE5 của MiniLM, MPNet (như EXP-004) **và** SPECTER, SciNCL,
  specter2, e5_base; chọn bài giữ nguyên pb của EXP-004.
| Biến thể (seed 0) | Δ honest vs EXP-004 (SE), fold tốt hơn |
|---|---:|
| + CE5 SPECTER / SciNCL / specter2 / e5_base (từng cái) | −0.0006 / +0.0004 / +0.0004 / +0.0000 |
| **Ứng viên: + cả 4** | **+0.0001 (0.0003), 3/5** |
→ Bằng 0, nên không chạy xác nhận seed 1–2 (xác nhận một tín hiệu bằng 0 chỉ có thể sinh "cải thiện" do nhiễu). Thứ tự cũng đã bão hoà với ensemble CE5.

### Kết luận phiên 2 (2026-11-14 tối)
- **Không có ứng viên nào tốt hơn EXP-004** theo tiêu chí đã chốt. Không tạo file nộp mới. EXP-004 vẫn là bản tốt nhất (CV 0.6302, Public 0.66918).
- Bằng chứng nhất quán: với thông tin hiện có (title, venue, year, authors, doi), bước chọn bài kẹt ở **AUC ≈ 0.81**.
  Thêm encoder (7 base + 2 large), stacking, đổi input/siêu tham số, thêm feature `doi` đều cho AUC +0.000…+0.004 và Score trong nhiễu (|Δ| ≤ 0.002).
  Thứ tự đã lấy ~74% đòn bẩy và cũng bão hoà.
- GPU dùng khoảng 1 giờ 30 phút (19:57–21:27). Powercfg đã được trả về như cũ lúc 21:30.

### Metadata Semantic Scholar (citation count, publicationTypes) — CHỈ TRAIN, để quyết định có hỏi Q-07 không — `research/citation_signal_cv.py`
- Dữ liệu: `data/external/s2_train.jsonl` (2266/2469 bài train có citationCount). Test không có và không được lấy khi Q-07 chưa trả lời.
- Feature thêm vào exp003: log1p(citations), cờ thiếu, log1p(citations) trừ trung bình cùng năm (fold-train), one-hot publicationTypes.
| Biến thể | AUC | Δ honest seed 0 / seed 1–2 | Δ honest 15 fold, fold tốt hơn | Δ run_exp |
|---|---:|---:|---:|---:|
| A' = exp003 + metadata S2, so với A | 0.7898 (A 0.7901) | −0.0042 / −0.0027 | −0.0032, 4/15 | −0.0013 |
| EXP-004 với A' thay A | 0.8103 | +0.0004 / +0.0015 | +0.0011, 9/15 | −0.0003 |
→ AUC không đổi: nhãn **không** phản ánh mức trích dẫn. Không có lý do hỏi Q-07 cho metadata S2 (cùng kết luận với abstract).

---

## Hướng mới sau khi Q-10 được duyệt (2026-12-02) — Q-10 Proceedings Structure + Context-Aware Ordinal Fine-Tuning

- **Quy tắc:** Ngày 2026-11-25 giảng viên duyệt Q-10 và cho phép tự do đặc trưng/mô hình hợp lệ (vẫn tuân thủ INT-04, INT-06, INT-07 và công khai NFR-05/06).
- **Phát hiện cấu trúc dữ liệu (`id` + `doi`):** Mỗi khối `(venue, year)` là chuỗi sub-conference / workshop / volume kỷ yếu liên tiếp theo `id` (ví dụ `kr 2019` = workshop KR4HC y học `Label 3–5` rồi đến Krypto-Tag mật mã `Label 1`; `cav 2020` = CAV LNCS rồi đến IEEE CAVS `Label 4–5`). 91.4% bài test có bài train kề ở `|Δid| = 1` (99.0% ở `|Δid| ≤ 2`). Tự tương quan phần dư thứ tự EXP-004 tại `lag=1` là `r = +0.1194`.

### Giai đoạn 1: Q-10 + Graph + Clustering (CPU, 15 fold — `src/features_q10.py`, `research/exp005_tabular_cv.py`)
- Dùng 5-fold inner OOF nghiêm ngặt cho mọi đặc trưng từ nhãn để tránh lỗi nghịch đảo LOO (`−own_y/(N−1)`) khiến cây quyết định overfit (`tr_AUC 0.9997, va_AUC 0.6265` → sau khi sửa còn `va_AUC 0.7959` trên fold 0).
- Kết quả 15 fold so với **EXP-004** (AUC `0.8101`, honest `0.6307`, run_exp `0.6302 ± 0.0091`):

| Mô hình / Tổ hợp | AUC | honest (Δ vs EXP-004) | run_exp (Δ) |
|---|---:|---:|---:|
| `tab_lgbm` (LightGBM binary + L2 + 4-head ordinal) | 0.7902 | 0.6157 (−0.0150) | 0.6165 (−0.0136) |
| `tab_xgb` (XGBoost binary + L2 + 4-head ordinal) | 0.7883 | 0.6157 (−0.0150) | 0.6156 (−0.0146) |
| `tab_hgb` (HistGradientBoosting) | 0.7883 | 0.6156 (−0.0151) | 0.6167 (−0.0135) |
| `embed_q10` (TF-IDF + 7-emb + Q-10/Graph/Cluster LogReg) | 0.8038 | 0.6219 (−0.0088; +0.0047 vs EXP-003) | 0.6235 (−0.0066) |
| `0.50*E4 + 0.30*embed_q10 + 0.20*gbdt` | 0.8151 | 0.6324 (+0.0017, 10/15, 3/3 seed +) | 0.6316 (+0.0014) |
| `0.50*E4 + 0.50*embed_q10` | 0.8163 | 0.6315 (+0.0008, 12/15) | 0.6321 (+0.0020) |

### Giai đoạn 2: Context-Aware Ordinal Multi-Task Fine-Tuning trên GPU (`research/finetune_ordinal_cv.py`)
- Input kèm ngữ cảnh hàng xóm `id` không nhãn: `"<venue> <year> p<decile>/10 <doi_type>: <title> | prev: <prev> | next: <next>"` (NFR-05).
- 4 đầu ra ordinal tích luỹ $P(y \ge 2..5)$ với trọng số BCE `(1.5, 1.0, 1.0, 1.0)`: `pb = q2`, `eg = mean(q2..q5)`.
- `deberta_v3_base` gặp CUDA OOM trên RTX 3050 4 GB cả ở `bs=8, max_len=128` (do ma trận vocab 128K). `mpnet` seeds 1–2 bị paging VRAM WDDM ở `bs=16` và được dừng theo yêu cầu sau khi `specter2` + `roberta_base` đã xác nhận đủ 15 fold.

| Thử nghiệm (Seed 0, 5 fold; mốc E4 = 0.8085 / 0.6312) | AUC | 0.5*E4 + 0.5*enc AUC | 0.5*E4 + 0.5*enc honest (Δ) |
|---|---:|---:|---:|
| `ft_ord_noctx_specter2` (đối chứng không ngữ cảnh) | 0.8068 | 0.8133 | 0.6306 (−0.0006) |
| `ft_ord_ctx_specter2` (có ngữ cảnh hàng xóm `id`) | 0.8067 | **0.8164** | **0.6316 (+0.0004)** |
| `ft_ord_ctx_scincl` | 0.8008 | 0.8144 | 0.6282 (−0.0030) |
| `ft_ord_ctx_mpnet` | 0.7961 | 0.8093 | 0.6281 (−0.0031) |
| `ft_ord_ctx_roberta_base` | 0.7960 | **0.8186** | 0.6293 (−0.0019) |
| `0.5*E4 + 0.5*(specter2 + roberta_base)` (seed 0) | — | **0.8208** | **0.6332 (+0.0020, 4/5)** |

Xác nhận 15 fold (seeds 0, 1, 2):
- `0.5*E4 + 0.5*ft_ord_ctx_specter2`: AUC `0.8168`, honest `0.6327` (`+0.0020`, `9/15`; seeds 1–2 `+0.0027`), run_exp `0.6324` (`+0.0022`).
- `0.5*E4 + 0.5*ft_ord_ctx_roberta_base`: AUC `0.8189`, honest `0.6308` (`+0.0001`, `7/15`; seeds 1–2 `+0.0011`), run_exp `0.6327` (`+0.0026`).

### Giai đoạn 3: Ensemble đa họ + Compact Q-10 & Decision Policy (`research/exp005_ensemble.py`)
| Tổ hợp (15 fold; mốc EXP-004: AUC 0.8101, honest 0.6307, run_exp 0.6302) | AUC | honest (Δ, fold+, seeds) | run_exp (Δ) |
|---|---:|---:|---:|
| `0.5*E4 + 0.5*ctx_avg(specter2, roberta_base)` | 0.8216 | 0.6318 (+0.0011, 9/15) | 0.6338 (+0.0036) |
| `MF1 (0.4E4 + 0.4ctx + 0.12eq10 + 0.08gbdt)` | 0.8227 | 0.6325 (+0.0018, 10/15) | 0.6345 (+0.0043) |
| `NestedStack(C=0.05)` | **0.8284** | 0.6345 (+0.0038, 10/15, s12 +0.0034) | **0.6356 (+0.0054)** |
| **`0.5*E4 + 0.5*ctx_avg + 0.35*q10_res` (`EXP-005`)** | **0.8233** | **0.6356 (+0.0049, 12/15, {+0.0040, +0.0032, +0.0075})** | **0.6355 ± 0.0077 (+0.0054)** |

## EXP-005 — `exp005_v1` (model production)
- **Ngày:** 2026-12-02   **Model:** `exp005_v1` (`src/models.py::EXP005Ensemble`, `src/finetune_ordinal.py::ContextOrdinalEncoder`)
- **Lệnh:** `.venv-gpu\Scripts\python.exe -m scripts.finalize_exp005 --name exp005_v1 --parity`
- **Thành phần:**
  - `0.5 * EXP-004 (ft_ens_v1)` + `0.5 * ContextOrdinalEncoder(specter2, roberta_base)` (4-head ordinal BCE trên ngữ cảnh hàng xóm `id`) + `CompactQ10Residual` (`+0.35 * z_q10` logit, `+0.40 * g_q10` gain, fit trên 14 đặc trưng Q-10 bằng 5-fold inner OOF).
- **Kết quả CV (15 fold):** **AUC `0.8233`** (`+0.0132` so với EXP-004), **honest `0.6356`** (`+0.0049`, SE `0.0017`, tốt hơn ở `12/15` fold, cả 3 seed đều dương), **run_exp `0.6355 ± 0.0077`** (`Q=0.5178, R=0.8241`, ngưỡng `0.55`, **`+0.0054`** so với EXP-004 `0.6302 ± 0.0091`).
- **Parity production vs research** (seed 0, fold 0): AUC `0.8355` vs `0.8385`, Score `0.6356` vs `0.6333`, **`pb_corr = 0.9991`**, **`eg_corr = 0.9994`**.
- **Test:** chọn `353/596` (`kr 120, cav 114, lics 83, lpnmr 36`), mean pb `0.617`. So với EXP-004: trùng 332, bỏ 21, thêm 21, Spearman priority `0.9426` (`0.9130` trong phần chung).
- **File:** `submissions/exp005_v1.csv`, SHA-256 `a2f2394899702151e1e054bc1cc59fb5b2705fecaf1a969898e63e091279b730`, validator `VALID`. `outputs/exp005_v1/report.json`.
- **Có nộp không?** Có, lượt #4 (sinh viên tự nộp, 2026-12-02 ~10:30 UTC). **Public 0.67214** (EXP-004: 0.66918; **+0.00296**), **hạng 6 lúc nộp** (sát #5 `0.67252`). CV lệch LB `+0.0366`.
- **Phương pháp đã học (FR-04):** classification + ordinal classification + Ward clustering (khối kỷ yếu). Các tài nguyên mở rộng (NFR-05/06): `allenai/specter2_base`, `FacebookAI/roberta-base`, ngữ cảnh metadata test không nhãn và thứ tự `id` (Q-10 được giảng viên duyệt 2026-11-25).

---

## EXP-006 — Phần A: Kiểm toán CPU (`NestedStack`, `embed_q10`, `leader_csv_file/proceedings*.csv`) — `research/exp006_partA_cpu.py`
- Mốc so sánh: **EXP-005** (`AUC 0.8233`, `honest 0.6356`, `run_exp 0.6355 ± 0.0077`).
- Spot-check `proceedings.csv`: 47/47 train có `Label = 1`; trong OOF của EXP-005 (`0/126`) và Test (`0/12`) đều **không có bài nào lọt vào danh sách chọn** → quy tắc `is_proc_record=0` không thay đổi gì.
- `proceedings_contents.csv`: khớp `1,675/2,494` train (`67.2%`) và `429/596` test (`72.0%`). Standalone `dblp_ser_b` đạt `AUC 0.6302`, nhưng phần lớn đã bị cấu trúc `id` + `doi_vol` của Q-10 hấp thụ.

| Biến thể (15 fold) | AUC | honest (Δ vs EXP-005) | run_exp (Δ vs EXP-005) | Quyết định |
|---|---:|---:|---:|---|
| `EXP-005` (mốc) | 0.8233 | 0.6356 (0.0000) | 0.6355 (0.0000) | — |
| `0.5E4+0.5ctx + 0.35*(q10+DBLP)` | 0.8232 | 0.6342 (−0.0014) | 0.6343 (−0.0012) | **BỎ** DBLP khỏi Q-10/Colab |
| `Stack+DBLP (standalone)` | 0.8280 | 0.6348 (−0.0008) | 0.6363 (+0.0008) | **BỎ** (ngang `Stack` thường) |
| `NestedStack(C=0.05)` | **0.8284** | 0.6345 (−0.0011) | 0.6356 (+0.0000) | **GIỮ** trong blend |
| **`0.425*E5 + 0.425*Stack + 0.15*eq10`** | **0.8274** | **0.6369 (+0.0013)** | **0.6361 (+0.0005)** | **GIỮ** (`seed0 +0.0029`, `s12 +0.0005`, `0.6369` vs `0.6307` EXP-004 = `+0.0062`) |

- **Gói Colab T4 16 GB (`notebooks/colab_exp006.ipynb`, `scripts/colab_train_ordinal.py`, `scripts/blend_exp006_local.py`):** sẵn sàng chạy 15 fold cho `deberta_v3_base` (`fp32`), `roberta_large` (`auto_fp16` + `grad_ckpt`), `deberta_v3_large` (`fp32` + `grad_ckpt`), `scincl`, `mpnet`.
- **Chuyển thực thi GPU sang Kaggle Notebooks (`GPU T4 x2`):** Colab kẹt connecting GPU → đóng gói `notebooks/kaggle_exp006.ipynb` + `co3029_kaggle_dataset.zip` (chạy song song 2 GPU, auto-resume `/kaggle/input`).

## EXP-006 — Phần B (`roberta_large` trên Kaggle T4 x2) & `exp006_v1` (model production)
- **Ngày:** 2026-12-03   **Model:** `exp006_v1` (`HybQ(C=0.05)`, tạo bởi `scripts/blend_exp006_local.py`)
- **Lệnh:** `.venv-gpu\Scripts\python.exe -m scripts.blend_exp006_local --name exp006_v1 --cand "HybQ(C=0.05)"`
- **Kết quả chạy Kaggle T4 x2 (`namphmhong1/notebook-datamining`):**
  - `roberta_large` (`auto_fp16` + `grad_ckpt`, 185.9 phút): 15 fold xong, OOF AUC **`0.7937`**, `corr` với `EXP-004` = `0.8081`, có `test_pred_ft_ord_ctx_roberta_large.npz` (mean pb `0.619`). **GIỮ.**
  - `deberta_v3_base` (`fp32`, 49.5 phút): OOF AUC `0.7601`. `deberta_v3_large` (`fp32` + `grad_ckpt`, 193.8 phút): OOF AUC `0.7451`. Cả hai dưới ngưỡng `--min-auc 0.78` và làm giảm CV khi thêm vào ensemble (`all5` `honest 0.6333–0.6353` < `top3`). **BỎ.**
  - `scincl` và `mpnet` dừng sớm ở Cell 5/6 trên Kaggle do file `.pkl` cũ lưu bằng `pandas 3.0` (`StringDtype`) không mở được trên `pandas 2.x` của Kaggle (`NotImplementedError`), nhưng không ảnh hưởng 3 model trên vì kết quả đã được sync sang `/kaggle/working/exp006_outputs/`.
  - **Khác biệt split `sklearn` Kaggle vs local:** Kaggle (`sklearn` mới hơn) chia `StratifiedGroupKFold(shuffle=True)` khác chỉ số `fold` so với local (`sklearn 1.9.1`), nhưng khớp **100% (`6114/6114`)** cặp `(seed, id)`. `discover_ctx_models` đã hỗ trợ alignment theo `(seed, id)` làm fallback an toàn.
- **Kiểm tra mở rộng bị loại trên 15 fold:**
  - Tối ưu ngưỡng riêng theo từng `venue` (`cav`, `kr`, `lics`, `lpnmr`) lồng trong CV trên `HybQ(C=0.05)`: `honest 0.6332` vs global `0.6356` (**`−0.0023`, SE `0.0009`, chỉ thắng `3/15` fold**) → **BỎ**, giữ 1 ngưỡng toàn cục `t = 0.55`.
- **Cấu trúc `exp006_v1` = `HybQ(C=0.05)` trên `top3` (`specter2`, `roberta_base`, `roberta_large`):**
  - `0.425 * mix(0.5*E4 + 0.5*ctx_avg(specter2, roberta_base, roberta_large) + 0.35z/0.40g*q10) + 0.425 * StackQ(C=0.05 trên vector ordinal q2..q5) + 0.15 * embed_q10`.
- **Kết quả CV (15 fold):**
  - **AUC `0.8288`** (`+0.0187` vs EXP-004 `0.8101`; `+0.0055` vs EXP-005 `0.8233`).
  - **Honest `0.6366`** (`+0.0059` vs EXP-004 `0.6307`, SE `0.0023`, thắng `12/15` fold, 3/3 seed dương `{0: +0.00626, 1: +0.00302, 2: +0.00851}`; `+0.0010` vs EXP-005 `0.6356`).
  - **Run_exp `0.6361 ± 0.0081`** (`Q=0.5233, R=0.8124`, `t=0.55`, `+0.0059` vs EXP-004 `0.6302`; `+0.0006` vs EXP-005 `0.6355`).
- **Test (`596` bài):** chọn **`356/596`** (`kr 120, cav 114, lics 86, lpnmr 36`), mean pb `0.6118`. So với `exp005_v1`: trùng `347`, bỏ `6`, thêm `9` (`lics +3`), Spearman priority **`0.9850`** (`0.9821` trong phần chung).
- **File:** `submissions/exp006_v1.csv`, SHA-256 `8e8fdd675d2439b57435721ffeb3b7f33a0ff2fec65a498f8c31b0991af2018a`, validator `VALID`. `outputs/exp006_v1/report.json`.
- **Có nộp không?** Có, lượt #5 (sinh viên tự nộp, 2026-12-03 ~01:09 UTC). **Public 0.67286** (EXP-005: 0.67214; **+0.00072**), **hạng 5 lúc nộp** (vượt #6 RTX5090 0.67252, sau #4 Data Hiding 0.67353). CV lệch LB +0.0368.

### Ghi chú hướng sau EXP-006 (dự phòng `EXP-007` hướng Top 1 `0.680+`) — chờ kết quả Public LB của `exp006_v1` rồi tính tiếp
1. **Lấy `abstract` (+ citation/reference/fields) qua `doi` có sẵn (Crossref / OpenAlex / Semantic Scholar API):** vì giảng viên đã mở rộng không giới hạn (2026-11-25), bổ sung ngữ nghĩa đầy đủ thay vì chỉ tiêu đề (~12 từ).
   - *Lưu ý đối chứng lịch sử:* ở P2c & S2 phía trên, ghép thẳng `title + abstract` cho `MiniLM` từng làm tụt AUC (`0.788 → 0.745`) và `citationCount` đơn lẻ chưa cải thiện trên seed 0 → nếu triển khai ở `EXP-007`, cần tách nhánh/embedding riêng hoặc khai thác `fields`/`references`/tóm tắt và kiểm chứng chặt trên 15-fold CV trước khi giữ.
2. **2nd-stage Meta-Stacker trên toàn bộ vector `(q2, q3, q4, q5)` của cả 7 backbone** (`specter2`, `roberta_base`, `deberta_v3_base`, `roberta_large`, `deberta_v3_large`, `scincl`, `mpnet`) **+ tối ưu phân bổ ngưỡng theo từng `venue` (`cav`, `lics`, `kr`, `lpnmr`).**

---

## EXP-007 — OpenAlex Abstract+Topics+Graph + Prior-Scaled StackQ-v2 (`exp007_v1`)

- **Ngày:** 2026-12-03   **Model:** `exp007_v1` (`PriorStackQ_v2_Abs3 + P3_plugin_g1`, tạo bởi `scripts/blend_exp007_local.py`)
- **Mục tiêu:** Sửa 3 điểm yếu của `exp006_v1` (AUC kẹt vì chỉ có title ~12 từ, đặc biệt `lics`; có 2 điểm hòa tại `10.0000`; chưa tối ưu plug-in Bayes cho $H(Q, R)$), đồng thời bổ sung thông tin `abstract`, `topics`, mạng trích dẫn `referenced_works`, đồng tác giả OpenAlex trên cùng 1 nguồn đồng nhất cho cả Train và Test.

### Bước 1 — Dữ liệu ngoài hợp nhất OpenAlex + Crossref DOI (`scripts/fetch_openalex.py` → `data/external/openalex_all.jsonl`)
- Tra cứu đồng nhất cho toàn bộ `3,090` bài (`2,494` train + `596` test, **không** trộn nguồn riêng train `s2_train.jsonl` để tránh bất đối xứng Train/Test):
  - **Coverage Test (`596`):** `84.06%` khớp OpenAlex (`69.97%` có abstract, `83.89%` có refs với trung vị `28` refs/bài, `84.06%` có topics); `lics` đạt `97.9%`, `cav` đạt `91.4%`.
  - **Coverage Train non-`iclp` (`2,038`):** `84.94%` khớp OpenAlex (`73.36%` có abstract, `84.54%` có refs với trung vị `29` refs/bài); `lics` đạt `95.0%`, `cav` đạt `90.4%`.
  - **Đồ thị nội bộ:** `2,867` cạnh trích dẫn trực tiếp trong corpus, `13,006` `referenced_works` dùng chung (`min_df >= 2`), `1,454` OpenAlex Author IDs lặp lại, `144` primary topics.

### Bước 2 & 3A — Mô hình Graph/Taxonomy & Frozen Abstract Embeddings (CPU, 15 fold — `research/exp007_graph_cv.py`, `research/exp007_abstract_cv.py`)
- Mọi đặc trưng từ nhãn dùng 5-fold inner OOF (`StratifiedGroupKFold` theo `title_key`) để chống nghịch đảo LOO. Mốc so sánh EXP-004 (`AUC 0.8101`, `honest 0.6307`).

| Mô hình nhánh (15 fold) | AUC all | cav | kr | lics | lpnmr | honest CV |
|---|---:|---:|---:|---:|---:|---:|
| `exp007_oa_ref_knn` (cosine kNN trên `referenced_works` + bib-coupling) | 0.6781 | 0.6563 | 0.6011 | 0.6076 | 0.7230 | 0.5609 |
| `exp007_oa_sparse_linear` (TF-IDF + sparse refs/topics/authors LogReg) | 0.6870 | 0.6926 | 0.6200 | 0.5898 | 0.7855 | 0.5631 |
| `exp007_oa_gbdt_noq10` (GBDT trên graph/topics/authors, bỏ Q-10) | 0.6815 | 0.6868 | 0.5955 | 0.5896 | 0.7312 | 0.5632 |
| `exp007_oa_gbdt` (GBDT graph/topics/authors + Q-10) | 0.7877 | 0.7705 | 0.7701 | 0.7173 | 0.8825 | 0.6149 |
| `exp007_abs_emb` (frozen FP16 embeddings `specter2`+`scincl`+`bge_large`, `max_len=384`) | 0.7413 | 0.7359 | — | 0.6392 | — | — |

### Bước 3B — Fine-tuning 3 Encoder Pure-Semantic `Title + Topics + Abstract` trên Kaggle `GPU T4 x2` (`scripts/kaggle_train_abs_ordinal.py`)
- Kernel Private `namphmhong1/co3029-exp007-abstract-t4x2` (Version #3 Turbo, `GPU T4 x2`). Đầu vào thuần ngữ nghĩa (`title + primary_topic/topics + abstract`), **0% Q-10/id**.
- **Tối ưu GPU T4:** khắc phục bẫy `bf16` giả lập phần mềm trên Tesla T4 (`cc=7.5`) bằng guard `cc >= 8` (ép dùng native Tensor Core `torch.float16` + `GradScaler`), cộng thêm pre-tokenization + length-bucketed batching (`pad_to_multiple_of=8`) giúp tăng tốc ~8× (`521s` cho 15 fold `specter2`). `roberta_large` chạy với `bs=16, accum=2, grad_ckpt=True`.

| Mô hình Kaggle (15 fold, thuần semantic) | AUC all | cav | kr | lics | lpnmr | honest CV | Thời gian |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exp007_abs_specter2` (`allenai/specter2_base`) | **0.7962** | 0.7756 | 0.7948 | **0.7327** | 0.9104 | 0.6189 | 521.2s |
| `exp007_abs_scincl` (`malteos/scincl`) | 0.7787 | 0.7606 | 0.7774 | 0.7010 | 0.8850 | 0.6094 | 514.8s |
| `exp007_abs_roberta_large` (`FacebookAI/roberta-large`) | 0.7694 | 0.7443 | 0.7707 | 0.6929 | 0.8371 | 0.6010 | 7520.5s |

### Bước 4 — Stage-2 Meta-Stacker (`PriorStackQ_v2_Abs3`) & Chính sách `P3_plugin_g1` (`scripts/blend_exp007_local.py`)
- **Phát hiện kiến trúc:** chuẩn hóa phẳng (`StackQ_v2_AbsOnly` / `StackQ_v2_All`, `std=1` cho cả 16–22 cột mới tương quan yếu hơn) làm loãng ngân sách L2 của 33 cột mạnh EXP-006 (`AUC 0.8294 → 0.8272`). Thay vào đó, **Bayesian Feature-Group Prior Scaling (`PriorStackQ_v2_Abs3`)** giữ nguyên 33 cột EXP-006 ở scale `1.0` và nối các block 5 cột `[logit(q2..q5), eg]` của 3 encoder `Title+Topics+Abstract` theo tỷ lệ `(0.20, 0.08, 0.05)` tương ứng với OOF AUC (`C=0.05, alpha=200.0`), kết hợp chính sách **Bayes plug-in không siêu tham số `P3_plugin_g1` (`gamma=1.0`)** tối đa trực tiếp $H(Q, R)$ kỳ vọng và hàm scale chống tie `to_priority_notie`.

| Biến thể Stage-2 + Policy (15 fold nested CV) | AUC | honest CV | Δ vs `EXP006_HybQ+P0` | Δ vs `EXP006_StackQ+P3_g1` | Q | R | Chọn | Quyết định |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `EXP006_HybQ + P0_baseline` (gần `exp006_v1`) | 0.8288 | 0.63528 | 0.00000 | −0.00135 (7/15) | 0.5328 | 0.7925 | 0.603 | Mốc cũ |
| `EXP006_StackQ + P3_plugin_g1` | 0.8294 | 0.63663 | +0.00135 (8/15) | 0.00000 | 0.5273 | 0.8044 | 0.616 | Mốc P3 |
| `StackQ_v2_AbsOnly(C=0.05) + P3_plugin_g1` | 0.8272 | 0.63647 | +0.00120 | −0.00015 (7/15) | 0.5282 | 0.8020 | 0.614 | **BỎ** (loãng L2) |
| `StackQ_v2_All(C=0.02) + P3_plugin_g1` | 0.8265 | 0.63594 | +0.00066 | −0.00069 (6/15) | 0.5279 | 0.8013 | 0.614 | **BỎ** (loãng L2) |
| `SemGraph_NoQ10(C=0.05) + P3_plugin_g1` (hedge) | 0.8108 | 0.62729 | −0.00799 | −0.00934 (1/15) | 0.5203 | 0.7923 | 0.621 | Tham khảo No-Q10 |
| `PriorStackQ_v2_SpOnly + P3_plugin_g1` | 0.8295 | 0.63755 | +0.00227 | +0.00092 (12/15) | 0.5279 | 0.8060 | 0.616 | Dự phòng |
| `PriorStackQ_v2_Abs3Gr + P3_plugin_g1` | 0.8295 | 0.63747 | +0.00220 | +0.00085 (12/15) | 0.5278 | 0.8060 | 0.616 | Dự phòng |
| **`PriorStackQ_v2_Abs3 + P3_plugin_g1`** | **0.8295** | **0.63760** | **+0.00232 (9/15)** | **+0.00097 (12/15)** | **0.5278** | **0.8063** | **0.617** | **CHỌN (`exp007_v1`)** |

- **Kiểm chứng chéo của `PriorStackQ_v2_Abs3 + P3_plugin_g1`:**
  - So với `EXP006_HybQ + P0_baseline` (`0.63528`): **`+0.00232`**, **3/3 seed dương** (`{0: +0.00101, 1: +0.00517, 2: +0.00078}`). So với `exp006_v1` đúng ngưỡng cố định `t=0.55` (`0.63607`): **`+0.00153`** (3/3 seed dương `{0: +0.00022, 1: +0.00343, 2: +0.00095}`), thắng **`65.7%`** trên 600 mẫu phụ cỡ Kaggle `298` bài (`Δ=+0.00150`).
  - So với `EXP006_StackQ + P3_plugin_g1` (`0.63663`): **`+0.00097`**, thắng **`12/15` fold**, **3/3 seed dương** (`{0: +0.00103, 1: +0.00078, 2: +0.00111}`), thắng **`76.8%`** trên mẫu phụ `298` bài (`Δ=+0.00100`).
  - **AUC theo venue:** `all=0.8295`, `cav=0.8159`, `kr=0.8270`, `lics=0.7753`, `lpnmr=0.9318` (Recall: `cav=0.7500`, `kr=0.9232`, `lics=0.6431`, `lpnmr=0.9722`).
- **Lệnh:** `.venv-gpu\Scripts\python.exe -m scripts.blend_exp007_local --name exp007_v1 --cand PriorStackQ_v2_Abs3 --policy P3_plugin_g1`
- **Test (`596` bài) & Kiểm toán (`tools/submission_audit.py`):**
  - Chọn **`350/596`** (`kr 118, cav 112, lics 84, lpnmr 36`), `mean_pb = 0.6008`, **`0` giá trị `priority > 0` trùng nhau** (`min 1.0000, max 10.0000`; `#1 id=1343 prio=10.000000`, `#2 id=979 prio=9.999998`).
  - So với `submissions/exp006_v1.csv` (`356` bài): chung `344`, bỏ `12`, thêm `6`, tổng khác `18` (`Jaccard 0.950`), Spearman `0.987`, Kendall tau-b `0.907`, `Top-25 overlap = 0.96`.
  - Lỗi định dạng ID ở NPZ Kaggle: file `test_pred_exp007_abs_*.npz` lưu `id` tăng dần thay vì theo thứ tự `Test.csv`; hàm `_align_test_npz` trong `scripts/blend_exp007_local.py` đã căn khớp theo `id` (kèm `assert np.array_equal`).
- **File:** `submissions/exp007_v1.csv`, SHA-256 `ea3ae2aa4f38ee6b8a2d4ce5a44389262b3462a832df2a4a037eb2742e5f42d1`, validator `VALID`. `outputs/exp007_v1/report.json`.
- **Có nộp không?** Có, lượt #6 (sinh viên tự nộp, 2026-12-03 ~13:48 UTC). **Public `0.67273`** (`−0.00013` so với `exp006_v1` `0.67286`, giữ hạng 5). **Phát hiện nguyên nhân gốc:** `StackQ` dùng `q10_df[mt]` bị rò rỉ nhãn ngoài `y[mv]` (`AUC +0.0034` ảo trên Seed 0) kèm đa cộng tuyến sinh hệ số âm (`z_gbdt −0.311`, `vol_b −0.409`, `nb_b_1.5 −0.260`, `nb1_b −0.192`), dẫn tới bỏ nhầm 4 bài lõi (`1723, 1908, 2854, 2265`) và thêm nhầm 4 bài nhiễu (`1032, 1931, 2052, 2900`). Xem bản sửa lỗi **`exp007_v2`** bên dưới.

### EXP-007 v2 — Sửa lỗi leakage `StackQ` & hệ số âm đa cộng tuyến (`exp007_v2`, `CleanHyb_v2_Sp + FixedT55`)
- **Kiểm chứng chẩn đoán (`q10_df` sạch vs cũ, Seed 0):** khi dựng đặc trưng Q-10 hoàn toàn bên trong 4 fold train ngoài (không chạm nhãn fold validation `y[mv]`), `StackQ` giảm từ `AUC 0.8304 → 0.8270`, và `LogisticRegression` không ràng buộc vẫn giữ nguyên hệ số âm đa cộng tuyến (`z_gbdt −0.134`, `vol_b −0.292` ngược dấu `vol_g +0.224`).
- **Kiến trúc thuần dương, 0% leakage (`CleanHyb_v2_Sp`):** bỏ hoàn toàn `StackQ`, cộng tuyến tính thuần dương từ `strict_nested_q10_residual` (inner 4-fold sạch trên CV; `CompactQ10Residual.fit(tr)` trên Test):
  - `pb = sigmoid(0.30*z_e4 + 0.32*z_ctx3 + 0.18*z_abs_sp + 0.15*z_eq10 + 0.05*z_oa_knn + 0.20*z_q10_clean)`
  - `eg = 0.30*g_e4 + 0.32*g_ctx3 + 0.18*g_abs_sp + 0.15*g_eq10 + 0.05*g_oa_knn + 0.23*g_q10_clean`
  - Chính sách quyết định **`FixedT55`** (`pb >= 0.55`) + `to_priority_notie(..., check_notie=True)`.
- **Kết quả CV (15 fold, 100% không leakage):**
  - **Honest CV `0.63768`** (`AUC 0.8249`: `cav 0.8130, kr 0.8180, lics 0.7685, lpnmr 0.9360`; `Q=0.5198, R=0.8261`, Recall `cav 0.7453, kr 0.9457, lics 0.6901, lpnmr 0.9856`).
  - So với **`EXP006_HybQ + FixedT55` (`0.63607`, mô phỏng `exp006_v1`)**: **`+0.00161`**, **3/3 seed dương**, thắng **`58.8%`** trên mẫu phụ 298 bài (diagnostic `task-1330`).
  - So với **`EXP006_HybQ + P0_baseline` (`0.63528`)**: **`+0.00240`** (`11/15` fold, **3/3 seed dương** `{0: +0.00065, 1: +0.00495, 2: +0.00159}`); nested `P0` đạt `0.63581` (`+0.00054`).
  - So với **`EXP006_StackQ + P3_plugin_g1` (`0.63663`)**: **`+0.00105`**, **3/3 seed dương** (`{0: +0.00067, 1: +0.00056, 2: +0.00191}`).
- **Lệnh:** `.venv-gpu\Scripts\python.exe -m scripts.blend_exp007_local --name exp007_v2 --cand CleanHyb_v2_Sp --policy FixedT55`
- **Test (`596` bài) & Kiểm toán (`tools/submission_audit.py`):**
  - Chọn **`354/596`** (`kr 120, cav 114, lics 84, lpnmr 36`, `share=0.594`), `mean_pb = 0.6215`, **`0` giá trị `priority > 0` trùng nhau** (`min 1.0000, max 10.0000`).
  - So với `submissions/exp006_v1.csv` (`356` bài): chung `349`, bỏ `7` (`1013, 1042, 1581, 1992, 2460, 2501, 2514`), thêm `5` (`885, 937, 1851, 1910, 2381`), tổng khác `12` (`Jaccard 0.967`), Spearman `0.988`, Kendall tau-b `0.910`, `Top-25 overlap = 0.92`. Cứu lại toàn bộ 4 bài lõi từng bị `exp007_v1` loại oan (`1723, 1908, 2854, 2265`) và loại toàn bộ 4 bài nhiễu từng bị `exp007_v1` thêm nhầm (`1032, 1931, 2052, 2900`).
- **File:** `submissions/exp007_v2.csv`, SHA-256 `3341aac6c0167b738b01ba69489ddafe2c09d8f1a9e7ca5fdaa0ac74418c3cf7`, validator `VALID`. `outputs/exp007_v2/report.json`.
- **Có nộp không?** Có, lượt #7 (sinh viên tự nộp, 2026-12-03 ~14:06 UTC, dùng hết 3/3 quota ngày UTC 2026-12-03). **Public `0.67489`** (**Personal best**, **`+0.00203`** so với `exp006_v1` `0.67286` — đòn bẩy `1.26×` từ `+0.00161` clean CV; **`+0.00216`** so với `exp007_v1` `0.67273`), giữ **hạng 5** (sát #4 Nhóm 7 `0.67610`, #3 Data Hiding `0.67698`, #2 B.F.S `0.67700`). CV lệch LB `+0.0372`. Kiểm toán lỗi 15 fold: nút thắt chính nằm ở nhóm `has_abs=1` (`AUC 0.7938`, `lics 0.7685`, `cav 0.8130`), khoảng trống chọn bài `+0.1041` so với thứ tự `+0.0185`.

---

## EXP-011 — `joint_text` 5-Encoder Suite + Hybrid Ordinal-RankNet + Fold-Isolated Soft Pseudo-Labeling (`Kaggle GPU T4 x2`)
- **Kernel:** `namphmhong1/co3029-exp011-joint-pl-t4x2` (chạy sạch `36,009s ≈ 10h00m` trên 2× T4).
- **Stage 1 (`joint_text`, LLRD `0.92`, 5× MSD Cosine Head, Ordinal + `0.25*RankNet`):**
  - `joint_specter2`: `AUC=0.8018`, `T55=0.62144`; `joint_scincl`: `AUC=0.7881`, `T55=0.61603`; `joint_bge_large`: `AUC=0.8016`, `T55=0.62251`; `joint_e5_large`: `AUC=0.8021` (**`lics=0.7495`**), `T55=0.61932`; `joint_modernbert_large`: `AUC=0.7589`, `T55=0.58946` (yếu).
- **Stage 2 (Fold-Isolated Soft Pseudo-Labeling `pl_weight=0.45`, giữ `joint_specter2 + joint_bge_large + joint_e5_large`):**
  - `joint_pl_specter2`: **`AUC=0.8055`** (`+0.0037` vs Stage 1, `kr=0.8066`, `lics=0.7427`, `lpnmr=0.9300`), `T55=0.62478`, `TestW_T55=0.61890`.
  - `joint_pl_bge_large`: **`AUC=0.8055`** (`cav=0.7899`, `abs1=0.7722`), `T55=0.62387`, `TestW_T55=0.61746`.
  - `joint_pl_modernbert_large`: `AUC=0.7754` (`+0.0165`), `T55=0.60171` (vẫn yếu nên loại khỏi ensemble).
- **Phân tích rã thành phần & Keep-`ctx` (`scripts/build_exp011_submission.py`):**
  - Giảm tỷ trọng `EXP-006 ctx` (`AUC=0.8174`) làm tụt `FixedT55`; giữ nguyên `0.32*ctx` và nâng nửa slot `0.18*abs_sp2` bằng `jpl3 = 0.4*joint_pl_specter2 + 0.4*joint_pl_bge_large + 0.2*joint_e5_large` cùng `exp012b_embed_q10_s2_iw` và `3% exp012a_s2_text_lin` (`KeepCtx_Sp9_J3_9_eq_iw_s2_03 + FixedT55`) vượt toàn bộ 4 tiêu chí kiểm định so với `EXP-007 v2`:
    - `FixedT55 = 0.63791` (`+0.00023`), `SmoothT = 0.63747` (`+0.00077` vs `0.63670`), `TestW_T55 = 0.63327` (`+0.00006` vs `0.63321`), **`AUC = 0.8257`** (`+0.0008`, `abs1 0.7945`, `cav 0.8149`, `lics 0.7689`).
- **File:** `submissions/exp011_v1.csv`, SHA-256 `bcfb4e5d5c40ae9fded9f1aec8352a78e6eb7d003a9c3d8f78c82590c6bf8465`, validator `VALID`, chọn `354/596` (`kr 119, cav 112, lics 87, lpnmr 36`, `0` tie), Spearman `0.99588` vs `exp007_v2` (trùng `351`, `+3 lics` / `−3`). Lưu tại `outputs/exp011_v1/report.json`.
- **Có nộp không?** Có, lượt #8 (2026-12-04 ~16:51 UTC). **Public `0.67589`** (`+0.00100` so với `exp007_v2` `0.67489`).
- **Bản nâng cấp `exp011_v2` (`KeepCtx_E25_Sp5_J3_18_eq_iw_s2_03 + FixedT55`):** giữ `0.32*ctx`, tăng gấp đôi `EXP-011 PL` (`jpl3` lên `0.18`), `E4 0.25 + abs_sp2 0.05 + eq_iw 0.15 + knn 0.05 + 3% s2_text_lin`. Đạt `FixedT55=0.63800` (`8/15` wins), `P0=0.63800` (`w298=72.4%`), **`AUC=0.8262`** (`cav 0.8156`). File `submissions/exp011_v2.csv`, SHA-256 `a04ef4e672ebfba046705fe71edda2828a5f2f8cb141ea81728a5835460bd742`, `VALID`, chọn `354/596` (`0` tie). **Có nộp không?** Có, lượt #9 (2026-12-04 ~16:55 UTC). **Public `0.67796`** (**Personal best, nhảy lên Hạng #2 Public LB**, `+0.00207` vs `exp011_v1`, `+0.00307` vs `exp007_v2`, chỉ còn cách #1 `Groan tube` `0.68281` đúng `0.00485`). Lưu tại `outputs/exp011_v2/report.json`.

---

## EXP-012 — Semantic Scholar `94%` Coverage + Importance Weighting + Zero-Shot LLM Judge / TAPE (`research/exp012a_s2_tabular_cv.py`, `research/exp012b_iw_calib_ablation.py`, `scripts/kaggle_exp012_llm_judge.py`)
- **Dữ liệu S2 (`research/fetch_s2.py test --i-asked-q07`, Q-07 đã duyệt):** đẩy coverage `OA_abs ∪ S2_abs ∪ S2_tldr` từ **Train `71.6% → 92.3%`**, **Test `70.0% → 94.0%` (`560/596`)** (`kr 49.7% → 91.4%`, `lpnmr 5.4% → 70.3%`, `lics 99.5%`).
- **Importance Weighting (`iclp=0.35`, `kr>=2024=0.50`):** nâng `exp012b_embed_q10_s2_iw` từ `AUC=0.8040 / T55=0.62456 / TestW=0.61831` lên **`AUC=0.8043 / T55=0.62509 / TestW=0.61901`**.
- **Calibration (`Platt` / `PureShift` / `FixedPrior -0.14`):** tuy giảm ECE (`0.0409 → 0.0155`) nhưng kéo giảm mạnh Recall ở ngưỡng `0.55` (`T55 0.63794 → 0.63479`, `wr298=22.9%`) → giữ nguyên `pb` chưa dịch ngưỡng.
- **Zero-shot `Qwen2.5-14B` TAPE & kNN-ICL Judge + `Qwen3-Reranker-4B` (`co3029-exp012-llm-judge-t4x2`, `147.4 phút`):**
  - `TAPE` 8 concept hoàn tất 100% (`3,090×17`, `exp012_tape_concepts.csv`), xác nhận hướng rubric (`c_xai_interp` dương gấp `6.6×` âm), `exp012_eq_s2_iw_tape` đạt `AUC=0.8045` (`T55=0.62211`).
  - Zero-shot `qwen14b_knn_icl` (`AUC=0.6163`, calibrated `0.6947`) và `qwen3_reranker` (`AUC=0.6428`, calibrated `0.6416`) bị Gate Check (`>=0.750`) dừng trước Phase 2 và không cải thiện ensemble `0.8250`. → Triển khai tiếp **`EXP-013`** fine-tune có giám sát trên toàn bộ `joint_text_s2` (`94%`) + Importance Weighting.

## EXP-013 — Suite `joint_text_s2` (`94%`) + Importance Weighting + `Qwen2.5-3B` LoRA (`exp013_v1`, `Kaggle T4 x2`)
- **Kernel:** `namphmhong1/co3029-exp013-s2-iw-suite-t4x2` (`496.5 phút`, dừng sạch ở mốc `DEADLINE_EPOCH` 7.5h trước Seed 2 của Qwen 3B và Stage-2 PL).
- **3 S2 embeddings (`94%` coverage → `data/interim/emb_exp013_*.npz`):** `qwen3_4b_s2`, `bge_m3_s2`, `specter2_s2`. Fit local `exp013_embed_q10_s2_v2_iw` đạt `AUC=0.8041, T55=0.62478, TestW=0.61881` (vs `exp012b_embed_q10_s2_iw` `0.8043 / 0.62509 / 0.61901`).
- **4 fine-tuned models trên `joint_text_s2` + IW (`research/exp013_audit_local.py`, `outputs/research/exp013_local_audit.json`):**
  - `s2iw_bge_large` (`seeds=[0,1,2]`): `AUC=0.8000` (`cav=0.7861`), `T55=0.62231`; `s2iw_qwen25_3b_lora` (`seeds=[0,1]`, `1` test seed): `AUC=0.7884`, `T55=0.61548`; `s2iw_specter2`: `AUC=0.7731`, `T55=0.60418`; `s2iw_scincl`: `AUC=0.7531`, `T55=0.59408`.
  - **Nguyên nhân tụt:** `joint_text_s2` đặt dòng `Proceedings: ... | Prev: ... | Next: ...` **trước** `Title:` của chính bài, phá cấu trúc title-first của `SPECTER2`/`SciNCL`.
- **Submission `exp013_v1`** (`scripts/build_exp013_submission.py`, giữ nguyên `exp011_v2`, chỉ đổi slot `embed_q10` từ `exp012b_embed_q10_s2_iw` sang `exp013_embed_q10_s2_v2_iw`):
  - Local CV `FixedT55=0.63784`, `SmoothT=0.63719`, `TestW_T55=0.63316`, `AUC=0.8261`. File `submissions/exp013_v1.csv` (SHA-256 `12e4bb22058225882760d64b406db626aebfc099e0797c736da0a69cee9f38c4`, `VALID`), chọn `354/596` (`0` tie), trùng `354/354` so với `exp011_v2` (Spearman `1.00000`).
  - **Có nộp không?** Có, lượt **#10** (`2026-12-05 12:24 UTC`, Kaggle submission ID `59390655`). **Public `0.67799`** (`+0.00003` so với `exp011_v2` `0.67796` — **New Personal Best, giữ hạng #2**, còn cách `#1 Groan tube` `0.68281` đúng `0.00482`) nhờ tinh chỉnh nhẹ thứ tự `eg` bên trong tập chọn.

---

## EXP-014 — EXP-011 recipe + Semantic Scholar fill-in cuối chuỗi (`co3029-exp014-s2fill-t4x2`)
- **Kernel:** `namphmhong1/co3029-exp014-s2fill-t4x2` (private) | dataset: `namphmhong1/co3029-exp014-s2fill-data` (private).
- **Thiết kế (chỉ đổi 1 biến so với EXP-011):** giữ nguyên `exp008_texts.csv` cho mọi bài đã có OpenAlex abstract (`has_abs=1`); chỉ những bài thiếu OA abstract (`has_abs=0`) mới nối thêm `TLDR:`/`Abstract:` (Semantic Scholar) ở **cuối** `joint_text` (`scripts/pack_exp014_kaggle.py` → `data/interim/exp014_texts.csv`, `659/3,090` dòng đổi, coverage Train `71.6% → 92.3%`, Test `70.0% → 94.0%`). Trainer (`scripts/kaggle_exp014_joint_s2.py`), hyper-param, seed và fold giữ y nguyên EXP-011.
- **Hoàn thành & cài đặt:** cả 5 preset (`joint_specter2`, `joint_bge_large`, `joint_e5_large`, `joint_pl_specter2`, `joint_pl_bge_large`) hoàn tất **100%** (`6,114` OOF + `596` Test, `n_test_seeds=3`), cài với tiền tố `s2fill_` vào `outputs/research/` (không ghi đè EXP-011 `joint_*`).
- **Đối chứng sinh đôi 15-fold (`EXP-014 s2fill_*` vs `EXP-011 joint_*`, `research/exp014_audit_local.py`):**
  - `joint_e5_large`: `AUC 0.8021 → 0.8062 (+0.0041)`, `has_abs_0 0.8731 → 0.8812 (+0.0081)`, `T55 0.61932 → 0.62158 (+0.00226)`.
  - `joint_pl_bge_large`: `AUC 0.8055 → 0.8055`, `has_abs_0 +0.0018`, **`T55 0.62387 → 0.62619 (+0.00231)`** (encoder đơn lẻ đạt T55 cao nhất từ trước đến nay).
  - `joint_pl_specter2`: `AUC 0.8055 → 0.8061 (+0.0006, kr 0.8090)`, `T55 0.62478 → 0.62357 (−0.00121)`.
  - `joint_bge_large`: `AUC 0.8016 → 0.8025 (+0.0009)`, `T55 0.62251 → 0.62265 (+0.00014)`.
  - `joint_specter2`: `AUC 0.8018 → 0.8008 (−0.0010)`, `T55 0.62144 → 0.62168 (+0.00024)`.
- **Kết quả ghép ensemble 15-fold (`outputs/research/exp014_local_audit.json`):**
  - **`E25_Sp5_J18_J3_14_eq_eq12_s3`** (giữ nguyên khung `exp011_v2`, thay `J3` bằng trung bình đều `1/3` của `s2fill_joint_pl_specter2`, `s2fill_joint_pl_bge_large`, `s2fill_joint_e5_large`): **`FixedT55 = 0.63834`** (`+0.00033` vs `exp011_v2` `0.63800`, **`+0.00077`** vs đối chứng `j11_eq 0.63757`), **`SmoothT = 0.63744`** (`+0.00016` vs `0.63728`), **`TestW_T55 = 0.63361`** (`+0.00027` vs `0.63334`), **`AUC = 0.8266`** (`+0.0004`, `a0 0.8951 → 0.8959`, cả `cav 0.8160 / kr 0.8205 / lics 0.7693` đều vượt `exp011_v2`), `w298_007 = 55.2%`, `w298_011v2 = 51.4%`.
  - Biến thể **`j14_343`** (`0.30*pl_sp2 + 0.35*pl_bge + 0.35*e5`, `eq12`): `T55 = 0.63851 (+0.00051, 8/15)`, `SmoothT = 0.63738`, `TestW = 0.63373`, `AUC = 0.8266`.
  - **Diff trên Test (`596` bài) & Nộp Kaggle (`scripts/build_exp014_submission.py`):** tạo & validate 3 bản (`VALID`, `0` tie), nộp lượt **#11–#13** (`2026-12-07 02:45–02:46 UTC`):
    - `exp014_v1.csv` (`E25_Sp5_J18_j14_343_eq12_s3`, CV `0.63851`, ID `59470808`): chọn `355/596` (`+[983, 1778] −[2357]` vs `exp013_v1`, Spearman `0.99783`) → **Public `0.67632`** (`−0.00167` vs `exp013_v1` `0.67799`, vượt `exp011_v1` `0.67589`).
    - `exp014_v2.csv` (`E23_Sp2_J23_j14eq_eq1213_s3`, CV `0.63802`, ID `59470831`): chọn `356/596` (`+[1208, 884, 1778] −[2357]` vs `exp013_v1`) → **Public `0.67487`** (`−0.00312` vs `exp013_v1`, `−0.00145` vs `v1`).
    - `exp014_v3.csv` (`E22_Sp0_J26_j14eq_eq1213_s3`, CV `0.63763`, ID `59470851`): chọn `356/596` (`+[1581, 1208, 884, 1778] −[1910, 2357]` vs `exp013_v1`) → **Public `0.67485`** (`−0.00314` vs `exp013_v1`).
  - **Chẩn đoán hậu kiểm (Post-mortem):**
    1. Độ lệch `exp014_v1` (`0.67632`) → `exp014_v2` (`0.67487`, `−0.00145`) chứng minh việc nối S2 `TLDR:` lên các bài `doi=semanticscholar.org` thiếu abstract OpenAlex (`has_abs_oa=0`, như `id=884` Invited Talk, `id=1208`, `id=1581`) đã đẩy nhầm các bài `s2_url` / Invited Talk vượt ngưỡng `0.55`, đồng thời việc `v1` bỏ `id=2357` làm rơi ngay `−0.00167` trên 298 bài Public.
    2. Với chỉ `298` bài trên Public LB, đổi 1 bài biên làm điểm dao động `±0.0015–0.0021`; vi chỉnh tỷ trọng quanh `Spearman > 0.995` không thể tạo bước nhảy `+0.00482` vượt `#1 (0.68281)`. Ngoài ra kiểm tra đường ngưỡng xác nhận `t=0.55` đã nằm đúng đỉnh trên 15-fold (`0.54: 0.63777`, `0.55: 0.63800`, `0.56: 0.63763`). → **Đóng nhánh S2-TLDR fill-in**; giữ **`exp013_v1` (`0.67799`)** làm mốc tốt nhất.

---

## EXP-015 — Cross-Family Teacher Distillation (`exp008_texts` sạch) + Multi-Hop Graph C&S + Tách nhánh `eg` (`Kaggle T4 x2` + CPU)
- **Ngày:** 2026-12-07   **Kernel:** `namphmhong1/co3029-exp015-xfpl-t4x2` (private, `441.8 phút`) | **Dataset:** `namphmhong1/co3029-exp015-xfpl-data` (private).
- **Teacher Cross-Family strictly fold-isolated (`scripts/build_exp015_teacher_pseudo.py` → `data/interim/exp015_pseudo/`):**
  - Tổ hợp 0% leakage trên `exp008_texts.csv` sạch: `0.45*j3 + 0.20*eq05 + 0.15*eq08 + 0.15*A + 0.05*oa_knn + 0.25*dz_q10`.
  - 15-fold OOF Teacher đạt **`AUC = 0.82039`**, **`FixedT55 = 0.63123`** (vượt xa teacher EXP-011 cũ `0.81300 / 0.62773`), `min_corr = 0.97753` với `pseudo_full.npy`.
- **Stage-2 PL trên Kaggle `GPU T4 x2` (`scripts/kaggle_exp015_xf_pl.py`, `pl_weight=0.45`):**
  - `xf_pl_e5_large`: **`AUC = 0.8086`** (`abs1=0.7773, lics=0.7573`), **`T55 = 0.62409`** (`+0.0065` AUC và `+0.00477` T55 vs `joint_e5_large` `0.8021 / 0.61932`).
  - `xf_pl_specter2`: `AUC = 0.8053` (`abs0=0.8807, lpnmr=0.9298`), **`T55 = 0.62511`** (nhỉnh hơn `joint_pl_specter2` `0.62478`).
  - `xf_pl_bge_large`: `AUC = 0.8055` (`cav=0.7901`), `T55 = 0.62341`, `Sp(eg, y|y>1) = 0.5585`.
  - `xf_pl_scibert`: `AUC = 0.8025` (`kr=0.8096`), `T55 = 0.62341` (vượt `joint_scincl` `0.7881 / 0.61603`).
  - `xf_pl_roberta_large`: `AUC = 0.7651`, `T55 = 0.60235` (yếu trên `joint_text`, loại khỏi ensemble).
  - `xf_pl_deberta_v3_large`: pass `fp16` smoke test, dừng gọn ở Seed-0 Gate (`seed0_auc = 0.75477 < 0.785`), tiết kiệm ~2.5h GPU.
- **Nhánh CPU Multi-Hop Graph & Tách tối ưu xếp hạng `eg` (`research/exp015_multihop_graph.py`, `research/exp015_audit_local.py`):**
  - `exp015_multihop_oa` đạt `AUC = 0.6798`, `T55 = 0.56112`; `exp015_multihop_full` đạt `AUC = 0.7125`, `T55 = 0.56720` (vượt `exp007_oa_ref_knn` `0.6781 / 0.55965`).
  - **C&S Residual Graph Propagation (`W_full_OA_Proc`, `lam=0.08`):** nâng `A2` (`0.4*xf_pl_specter2 + 0.4*joint_pl_bge_large + 0.2*xf_pl_e5_large`, `0.075*eq12_iw + 0.075*eq13_iw`) từ `T55=0.63819` lên `0.63830–0.63831`.
  - **Tách riêng nhánh xếp hạng `eg` (`dH/dQ = 2.54 × dH/dR`):** dựng `exp015_eg_meta` (nested Ridge + LightGBM L2/Ranker trên ordinal `q2..q5` + TAPE + `venue`) kết hợp `0.5*exp010_tabicl_meta + 0.5*exp010_tabpfn_meta` (`25% + 25%` vào riêng `eg`, giữ nguyên `pb` sạch).
- **2 bản ứng viên đã build, validate & nộp Kaggle (`scripts/build_exp015_submission.py`, lượt #14–#15 ngày `2026-12-08 02:41 UTC`):**
  - **`submissions/exp015_v1.csv`** (`C3_A2+CS08+eg_B4`, SHA-256 `80964b32fb329145ca81e19daa99f9568fd4cb1604b2c39a4112bde1adf4b32a`, `VALID`, `0` tie, ID `59522616`): **`FixedT55 = 0.63859`** (`Q=0.52032, R=0.82761`, `+0.00075` vs `exp013_v1`, `10/15` wins, **3/3 seeds dương** `{+0.00141, +0.00001, +0.00084}`), `SmoothT = 0.63739`, **`TestW_T55 = 0.63407`**, **`NoKR24_T55 = 0.63605`**, `AUC = 0.8262`, **`win298 = 68.7%`**; Test chọn `353/596` (`−[1910]`, `Sp = 0.99816 / 0.99374`) → **Public `0.67628`** (`−0.00171` vs `exp013_v1`).
  - **`submissions/exp015_v2.csv`** (`C1_exp013_pb+eg_B4`, SHA-256 `2ac0776429bf92be301394f472019c9d23834e40ab4081d3e5d3c225da1a1c3f`, `VALID`, `0` tie, ID `59522636`): giữ nguyên tập chọn `exp013_v1` (`354/596`, `+0/−0`), chỉ nâng cấp `eg` → **`FixedT55 = 0.63820`** (`+0.00036` vs `exp013_v1`, **`13/15` wins**, **3/3 seeds dương** `{+0.00022, +0.00058, +0.00029}`), `SmoothT = 0.63756`, `TestW_T55 = 0.63359`, `NoKR24_T55 = 0.63555`, **`win298_013 = 75.0%`** → **Public `0.67787`** (`−0.00012` vs `exp013_v1`, đứng #3 cá nhân).
- **Chẩn đoán hậu kiểm (Post-mortem EXP-015):**
  1. `exp015_v1` tụt đúng `−0.00171` chỉ vì C&S (`W_full_OA_Proc`) + `0.075*eq12` loại đúng **1 bài** `id=1910` (*Must Fault Localization for Program Repair*, `cav 2020` — trùng với độ rơi `−0.00167` khi `exp014_v1` mất `id=2357`).
  2. `exp015_v2` giữ nguyên tập chọn và chỉ trộn `eg_meta` + `tab010` (`Sp_overlap = 0.9939`) đi ngang (`−0.00012`), xác nhận vi chỉnh quanh lưu vực `exp011_v2` (`Spearman > 0.998`) không thể tạo bước nhảy `+0.00482`.
  3. Phân tích nền cho thấy nút thắt kẹt ở trụ cột **`0.32*ctx3`** (chỉ có 3 encoder EXP-006 cũ, `AUC ~0.8174`, chưa từng được nâng cấp lên `e5-large`/`bge-large`/`bge-m3` hoặc Pseudo-Labeling) và khoảng `test_sel` ở `t=0.54` (`TestW_NoKR24 = 0.63620` vs `0.63598` tại `t=0.55`).

---

## EXP-016 — Nâng cấp cụm `ctx` (`ctx_iw_*`) + Fine-tune `BAAI/bge-m3` (`567M`) với Importance Weighting (`Kaggle T4 x2` + CPU)
- **Ngày:** 2026-12-08 | **Kernel:** `namphmhong1/co3029-exp016-ctx-bge-t4x2` (private, `KernelWorkerStatus.COMPLETE`) | **Dataset:** `namphmhong1/co3029-exp016-ctx-bge-data` (private, clean `data/interim/exp016_texts.csv` với `ctx_text` + `joint_text`, 0% S2-TLDR).
- **Thiết kế huấn luyện (`scripts/kaggle_exp016_ctx_bge.py`, `pl_weight=0.40`, Importance Weighting `iclp=0.35`, `kr>=2024=0.50`):**
  - 6/7 preset hoàn thành 100% (`6,114` dòng OOF, `3` test seeds, `0` NaN/Inf); `ctx_iw_roberta_large` dừng gọn ở Seed-0 Gate (`0.77972 < 0.790`).
  - `ctx_iw_e5_large`: **`AUC = 0.8151`** (`abs1=0.7829, lics=0.7696, cav=0.7887`), `T55 = 0.62876`.
  - `ctx_iw_specter2`: `AUC = 0.8126` (`abs1=0.7798, lpnmr=0.9265`), **`T55 = 0.62923`**.
  - `ctx_iw_bge_m3` (`567M`, `ctx_text`): `AUC = 0.8128` (`abs0=0.8908, lics=0.7625`), `T55 = 0.62843`.
  - `ctx_iw_scibert`: `AUC = 0.8094`, `T55 = 0.62786`; `ctx_iw_bge_large`: `AUC = 0.8087`, `T55 = 0.62608`.
  - `joint_iw_bge_m3` (`567M`, `joint_text`, `max_len=448`): `AUC = 0.8039` (`abs1=0.7678`), `T55 = 0.62250`.
  - Tổ hợp riêng 5 model `ctx_iw_w5` (`25/25/25/12.5/12.5`) đạt **`AUC = 0.8263`** (`lics=0.7768`), **`T55 = 0.63507`** (`TestW = 0.62979`), vượt xa `ctx3_old` (`AUC = 0.8174`, `lics=0.7523`, `T55 = 0.63119`, `TestW = 0.62564`).
- **Kiểm toán 15-fold & Chẩn đoán đồng tuyến (`research/exp016_audit_local.py`, `outputs/research/exp016_local_audit.json`):**
  - Khi thay trực tiếp `ctx3_old` bằng `ctx_iw_w5` bên trong `exp013_v1`, `AUC` tăng nhưng `FixedT55` giảm (`0.63784 → 0.63541`): nguyên nhân do `ctx_iw_*` dùng cùng bộ Pseudo-Labeling `EXP-015` và LLRD+MSD+RankNet nên tương quan logit với `j11` tăng từ `0.926 → 0.966`, làm mất đa dạng khi thay thế hoàn toàn `ctx3_old` (`0% PL`).
  - Cách ghép cộng hưởng giữ nguyên `ctx3_old` trong `exp013_v1` và cộng thêm trụ mới `BAAI/bge-m3` (`ctx_iw_bge_m3` + `joint_iw_bge_m3`) cùng nâng cấp `eg` bằng `0.35 * (0.70*g_ciw_w5 + 0.30*joint_iw_bge_m3)` tại ngưỡng `t=0.54` (`S10_m3dual15_eg35@54`) tăng đồng đều cả 15-fold, TestW_NoKR24 lẫn AUC.
- **Submission đã dựng, validate & nộp Kaggle (`scripts/build_exp016_submission.py`, lượt #16 ngày `2026-12-08 12:21 UTC`):**
  - **`submissions/exp016_v1.csv`** (`S10_m3dual15_eg35@54`, SHA-256 `32932d5455ff443a74f434291f45c2824f512b77d26395bf133b13e4a7c88ada`, `VALID`, `0` tie, ID `59544847`) → **Public `0.68012`** (**New Personal Best, lần đầu vượt `0.680`**, `+0.00213` vs `exp013_v1` `0.67799`, còn cách `#1 Groan tube` `0.68281` đúng **`0.00269`**, bỏ xa `#3 B.F.S` `+0.00312`):
    - **`FixedT@0.54 = 0.63808`** (`Q=0.51626, R=0.83639`, `+0.00024` vs `exp013_v1`, `2/3` seeds / `8/15` folds thắng).
    - **`SmoothT = 0.63739`** (`+0.00020` vs `exp013_v1` `0.63719`), **`NoKR24 = 0.63608`** (`+0.00094`), **`TestW_NoKR24 = 0.63723`** (`+0.00106` vs `exp013_v1` `0.63617`), **`win298 = 53.8%`**.
    - **`AUC = 0.8278`** (`+0.0017`), **`NoKR24_AUC = 0.8338`** (`+0.0017`), **`lics = 0.7725`** (`+0.0042`).
    - Test chọn `358/596` (`60.1%`), `+6 / -2` vs `exp013_v1` (`+[884, 937, 983, 1851, 2514, 2987]` — 0 Invited Talk, `-[1989, 2848]`), `Sp = 0.99291 / 0.99154`.
    - **Khám phá kiểm chứng:** `TestW_NoKR24` (`+0.00106`) + `AUC` (`+0.0017`) phản ánh trung thực đà tăng Public LB (`+0.00213`) hơn `FixedT55` thô (vốn bị kéo xuống bởi 187 bài `kr >= 2024` không có trong Test); `BAAI/bge-m3` + `ctx_iw` `eg` + `t=0.54` đi đúng hướng.

---

## EXP-017 — Multi-Architecture Retrieval + `ctx_rich_text` + `0% PL` + Importance Weighting (`Kaggle T4 x2` + CPU)
- **Ngày:** 2026-12-09 | **Kernel:** `namphmhong1/co3029-exp017-multiarch-t4x2` (private, `KernelWorkerStatus.COMPLETE`) | **Dataset:** `namphmhong1/co3029-exp017-multiarch-data` (private, `data/interim/exp017_texts.csv` gồm `ctx_text` + `ctx_rich_text`, 0% abstract, 0% S2-TLDR).
- **Thiết kế huấn luyện (`scripts/kaggle_exp017_multiarch.py`, `0% PL` pure hard-label, `iclp=0.35`, `kr>=2024=0.50`):**
  - Cả **6/6 preset hoàn thành 100%** (`6,114` dòng OOF, `3` test seeds, `0` NaN/Inf, không model nào rớt GPU smoke test hay Seed-0 Gate `0.785`):
    - `rich_hard_me5_large` (`intfloat/multilingual-e5-large`, XLM-R, `mean`): **`AUC = 0.8120`** (`abs1=0.7822, lics=0.7703, cav=0.7902`), `T55 = 0.62584`.
    - `rich_hard_arctic_l_v2` (`Snowflake/snowflake-arctic-embed-l-v2.0`, XLM-R, `cls`): **`AUC = 0.8110`** (`lics=0.7668`), `T55 = 0.62577`.
    - `rich_hard_bge_m3` (`BAAI/bge-m3`, `mean`): `AUC = 0.8091` (`lpnmr=0.9241`), `T55 = 0.62398`.
    - `rich_hard_gte_large` (`Alibaba-NLP/gte-large-en-v1.5`, RoPE + SwiGLU `GteModel`, `cls`): `AUC = 0.8087` (**`cav=0.7925`**), **`T55 = 0.62622`**.
    - `ctx_hard_bge_m3` (`BAAI/bge-m3` trên `ctx_text`, `max_len=160`): `AUC = 0.8084` (`kr=0.8121`), `T55 = 0.62293`.
    - `rich_hard_qwen3_06b` (`Qwen/Qwen3-Embedding-0.6B`, `Qwen3ForCausalLM`, `last` + EOS): `AUC = 0.8012`, `T55 = 0.62117`.
  - Cụm `exp017_all_6` (trung bình đều `0% PL`) đạt **`AUC = 0.8242`** (`NoKR24_AUC = 0.8306`, `lics = 0.7768`), **`FixedT55 = 0.63507`**, **`TestW_NoKR24@54 = 0.63322`**.
- **Kiểm toán 15-fold & Chẩn đoán (`research/exp017_audit_local.py`, `outputs/research/exp017_local_audit.json`):**
  - Độ tương quan logit thấp đúng kỳ vọng: `17_qwn` (`0.832–0.864`), `17_gte` (`0.861–0.886` với `ctx3`/`eq13`), `17_m3` (`0.827` với `eq13`).
  - Trộn `EXP-017` vào `pb` kéo `AUC` lên kỷ lục **`0.8289`** (`NoKR24_AUC = 0.8352`, `lics = 0.7763`), nhưng vì `ctx_rich_text` bỏ `Abstract:` nên các model mới đánh cao 3 bài `s2` thiếu abstract (`1032, 1208, 1581`). Ngược lại, dùng `EXP-017` nâng hạng `eg` trên nền tập chọn sạch của `exp016_v1` thắng **3/3 seeds (`w298 = 67.2%`)**.
- **3 bản đã dựng, validate & nộp Kaggle (`scripts/build_exp017_submission.py`, lượt #17–#19 ngày `2026-12-09 01:32–01:33 UTC`):**
  - **`submissions/exp017_v1.csv`** (`D3_eg35_rich5_pb0@54`, SHA-256 `32a3186c5e752355ecf2092b4d57fdba280787054dbddea93a697f777a3de95a`, `VALID`, `0` tie, ID `59575930`) → **Public `0.68027`** (**New Personal Best, giữ Hạng #2**, `+0.00015` vs `exp016_v1`, rút khoảng cách tới `#1` còn **`0.00254`**, bỏ xa `#3 +0.00327`): giữ nguyên `358/596` tập chọn `exp016_v1` (`+0/−0`, 0 bẫy), nâng `eg` bằng `0.35 * mean(EXP017_RICH)` → **`FixedT54 = 0.63829`** (`+0.00021` vs `exp016_v1`, **`3/3` seeds, `11/15` folds**), `SmoothT = 0.63760`, `NoKR24 = 0.63635`, `TestW_NoKR24 = 0.63752`, `win298 = 67.2%`.
  - **`submissions/exp017_v2.csv`** (`E1_B2@535_eg_all6`, SHA-256 `e2a81fdbc8d2611dfb4571d1d2a6f7fcaeefe3fcc4496550577cb93f510e26d2`, `VALID`, `0` tie, ID `59575940`) → **Public `0.67142`** (`−0.00885` vs `v1`): giảm `E4` (`0.25 → 0.15`), giữ `ctx3_0PL (0.25) + ctx_iw (0.05) + EXP017_w (0.12)` + nâng `eg` (`t=0.535`, `365/596`, `+8/−1` vs `exp016_v1`) → `FixedT535 = 0.63842`, `SmoothT = 0.63769`, `NoKR24 = 0.63633`, `TestW_NoKR24 = 0.63753`, `AUC = 0.8279`.
  - **`submissions/exp017_v3.csv`** (`A3_16+25pct_rich5@t535`, SHA-256 `25853563ac9f63c5673ab2410be4c6945b1e5e3f60b5760c6bb0d4fdcc5f7414`, `VALID`, `0` tie, ID `59575955`) → **Public `0.66760`** (`−0.01267` vs `v1`): `0.75 * exp016_v1 + 0.25 * EXP017_rich5` (`t=0.535`, `374/596`, `+20/−4` vs `exp016_v1`) → `NoKR24 = 0.63642`, `TestW_NoKR24 = 0.63766`, `AUC = 0.8289` (`NoKR24_AUC = 0.8352`, `lics = 0.7763`).
- **Chẩn đoán hậu kiểm (Post-mortem EXP-017):**
  1. Vì `ctx_rich_text` cắt bỏ `Abstract:`, tất cả model `EXP-017` bị mất khả năng phân biệt `has_abs=0` vs `has_abs=1` trên tập Test (`Test mean_pb`: `has_abs=0` nhảy lên **`0.675–0.705`** trong khi `has_abs=1` chỉ **`0.602–0.642`**, đảo ngược so với OOF `a0=0.621–0.654 < a1=0.622–0.668`).
  2. Hệ quả là ở `v2` (`+8/−1` vs `exp016_v1`), `5/8` bài thêm vào là FP `has_abs=0` (`1032 Introduction.`, `1135`, `1208`, `1736`, `2848`) + `1581` Invited Talk (được đẩy lên rank `266–358/365` làm tụt mạnh cả `Q` lẫn `R`), đồng thời loại nhầm `2987`; `v3` lặp lại y hệt trên `20` bài (`+20/−4`).
  3. Ngược lại, `v1` chứng minh: giữ tập chọn sạch `358/596` và nâng xếp hạng `eg` đa kiến trúc giúp tăng thật trên Public LB (`0.68012 → 0.68027`). Hướng tiếp theo sạch nhất: (a) thử CPU ghép `EXP-017` vào `pb` **chỉ trên nhóm `has_abs=1`** (khóa `has_abs=0` theo `exp016_v1`), hoặc (b) chạy `EXP-018` train các kiến trúc mới (`multilingual-e5-large`, `arctic-embed-l-v2`, `gte-large`) trên **`joint_text` đầy đủ CÓ `Abstract:`** (`0% S2-TLDR`, `0% PL`, IW).

---

## EXP-018 — Multi-Arch Retrieval trên `joint_abs_text` (`0% PL` + IW + Snapshot `0.35*ep3+0.65*ep4`, `Kaggle T4 x2`)
- **Ngày:** 2026-12-09 | **Kernel:** `namphmhong1/co3029-exp018-joint-multiarch-t4x2` (private, `KernelWorkerStatus.COMPLETE`, `567.88 phút / 9.46h`) | **Dataset:** `namphmhong1/co3029-exp018-joint-multiarch-data` (private).
- **Văn bản (`scripts/build_exp018_texts.py` → `data/interim/exp018_texts.csv`):** giữ nguyên `joint_text` sạch (`0% S2-TLDR`, FULL `Abstract:` cho 2,203 bài `has_abs=1`) và gắn nhãn tường minh `| Abs: yes` / `| Abs: no` ngay cuối Line 1 (`Venue: ... | Pos: ... | Source: ... | Abs: yes/no`, max 312 từ).
- **Thiết kế huấn luyện (`scripts/kaggle_exp018_joint_multiarch.py`, `max_len=448`, `epochs=4`, Snapshot `0.35*ep3 + 0.65*ep4`, `0% PL`, `iclp=0.35`, `kr>=2024=0.50`):** cả **7/7 preset hoàn tất 100%** (`6,114` OOF + `596` Test, `ts=3`, `0` NaN/Inf):
  - `j18_arctic_l_v2` (`Snowflake/snowflake-arctic-embed-l-v2.0`, `cls`): **`AUC = 0.8077`** (`abs1=0.7720, abs0=0.8855, lics=0.7563`), **`T55 = 0.62539`**, `TWN54 = 0.62379`.
  - `j18_e5_large` (`intfloat/e5-large-v2`, `passage:`, `mean`): **`AUC = 0.8059`** (**`abs1=0.7741`**, `lics=0.7543, cav=0.7842`), `T55 = 0.62292`.
  - `j18_gte_large` (`Alibaba-NLP/gte-large-en-v1.5`, `cls`): `AUC = 0.8043` (`cav=0.7844`), `T55 = 0.62345` (nền `oof_pb=0.670/0.652` lệch dương `+0.025`).
  - `j18_specter2` (`allenai/specter2_base`, `mean`): `AUC = 0.8039`, `T55 = 0.62395` (`te_pb=0.586/0.666`).
  - `j18_me5_large` (`intfloat/multilingual-e5-large`, `passage:`, `mean`): `AUC = 0.8029` (`cav=0.7844`), `T55 = 0.62254`.
  - `j18_bge_m3` (`BAAI/bge-m3`, `mean`): `AUC = 0.8009`, `T55 = 0.62000`; `j18_scibert`: `AUC = 0.7911`, `T55 = 0.61670`.
  - Sub-ensemble `exp018_archW`: **`AUC = 0.8182`** (`NoKR24_AUC = 0.8234`), `T54 = 0.63012`, `TWN54 = 0.62899`.
- **Kiểm toán 15-fold & Căn chuẩn OOF logit (`research/exp018_audit_local.py`, `outputs/research/exp018_local_audit.json`):**
  - Dù đã gắn `| Abs: yes/no`, vì `iclp=0.35` giảm trọng số mẫu âm không có abstract trong Train, `te_pb(a0)` (`0.661–0.711`) vẫn cao hơn `oof_pb(a0)` (`0.622–0.652`).
  - Khóa `has_abs=0` theo `z17` (`exp017_v1`), chỉ trộn `j18_e5_large` / `j18_specter2` đã căn mean trên nhóm `has_abs=1` giúp tăng đồng thời `FixedT`, `SmoothT`, `NoKR24` và `TestW_NoKR24` (`3/3` seeds).
- **3 bản đã build, validate & nộp Kaggle (`scripts/build_exp018_submission.py`, lượt #20–#22 ngày `2026-12-09 15:21 UTC`):**
  - **`submissions/exp018_v1.csv`** (`E4_a1_10e5_eg10gte@542`, SHA-256 `cbd33c6fbe5a...`, `VALID`, ID `59608297`): `FixedT542 = 0.63909`, `SmT = 0.63781`, `NoKR24 = 0.63721`, `TWN = 0.63834`, `AUC = 0.8280`, `Te = 361/596` (`+[1989, 1581, 1993, 1778] −[983]` vs `exp017_v1`) → **Public `0.67997`** (`−0.00030` vs `exp017_v1`).
  - **`submissions/exp018_v2.csv`** (`E0b_pb0_eg15_gte@54`, SHA-256 `aa19c8115ae2...`, `VALID`, ID `59608304`): giữ nguyên `358/596` của `exp017_v1` (`+0/−0`), chỉ thêm `15% j18_gte_large` vào `eg` (`FixedT54 = 0.63835`, `w17 = 59.2%`) → **Public `0.68000`** (`−0.00027` vs `exp017_v1`).
  - **`submissions/exp018_v3.csv`** (`E8_a1_10e5_05sp2_eg10gte@54`, SHA-256 `602772a2d39b...`, `VALID`, ID `59608315`): `FixedT54 = 0.63859`, **`SmT = 0.63788`**, `NoKR24 = 0.63667`, `TWN = 0.63782`, `3/3s`, `9/15f`, `Te = 363/596` (`+7/−2` vs `exp017_v1`, `0` thêm `a0`) → **Public `0.68086`** (**New Personal Best #2**, `+0.00059` vs `exp017_v1`, **`+0.00089` vs `exp018_v1`**, chỉ còn cách `#1 Groan tube` `0.00195`).
- **Chẩn đoán hậu kiểm (Post-mortem EXP-018):**
  1. Đối chứng `exp018_v2 (0.68000)` vs `exp017_v1 (0.68027)` trên **cùng 358 bài** chứng minh `j18_gte_large` làm tụt thứ hạng `Q` (`−0.00027`); `exp018_v3` cũng bị kéo tụt `~−0.00018` do dính `10% j18_gte_large` trong `eg`.
  2. Khác biệt duy nhất giữa `v3 (0.68086)` và `v1 (0.67997)` (dùng chung `eg`) là 4 bài `has_abs=1` nhờ `5% j18_specter2` + `t=0.540` (`+[1894, 2346, 2292] −[2514]`, trong đó `j18_specter2` chấm `2514` rất thấp `0.239` và `1894` rất cao `0.774`), đem về ngay **`+0.00089`**.
  3. Khác biệt với cú sập của `exp017_v2/v3` xác nhận: vùng `has_abs=1` ở `0.50–0.54` đang bị thiếu recall (`R`), trong khi `has_abs=0` đã chạm trần precision; đồng thời `SmoothT` dự đoán đúng thứ tự `v3 > v1/v2`.
  4. **Nút thắt tiếp theo (Bước 0 CPU + 30h GPU trên tài khoản đồng đội):** (a) Bước 0 trên CPU: gỡ `j18_gte_large` khỏi `eg`, chuẩn hóa lồng ghép `(mean, std)` theo từng nhóm `has_abs` trên OOF để giải phóng `j18_specter2 + j18_arctic_l_v2 + j18_e5_large + EXP-017 rich5`, tối ưu riêng `(thr_a1, thr_a0)` (dựng `submissions/exp018_v4.csv` làm bản dự phòng sạch trước khi có EXP-019); (b) Run 1 (`EXP-019`, T4×2): Retrieval-Augmented Cross-Encoder (`kNN-In-Context`) phá thế chấm cô lập từng bài.

---

## EXP-019 — Retrieval-Augmented Cross-Encoder (`kNN-In-Context`, `0% PL` + IW + Snapshot `0.35*ep3+0.65*ep4`, `Kaggle T4 x2`)
- **Ngày:** 2026-12-10 | **Kernel:** `khnhtrnvi/co3029-exp019-knn-ctx-t4x2` (private, `KernelWorkerStatus.COMPLETE`, `558.7 phút / 9.31h`) | **Dataset:** `khnhtrnvi/co3029-exp019-knn-ctx-data` (private).
- **Dữ liệu retrieval 0% leakage (`scripts/build_exp019_knn_pack.py` → `data/interim/exp019_meta.csv`, `exp019_knn_sim.npz`):** Top-24 láng giềng theo cosine multi-view label-free `0.45*qwen3_4b + 0.35*bge_m3 + 0.20*oa_specter2`; khi huấn luyện & suy luận (`scripts/kaggle_exp019_knn_ctx.py`, `max_len=512`), chỉ trích tối đa 4 láng giềng hợp lệ **thuộc tập train của từng fold** (`min_valid=10/24`, loại bản thân) kèm train-time Top-6 jitter (`std=0.015`) + random drop (`p=0.20`), chèn block `Similar Labeled Papers:` ngay trước `Abstract:`.
- **Kết quả 6/6 preset hoàn tất 100% (`6,114` OOF + `596` Test, `ts=3`, `0` NaN/Inf, đã cài vào `outputs/research/`):**
  - `knn19_arctic_l_v2` (`Snowflake/snowflake-arctic-embed-l-v2.0`): **`AUC = 0.8082`** (`N24A=0.8126`, `abs1=0.7721`, `abs0=0.8890`, `lics=0.7556`), **`T55 = 0.62624`** (single-model `T55` cao nhất trong nhánh `0% PL`).
  - `knn19_specter2` (`allenai/specter2_base`): `AUC = 0.8031`, `T55 = 0.62253` (`T54 = 0.62247`).
  - `knn19_e5_large`: `AUC = 0.7993`, `T55 = 0.61968`; `knn19_bge_m3`: `AUC = 0.7972`, `T55 = 0.61620`; `knn19_me5_large`: `AUC = 0.7967`, `T55 = 0.61891`; `knn19_scibert`: `AUC = 0.7871`, `T55 = 0.61242`.
  - Cụm `knn19_top3` (`arctic+sp2+m3`): `AUC = 0.8162`, **`T55 = 0.62896`**, `TWN54 = 0.62602`; `knn19_top2`: `AUC = 0.8157`, `T54 = 0.62808`; `knn19_W`: `AUC = 0.8165`.
- **Kiểm toán 15-fold & Phát hiện khoa học (`research/exp019_audit_local.py`, `outputs/research/exp019_local_audit.json`):**
  1. **Nhóm `has_abs=1` bị giới hạn bởi cắt cụt token (`max_len=512`):** việc chèn `Similar Labeled Papers:` ngay trước `Abstract:` đẩy phần nội dung cuối abstract của các bài dài ra ngoài `512` token, nên trộn `pb` `EXP-019` trên `has_abs=1` không tăng điểm so với `zv3` (`T54 0.63859 → 0.6370–0.6381`).
  2. **Nhóm `has_abs=0` (`AUC` kỷ lục nhưng dính bẫy 1 bài):** trộn `20–25% knn19_arctic_l_v2` đã chuẩn hóa lồng ghép `(mean, std)` theo `has_abs` đẩy **`AUC = 0.8284`**, `abs0_AUC = 0.8989`, `lics = 0.7734`, `FixedT54 = 0.63866`, nhưng kiểm tra diff Test phát hiện thêm bài `id=1032` (*"Introduction."*, `kr 2019`, `abs=0`, biên `v3=0.5117 → 0.5893–0.6463`, từng làm tụt điểm ở `exp017_v2/v3` và `exp007_v1`) kèm `id=1208`, `id=2848`, `id=2161` nên không chốt cho lượt nộp đơn.
  3. **Nâng cấp `eg` thuần dương với `knn19_specter2` (`G17_k19sp2_10`):** thay `10% j18_gte_large` (đã chứng minh hại `−0.00027` ở `exp018_v2`) trên nền `g17` sạch bằng **`0.90*g17 + 0.10*knn19_specter2`** trong khi giữ nguyên `100%` tập chọn `exp018_v3` (`zv3@0.540`, `363/596: 237 abs1 + 126 abs0, +0/−0`) vượt đồng thời **cả `exp018_v3` lẫn `exp018_v4`** trên mọi chỉ số (`FixedT=0.63861`, `Q=0.51750`, `SmoothT=0.63791`, `NoKR24=0.63666`, `TestW_NoKR24=0.63782`, thắng `2/3` seeds & `8/15` folds vs `v3` với **`w298_v3 = 55.2%`**, thắng `3/3` seeds & `12/15` folds vs `v4` với **`w298_v4 = 67.8%`**). Kiểm toán chuyển dịch hạng `eg` cho thấy đẩy đúng các bài logic/verification lõi (`Rahft +30`, `Constrained Horn Clauses +27`, `Triguarded Fragment +23`) và hạ đúng bài ngoại biên (`Proofgold -15`, `Preliminary Report -20`).
- **1 bản duy nhất đã dựng, validate & nộp Kaggle (`scripts/build_exp019_submission.py`):**
  - **`submissions/exp019_v1.csv`** (`G17_k19sp2_10`), SHA-256 `425852384ea38810314510b7656bb752bcf6168251fee5f57ffda67170b249ef`, `VALID`, `0` tie, `363/596` (`+0/−0` vs `exp018_v3`), lưu tại `outputs/exp019_v1/report.json`. **Thay thế bản chưa nộp `submissions/exp018_v4.csv`**. **Có nộp không?** Có, lượt **#23** (`2026-12-10 02:46 UTC`, Kaggle ID `59631600`) → **Public `0.68095`** (**New Personal Best #2**, `+0.00009` vs `exp018_v3 0.68086` trên cùng tập chọn `363/596`, rút khoảng cách tới `#1 Groan tube 0.68281` còn **`0.00186`**, bỏ xa `#3 +0.00395`).
- **Hướng kế tiếp (Run 2 `EXP-020`, ~20.7h quota còn lại):** vì `EXP-019` chứng minh cross-encoder `512`-token đã gần bão hòa trên câu ngắn và `has_abs=1` cần đọc **toàn bộ abstract không bị cắt cụt**, Run 2 cần chuyển sang biểu diễn năng lực lớn (`4B–8B` frozen retrieval embeddings + `has_abs=1` long-context specialist không gắn block kNN trước abstract).

---

## EXP-020 — Final Boss Run: `4B–8B` LLM Retrieval Embeddings + Untruncated Texts + Multi-Paradigm Fine-Tuning (`Kaggle T4 x2` + CPU)
- **Ngày:** 2026-12-10 | **Kernel:** `khnhtrnvi/co3029-exp020-final-boss-t4x2` (private, `KernelWorkerStatus.COMPLETE`, `591.5 phút / 9.86h`, `preflight 7 PASS | 0 WARN | 0 FAIL`) | **Dataset:** `khnhtrnvi/co3029-exp020-final-boss-data` (private).
- **Văn bản sạch không cắt cụt (`scripts/build_exp020_texts.py` → `data/interim/exp020_texts.csv`, `3,090` bài = `2,203 has_abs=1` + `887 has_abs=0`, `0% S2-TLDR`):**
  - Mở rộng abstract vượt trần 200 từ cho **389 bài** (tối đa **506 từ**); `sem_full_text` (`0% Prev/Next`, `[165, 259, 286, 345, 550]` từ); `joint_full_text` (`[188, 284, 309, 365, 572]` từ).
- **Thành phần GPU (`scripts/kaggle_exp020_final_boss.py`, 7/7 embeddings + 7/8 fine-tuned hoàn thành 100%, `0` NaN/Inf):**
  - **7 × `4B–8B` Frozen Retrieval Embeddings (`data/interim/emb20_*.npz`, unit L2 norm `[0.9998, 1.0002]`):** `bge_en_icl_7b_sem (4096)`, `e5_mistral_7b_sem/joint (4096)`, `qwen3_4b_sem/joint (2560)`, `qwen3_8b_sem/joint (4096)`.
  - **7 × Fine-Tuned Models (`0% PL`, `outputs/research/`):**
    - `sem20_arctic_l_v2`: **`AUC = 0.8072`** (`N24A=0.8110, abs1=0.7729, lics=0.7544`), `T55 = 0.62470`, `T54 = 0.62551` (single FT mạnh nhất).
    - `j20_qwen3_06b_lora` (`Qwen3-Embedding-0.6B` LoRA trên `joint_full_text`): `AUC = 0.7995` (**`cav = 0.7865`**), `T55 = 0.62350`.
    - `sem20_e5_large`: `AUC = 0.7996`, `T55 = 0.62059`; `sem20_specter2`: `AUC = 0.7987`, `T55 = 0.62437`; `sem20_bge_m3`: `AUC = 0.7961`, `T55 = 0.61745`.
    - `abs1_spec_e5_large`: `AUC = 0.7663` (`abs1=0.7597`), `T55 = 0.60808`; `abs1_spec_specter2`: `AUC = 0.7531`.
    - (`abs1_spec_arctic_l_v2` được script bỏ qua an toàn ở cuối giờ khi còn `38.5 phút < 85.0 phút`).
- **Mô hình hóa CPU 0% leakage trên `4B–8B` (`research/exp020_llm_emb_cv.py`):**
  - `exp020_embed_q10_8b_iw`: **`AUC = 0.8048`** (`N24A=0.8088, abs1=0.7683, lics=0.7340, T55=0.62251, T54=0.62318`), vượt `exp013_embed_q10_s2_v2_iw` (`0.8041/0.8085/0.7674/0.7322`) với **`0% S2-TLDR`**.
  - Cụm tuyến tính/MLP trên embedding `4B–8B` trực giao cao (`corr(pb) = 0.697–0.766`, `corr(eg) = 0.754–0.780` với `exp019_v1`): `exp020_llm8b_mlp` (`AUC=0.7387`), `exp020_llm8b_joint_lr` (`0.7301`), `exp020_llm8b_sem_lr` (`0.7275`), `exp020_llm8b_abs1_spec` (`0.6869`) → ghép thành **`llm8b_3`** (`AUC=0.7545, T55=0.59324`).
- **Kiểm toán 15-fold & Phân tích `W/T/L` (`research/exp020_audit_local.py` → `outputs/research/exp020_local_audit.json`, kèm kiểm tra bổ sung sau khi sửa bộ lọc `not has1581` trong `part4`):**
  - Kiểm tra đối chứng 1.000 tập con 298 bài (cả `All` ngẫu nhiên và `TW` khớp phân phối venue Test `NoKR24`) so với `exp019_v1 (0.68095)`:
    - **`EG5c`** (giữ `100%` tập chọn `363/596` của `exp019_v1`, nâng `eg = 0.62*g17 + 0.07*knn19_sp2 + 0.06*j18_gte + 0.12*exp020_embed_q10_8b_iw + 0.07*j20_qwen3_06b_lora + 0.06*sem20_arctic_l_v2`): **`FixedT54 = 0.63882` (`+0.00021`, `3/3s`, `12/15f`)**, `SmT = 0.63812`, `TWN = 0.63811`, **`TW Win/Loss = 79.7% / 20.3%`** (`mean +0.00031`), nhưng xác suất nhảy vượt trần `+0.00186` trên Test chỉ `1.6%`.
    - **`EG5c+L8_05`** (thêm `5%` cụm trực giao `llm8b_3` đã căn offset lồng ghép theo fold trên riêng `has_abs=1`: `0.95*z19 + 0.05*nested_off(llm8b_3)`, giữ nguyên `has_abs=0` `126/168` và kết hợp `eg = EG5c`): **`FixedT54 = 0.63897` (`+0.00036`, `3/3s`, `7/15f`)**, `Q = 0.51689`, `R = 0.83775`, **`SmT = 0.63815`**, **`NoKR24 = 0.63695`**, **`TestW_NoKR24 = 0.63818`**, `AUC = 0.82775`, **`w298_500 = 52.8%`**, `TW Win/Loss = 63.6% / 36.4%` (`mean +0.00048`), xác suất nhảy mạnh **`P(+0.00186) = 21.9%`**.
  - Vì đội đã nắm chắc hai bản an toàn `0.68095` (`exp019_v1`) và `0.68086` (`exp018_v3`) cho 3 slot Final Private LB và đây là lần nộp cuối cùng để công phá `#1 (0.68281, +0.00186)`, khóa **`EG5c+L8_05`** (thay thế `2` bài `cav` bằng `5 lics + 2 cav` → `Te = 368/596: 242 abs1 + 126 abs0`, `1032=0, 1581=1`).
- **Các bản đã dựng & validate:**
  - **`submissions/exp020_v1.csv`** (`EG5c+L8_05`, `scripts/build_exp020_submission.py` → `outputs/research/exp020_submission_report.json`), SHA-256 `9a1d89bb435af8ac0138ae8eb9e321aecc8d3584a4a73b9a6009dc84d9eba646`, `RESULT: VALID`, `368/596` (`+7/−2` vs `exp019_v1`) → **Public `0.67818`** (`−0.00277` vs `exp019_v1`, lượt ngày `2026-12-10 13:52 UTC`). **Hậu kiểm:** `+5% llm8b_3` (`AUC 0.7545`, mean logit Test `+0.893` vs `zt19 +0.725`) đã loại nhầm đúng 2 bài `cav` (`1894, 2292`) vốn kéo `exp018_v3` tăng `+0.00089`, đồng thời đẩy thêm 7 bài biên có tỷ lệ dương OOF thấp (`pos_rate 0.20`), cộng thêm dính `6% j18_gte_large` trong `eg`.
  - **`submissions/exp020_v2.csv`** (`EG1_75g19_12eq_07qw_06ar`, `scripts/build_exp020_v2_submission.py` → `outputs/research/exp020_v2_submission_report.json`), SHA-256 `8a2ad2e38a4d9bd11a5b5c15179b29fa2b3a569e16cc55df3b3d5b921c78752e`, `RESULT: VALID`, `596` dòng (`363` dương / `233` bằng `0`, `0` tie): **gỡ 100% `llm8b_3` khỏi `pb` và 100% `j18_gte_large` khỏi `eg`**, giữ `100%` tập chọn sạch `363/596` (`+0/−0` vs `exp019_v1`), nâng xếp hạng `eg = 0.75*g19 + 0.12*exp020_embed_q10_8b_iw + 0.07*j20_qwen3_06b_lora + 0.06*sem20_arctic_l_v2` → **`FixedT54 = 0.63878` (`+0.00017`, `3/3` seeds, `11/15` folds)**, `Q = 0.51773`, `SmoothT = 0.63808`, `NoKR24 = 0.63682`, `TestW_NoKR24 = 0.63802`, `w298_500 = 72.4%`, `TW Win/Loss = 75.4% / 24.6%` (`mean +0.00026`). **Có nộp không?** Có, lượt **#25** (`2026-12-10 ~13:57 UTC`) → **Public `0.68087`** (**#2 cá nhân & #2 team**, **`+0.00269`** vs `exp020_v1 0.67818`, **`+0.00001`** vs `exp018_v3 0.68086`, kém `exp019_v1 0.68095` đúng **`−0.00008`** — nằm sâu trong vùng auto-select 3 slot Final Private LB cùng `exp019_v1` và `exp018_v3`).

