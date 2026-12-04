# Submission log — NAM PHẠM HOÀNG

> Giữ nguyên các file CSV đã nộp tại đường dẫn ghi trong bảng. Không ghi token.

## Ngân sách
- Quota: **3/ngày/team** ([Xác minh] 2026-11-11). Deadline: 2026-12-14 23:59:59 UTC. Số final submission được chọn: **tối đa 3** (trang Submissions của Kaggle, 2026-11-14: "Select up to 3 submissions… If less than 3 are selected, Kaggle will automatically select from your best scoring submissions"; trả lời Q-05)
- Quota reset lúc **00:00 UTC = 07:00 sáng giờ VN** (trang Submit lúc ≈02:00 VN 14/11 báo "resets in 5 hours"). Ngày UTC 2026-11-13 đã dùng **3/3**; ngày UTC 2026-12-02 đã dùng **1/3**; ngày UTC 2026-12-03 đã dùng **3/3**. Tổng cá nhân đến nay: **7 lượt**.
- Final (chưa chọn tay; Kaggle tự chọn từ bản có điểm cao nhất nếu < 3 được chọn). Đề xuất theo CV: **EXP-007 v2**, EXP-006, EXP-005.
- Chỉ nộp khi có bằng chứng local tốt hơn lần trước, vượt mức nhiễu.
- Cuối kỳ gộp team: tổng lượt của cả nhóm phải dưới trần (docs/14).

## Mốc trên Public LB (quan sát 2026-12-03 từ screenshot)
- Benchmark của host (dòng riêng, icon benchmark, không có thành viên): **0.60953**.
- Team sinh viên tên `baseline_submission.csv`: **0.66962**. Top 1 (`Groan tube`): **0.68281**; Top 2 (`B.F.S - Brute Force Squad`): **0.67700**; Top 3 (`Data Hiding`): **0.67698**; Top 4 (`Nhóm 7`): **0.67610**; **#5 (`NAM PHẠM HOÀNG`): `0.67489`**; #6 (`RTX5090`): **0.67252**.

## Nhật ký

| # | Ngày UTC | EXP id | File | SHA-256 (12 ký tự đầu) | Commit | Local CV (mean±std) | Public | Kaggle submission id | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|
| 7 | 2026-12-03 ~14:06 (21:06 giờ VN, từ screenshot) | exp007_v2 | `submissions/exp007_v2.csv` | `3341aac6c016` | chưa commit | 0.63768 (clean zero-leak FixedT55, Q 0.5198, R 0.8261; +0.00161 vs exp006_v1 t=0.55; P0 0.63581, AUC 0.8249) | **0.67489** | *(chưa lấy được ID: nộp tay)* | **Personal best, giữ hạng 5** (cách #4 Nhóm 7 0.00121, #3 Data Hiding 0.00209, #2 B.F.S 0.00211). So với `exp006_v1`: Public +0.00203, clean CV +0.00161 (đòn bẩy 1.26×); so với `exp007_v1`: +0.00216. `CleanHyb_v2_Sp` thuần dương 0% leakage (bỏ StackQ hệ số âm), chọn 354/596 (0 tie), đổi 12 bài so với `exp006_v1` (+5 bài lõi, −7 bài nhiễu/biên). |
| 6 | 2026-12-03 ~13:48 (20:48 giờ VN, từ screenshot) | exp007_v1 | `submissions/exp007_v1.csv` | `ea3ae2aa4f38` | chưa commit | 0.63760 (honest P3_g1, AUC 0.8295; phát hiện sau đó StackQ bị leakage `q10_df` + hệ số âm đa cộng tuyến) | **0.67273** | *(chưa lấy được ID: nộp tay)* | Kém `exp006_v1` (−0.00013), giữ hạng 5 (`best 0.67286`). Chọn 350/596 (0 tie). `PriorStackQ_v2_Abs3 + P3_plugin_g1` dùng 100% StackQ nên bị hệ số âm (`z_gbdt −0.31, vol_b −0.41, nb_b_1.5 −0.26`) loại oan 4 bài Verification/Logic (`1723, 1908, 2854, 2265`) và thêm nhầm 4 bài nhiễu (`1032, 1931, 2052, 2900`). |
| 5 | 2026-12-03 ~01:09 (08:09 giờ VN, từ screenshot) | exp006_v1 | `submissions/exp006_v1.csv` | `8e8fdd675d24` | chưa commit | 0.6361 ± 0.0081 (Q 0.5233, R 0.8124; honest 0.6366, +0.0059 vs EXP-004, AUC 0.8288) | **0.67286** | *(chưa lấy được ID: chưa dùng CLI nộp)* | **Personal best, hạng 5 lúc nộp** (vượt #6 RTX5090 0.67252, sau #4 Data Hiding 0.67353). CV lệch LB +0.0368. So với #4: Public +0.00072, CV +0.0006 (run_exp) / +0.0010 (honest). `HybQ(C=0.05)` trên `top3` (`specter2`, `roberta_base`, `roberta_large`), chọn 356/596 (`t=0.55`), trùng `exp005_v1` 347, bỏ 6, thêm 9 (`lics +3`). |
| 4 | 2026-12-02 ~10:30 (17:30 giờ VN, từ screenshot) | exp005_v1 | `submissions/exp005_v1.csv` | `a2f239489970` | chưa commit | 0.6355 ± 0.0077 (Q 0.5178, R 0.8241; honest 0.6356, +0.0049 vs EXP-004, AUC 0.8233) | **0.67214** | *(chưa lấy được ID: chưa có Kaggle CLI/MCP trong phiên này)* | **Personal best, hạng 6 lúc nộp** (sau #5 0.67252, vượt BMLV 0.67126 và HÀO LÝ QUỐC 0.67103). CV lệch LB +0.0366. So với #3: Public +0.00296, CV +0.0054 (run_exp) / +0.0049 (honest). Chọn 353/596, threshold 0.55; trùng EXP-004 332 bài, bỏ 21, thêm 21. `0.5*E4 + 0.5*ctx_ord(specter2,roberta_base) + compact_q10(0.35z,0.40g)` |
| 3 | 2026-11-13 22:24 (05:24 ngày 14/11 giờ VN) | exp004_ft_ens_v1 | `submissions/exp004_ft_ens_v1.csv` | `a89e78ee4b4f` | `001d413` | 0.6302 ± 0.0091 (Q 0.523, R 0.796), cùng quy trình chọn ngưỡng với EXP-003 (0.6178) | **0.66918** | 58322632 | **Hạng 8 lúc nộp** (top 0.68281). CV lệch LB +0.039. So với #2: Public +0.0226, CV +0.0123 (cùng chiều). Δ CV dưới mức +0.015 đặt ra; sinh viên đồng ý vẫn nộp bản tốt nhất. Chọn 353/596, threshold 0.60; trùng EXP-003 311 bài, bỏ 52, thêm 42 |
| 2 | 2026-11-13 18:50 (01:50 ngày 14/11 giờ VN) | exp003_embed_v1 | `submissions/exp003_embed_v1.csv` | `11645f1f4e2e` | `cd8f9ef` | 0.6178 ± 0.0097 (Q 0.515, R 0.773) | **0.64656** | 58318548 | Hạng 21/26 lúc nộp; CV lệch LB +0.029. Chọn 363/596, threshold 0.55. Embeddings MiniLM+MPNet+SPECTER + kNN + TF-IDF |
| 1 | 2026-11-13 17:19 (00:19 ngày 14/11 giờ VN) | exp002_logreg_text | `submissions/exp002_logreg_text.csv` | `84a1f29f739b` | chưa commit (message ghi `<commit-hash>` nguyên văn) | 0.5768 ± 0.0111 (Q 0.451, R 0.802) | **0.59467** | 58316339 | Dưới benchmark host 0.60953. CV lệch LB +0.018, trong mức nhiễu |

Submission id và giờ nộp của #1, #2 lấy từ `kaggle competitions submissions assignment-data-mining-261` (2026-11-13 22:09 UTC).
