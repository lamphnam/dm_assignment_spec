#!/usr/bin/env python3
"""Phân tích các submission CỦA BẠN để biết điểm Public thay đổi vì đâu và đáng tin đến mức nào.

Chỉ đọc file local (submissions/*.csv, submissions/LOG.md, tùy chọn data/raw/train.csv).
Không liên lạc Kaggle, không nộp bài, không suy ra label ẩn của Public/Private.

Lệnh con:
  log      Đọc submissions/LOG.md: CV vs Public, độ lệch Public-CV, Δ giữa các lần nộp liên tiếp,
           số bài bị đổi giữa hai file, kiểm tra SHA-256 của file với log, xếp hạng theo CV.
  compare  So hai file id,priority: bài thêm/bỏ, tương quan thứ hạng, top-k trùng nhau, dịch chuyển vị trí.
  matrix   Ma trận Jaccard của tập bài được chọn và Spearman giữa nhiều file (xem các ứng viên có thật sự khác nhau không).
  inspect  Thống kê một file: số bài chọn, phân phối priority, tie, SHA-256, khớp dòng nào trong LOG.
  selftest Kiểm thử nội bộ bằng dữ liệu giả.

Ví dụ:
  python -I tools/submission_audit.py log
  python -I tools/submission_audit.py compare submissions/exp005_v1.csv submissions/exp006_v1.csv
  python -I tools/submission_audit.py matrix submissions/exp00[3-6]*.csv
  python -I tools/submission_audit.py inspect submissions/exp006_v1.csv
  python -I tools/submission_audit.py selftest

Quy ước thứ tự giống bộ chấm (docs/reference/competition-pages/evaluation.md): bỏ priority 0, sắp giảm dần theo priority,
hòa thì tăng dần theo id coi như TEXT. Chỉ dùng stdlib (Python >= 3.9).

Exit code: 0 = ok, 1 = lỗi dữ liệu / selftest fail, 2 = không thấy file.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import math
import re
import statistics
import sys
import tempfile
from pathlib import Path

TOTAL_N = 596   # số bài test
PUBLIC_N = 298  # số bài thuộc Public (hidden split, evaluation.md)
NOISE_DEFAULT = 0.015  # docs/15 §1: std của điểm Public ~0.015-0.02 do chỉ có 298 bài. Ngưỡng tham khảo, không phải kiểm định.


# ----------------------------------------------------------------------------- đọc file

def read_submission(path: str) -> dict[str, float]:
    """Đọc id,priority. Ném ValueError nếu header sai, priority không hữu hạn/âm, hoặc id trùng."""
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows or [c.strip() for c in rows[0]] != ["id", "priority"]:
        raise ValueError(f"{path}: header phải đúng là id,priority")
    sub: dict[str, float] = {}
    for n, r in enumerate(rows[1:], start=2):
        if not r:
            continue
        if len(r) != 2:
            raise ValueError(f"{path}:{n}: cần đúng 2 cột")
        key = r[0].strip()
        try:
            v = float(r[1])
        except ValueError:
            raise ValueError(f"{path}:{n}: priority không phải số ({r[1]!r})") from None
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"{path}:{n}: priority phải hữu hạn và >= 0 ({r[1]!r})")
        if key in sub:
            raise ValueError(f"{path}:{n}: id trùng {key}")
        sub[key] = v
    return sub


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluator_order(sub: dict[str, float]) -> list[str]:
    """Danh sách đọc theo bộ chấm: priority > 0, giảm dần, hòa thì id tăng dần theo text."""
    return sorted((i for i, v in sub.items() if v > 0), key=lambda i: (-sub[i], i))


# ----------------------------------------------------------------------------- thống kê nhỏ

def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def pearson(x: list[float], y: list[float]) -> float:
    n = len(x)
    if n < 3:
        return float("nan")
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return float("nan")
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(sxx * syy)


def spearman(x: list[float], y: list[float]) -> float:
    return pearson(average_ranks(x), average_ranks(y))


def kendall_tau_b(x: list[float], y: list[float]) -> float:
    n = len(x)
    conc = disc = tie_x = tie_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tie_x += 1
            elif dy == 0:
                tie_y += 1
            elif (dx > 0) == (dy > 0):
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + tie_x) * (conc + disc + tie_y))
    return (conc - disc) / denom if denom else float("nan")


def public_share_of_changed(n_changed: int, total: int = TOTAL_N, public: int = PUBLIC_N) -> tuple[float, float]:
    """Kỳ vọng và độ lệch chuẩn số bài đổi rơi vào Public (siêu bội, vì split Public/Private ẩn)."""
    if n_changed <= 0:
        return 0.0, 0.0
    p = public / total
    mean = n_changed * p
    var = n_changed * p * (1 - p) * (total - n_changed) / (total - 1)
    return mean, math.sqrt(max(var, 0.0))


# ----------------------------------------------------------------------------- so sánh hai file

def compare(a: dict[str, float], b: dict[str, float], ks=(25, 50, 100, 200)) -> dict:
    oa, ob = evaluator_order(a), evaluator_order(b)
    sa, sb = set(oa), set(ob)
    pos_a = {i: r + 1 for r, i in enumerate(oa)}
    pos_b = {i: r + 1 for r, i in enumerate(ob)}
    common = sorted(sa & sb, key=lambda i: pos_a[i])
    xs = [float(pos_a[i]) for i in common]
    ys = [float(pos_b[i]) for i in common]
    shifts = [abs(pos_a[i] - pos_b[i]) for i in common]
    topk = {k: len(set(oa[:k]) & set(ob[:k])) / k for k in ks if k <= min(len(oa), len(ob))}
    return {
        "n_a": len(oa),
        "n_b": len(ob),
        "common": len(common),
        "dropped": sorted(sa - sb),  # có trong A, không có trong B
        "added": sorted(sb - sa),    # có trong B, không có trong A
        "changed": len(sa ^ sb),
        "jaccard": len(sa & sb) / len(sa | sb) if (sa | sb) else float("nan"),
        "spearman": spearman(xs, ys) if len(common) >= 3 else float("nan"),
        "kendall": kendall_tau_b(xs, ys) if len(common) >= 3 else float("nan"),
        "mean_shift": (sum(shifts) / len(shifts)) if shifts else float("nan"),
        "shift_gt50": (sum(1 for s in shifts if s > 50) / len(shifts)) if shifts else float("nan"),
        "topk": topk,
    }


def fmt(x: float, spec: str = ".3f") -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


# ----------------------------------------------------------------------------- đọc LOG.md

_NUM = re.compile(r"[-+]?\d+\.\d+")


def _first_float(cell: str) -> float | None:
    m = _NUM.search(cell.replace("*", ""))
    return float(m.group()) if m else None


def parse_log(path: str | Path) -> list[dict]:
    """Đọc bảng nhật ký theo tên cột (khớp docs/templates/submission-log.md). Trả về các dòng đã sắp theo #."""
    header: list[str] | None = None
    rows: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if header is None:
            if cells and cells[0] == "#":
                header = [c.lower() for c in cells]
            continue
        if not cells[0].isdigit():
            continue
        if len(cells) > len(header):  # ô ghi chú có thể chứa dấu |
            cells = cells[: len(header) - 1] + [" | ".join(cells[len(header) - 1:])]
        if len(cells) < len(header):
            cells += [""] * (len(header) - len(cells))

        def col(pred) -> str:
            for k, h in enumerate(header):
                if pred(h):
                    return cells[k]
            return ""

        cv_cell = col(lambda h: h.startswith("local"))
        q = re.search(r"\bQ\s*(\d\.\d+)", cv_cell)
        r = re.search(r"\bR\s*(\d\.\d+)", cv_cell)
        sd = re.search(r"±\s*(\d\.\d+)", cv_cell)
        sha = re.sub(r"[^0-9a-fA-F]", "", col(lambda h: h.startswith("sha")))
        rows.append({
            "n": int(cells[0]),
            "date": col(lambda h: h.startswith("ngày")),
            "exp": col(lambda h: h.startswith("exp")).strip("`"),
            "file": col(lambda h: h == "file").strip("`"),
            "sha": sha.lower(),
            "cv": _first_float(cv_cell),
            "cv_sd": float(sd.group(1)) if sd else None,
            "q": float(q.group(1)) if q else None,
            "r": float(r.group(1)) if r else None,
            "public": _first_float(col(lambda h: h == "public")),
        })
    rows.sort(key=lambda d: d["n"])
    return rows


def worthwhile_share(train_csv: str | Path) -> float | None:
    """Tỉ lệ bài có Label > 1 trong train, bỏ iclp (Test không có iclp, docs/05 §5). None nếu không đọc được."""
    p = Path(train_csv)
    if not p.is_file():
        return None
    with open(p, encoding="utf-8-sig", newline="") as fh:
        rd = csv.DictReader(fh)
        lab = next((k for k in (rd.fieldnames or []) if k.lower() == "label"), None)
        ven = next((k for k in (rd.fieldnames or []) if k.lower() == "venue"), None)
        if lab is None:
            return None
        ys = [int(r[lab]) for r in rd if r[lab].strip() and (ven is None or r[ven].strip().lower() != "iclp")]
    return sum(1 for y in ys if y > 1) / len(ys) if ys else None


# ----------------------------------------------------------------------------- lệnh con

def cmd_log(a) -> int:
    log_path = Path(a.log)
    if not log_path.is_file():
        print(f"ERROR không thấy {log_path}")
        return 2
    root = Path(a.root) if a.root else log_path.resolve().parent.parent
    rows = parse_log(log_path)
    if not rows:
        print(f"{log_path}: không có dòng nhật ký nào")
        return 1

    subs: dict[int, dict[str, float] | None] = {}
    sha_state: dict[int, str] = {}
    for r in rows:
        fp = root / r["file"] if r["file"] else None
        if fp is None or not fp.is_file():
            subs[r["n"]], sha_state[r["n"]] = None, "thiếu file"
            continue
        try:
            subs[r["n"]] = read_submission(str(fp))
        except ValueError as e:
            subs[r["n"]] = None
            print(f"WARNING {e}")
        full = sha256_file(fp)
        sha_state[r["n"]] = "—" if not r["sha"] else ("ok" if full.startswith(r["sha"]) else "LỆCH")

    print(f"{'#':>2}  {'exp':<20} {'CV':>7} {'Public':>8} {'Pub-CV':>8} | {'dCV':>8} {'dPub':>8} {'đổi':>4} {'~Pub':>5} {'rho':>5} {'trong nhiễu':>11} | sha")
    prev = None
    agree = pairs = 0
    for r in rows:
        off = (r["public"] - r["cv"]) if (r["public"] is not None and r["cv"] is not None) else None
        d_cv = d_pub = None
        changed = exp_pub = rho = None
        if prev is not None:
            if r["cv"] is not None and prev["cv"] is not None:
                d_cv = r["cv"] - prev["cv"]
            if r["public"] is not None and prev["public"] is not None:
                d_pub = r["public"] - prev["public"]
            if d_cv is not None and d_pub is not None and d_cv != 0 and d_pub != 0:
                pairs += 1
                agree += int((d_cv > 0) == (d_pub > 0))
            sa, sb = subs.get(prev["n"]), subs.get(r["n"])
            if sa is not None and sb is not None:
                c = compare(sa, sb)
                changed, rho = c["changed"], c["spearman"]
                exp_pub = public_share_of_changed(changed)[0]
        within = "" if d_pub is None else ("có" if abs(d_pub) < a.noise else "không")
        print(f"{r['n']:>2}  {r['exp'][:20]:<20} {fmt(r['cv'], '.4f'):>7} {fmt(r['public'], '.5f'):>8} "
              f"{fmt(off, '+.4f'):>8} | {fmt(d_cv, '+.4f'):>8} {fmt(d_pub, '+.5f'):>8} "
              f"{('—' if changed is None else str(changed)):>4} {('—' if exp_pub is None else f'{exp_pub:.0f}'):>5} "
              f"{fmt(rho, '.2f'):>5} {within:>11} | {sha_state[r['n']]}")
        prev = r

    both = [(r["cv"], r["public"]) for r in rows if r["cv"] is not None and r["public"] is not None]
    print()
    if len(both) >= 2:
        offs = [p - c for c, p in both]
        sd = statistics.stdev(offs) if len(offs) >= 2 else float("nan")
        print(f"Public - CV: trung bình {statistics.mean(offs):+.4f}, std {fmt(sd, '.4f')}, n={len(offs)}")
    if len(both) >= 3:
        print(f"Spearman(CV, Public) = {fmt(spearman([c for c, _ in both], [p for _, p in both]), '.2f')} trên n={len(both)} lần nộp (n nhỏ, chỉ mang tính mô tả)")
    if pairs:
        print(f"Δ liên tiếp cùng chiều giữa CV và Public: {agree}/{pairs}")

    w_share = worthwhile_share(a.train)
    if w_share:
        w_pub = w_share * PUBLIC_N
        print(f"Ước lượng ~{w_pub:.0f} bài đáng đọc (Label>1) trong Public; mỗi bài đáng đọc thêm/bớt đổi Coverage khoảng {1 / w_pub:.4f}. "
              "Dùng để hình dung độ lớn, vì split Public/Private ẩn và Test lệch phân phối so với train.")
    print(f"Cột 'trong nhiễu': |dPub| < {a.noise} (std điểm Public theo docs/15, ngưỡng tham khảo, không phải kiểm định). "
          "'đổi' = số bài chọn khác nhau với lần trước; '~Pub' = số bài đổi kỳ vọng rơi vào Public (một nửa).")

    ranked = sorted((r for r in rows if r["cv"] is not None), key=lambda r: -r["cv"])
    print("\nXếp hạng theo CV (căn cứ chính để chọn final, NFR-04: không dùng riêng điểm Public):")
    for k, r in enumerate(ranked, start=1):
        sd = f" ± {r['cv_sd']:.4f}" if r["cv_sd"] is not None else ""
        print(f"  {k}. #{r['n']} {r['exp']}  CV {r['cv']:.4f}{sd}  Public {fmt(r['public'], '.5f')}")
    if len(ranked) > 1 and ranked[0]["cv_sd"] is not None:
        gap = ranked[0]["cv"] - ranked[1]["cv"]
        print(f"  Khoảng cách CV hạng 1 và 2: {gap:+.4f} (std theo fold của hạng 1: {ranked[0]['cv_sd']:.4f})")
    return 0


def cmd_compare(a) -> int:
    for p in (a.a, a.b):
        if not Path(p).is_file():
            print(f"ERROR không thấy {p}")
            return 2
    try:
        sa, sb = read_submission(a.a), read_submission(a.b)
    except ValueError as e:
        print(f"ERROR {e}")
        return 1
    c = compare(sa, sb)
    print(f"A: {a.a}  chọn {c['n_a']}\nB: {a.b}  chọn {c['n_b']}")
    print(f"Chung {c['common']}, chỉ có trong A (bỏ): {len(c['dropped'])}, chỉ có trong B (thêm): {len(c['added'])}, tổng khác nhau: {c['changed']}, Jaccard {fmt(c['jaccard'])}")
    mean, sd = public_share_of_changed(c["changed"])
    print(f"Số bài đổi kỳ vọng rơi vào Public: {mean:.1f} ± {sd:.1f} (split ẩn, siêu bội {PUBLIC_N}/{TOTAL_N})")
    print(f"Trên {c['common']} bài chung: Spearman {fmt(c['spearman'])}, Kendall tau-b {fmt(c['kendall'])}, "
          f"dịch vị trí trung bình {fmt(c['mean_shift'], '.1f')}, tỉ lệ dịch > 50 vị trí {fmt(c['shift_gt50'])}")
    if c["topk"]:
        print("Top-k trùng nhau: " + ", ".join(f"k={k}: {v:.2f}" for k, v in c["topk"].items()))
    lim = a.show
    if c["dropped"]:
        print(f"Bỏ (A -> 0), {min(lim, len(c['dropped']))}/{len(c['dropped'])} id đầu: {', '.join(c['dropped'][:lim])}")
    if c["added"]:
        print(f"Thêm (0 -> B), {min(lim, len(c['added']))}/{len(c['added'])} id đầu: {', '.join(c['added'][:lim])}")
    return 0


def cmd_matrix(a) -> int:
    files: list[str] = []
    for pat in a.files:
        files.extend(sorted(glob.glob(pat)) or [pat])
    files = list(dict.fromkeys(files))
    if len(files) < 2:
        print("ERROR cần ít nhất 2 file")
        return 2
    subs = {}
    for f in files:
        if not Path(f).is_file():
            print(f"ERROR không thấy {f}")
            return 2
        try:
            subs[f] = read_submission(f)
        except ValueError as e:
            print(f"ERROR {e}")
            return 1
    names = [Path(f).stem for f in files]
    w = max(len(n) for n in names)
    print("Chọn: " + ", ".join(f"{n}={len(evaluator_order(subs[f]))}" for n, f in zip(names, files)))
    for title, key in (("Jaccard của tập bài được chọn", "jaccard"), ("Spearman trên các bài cùng được chọn", "spearman")):
        print(f"\n{title}")
        print(" " * (w + 1) + " ".join(f"{k + 1:>6}" for k in range(len(files))))
        for i, fi in enumerate(files):
            cells = []
            for j, fj in enumerate(files):
                cells.append(f"{1.0:>6.3f}" if i == j else f"{compare(subs[fi], subs[fj])[key]:>6.3f}")
            print(f"{names[i]:<{w}} " + " ".join(cells) + f"  [{i + 1}]")
    return 0


def cmd_inspect(a) -> int:
    rc = 0
    log_rows = parse_log(a.log) if Path(a.log).is_file() else []
    for f in a.files:
        if not Path(f).is_file():
            print(f"ERROR không thấy {f}")
            rc = 2
            continue
        try:
            sub = read_submission(f)
        except ValueError as e:
            print(f"ERROR {e}")
            rc = 1
            continue
        full = sha256_file(f)
        pos = [v for v in sub.values() if v > 0]
        ties = sum(n for n in _counts(pos).values() if n > 1)
        print(f"file: {f}\nsha256: {full}\nhàng: {len(sub)}  chọn (priority>0): {len(pos)}  tỉ lệ: {len(pos) / len(sub) if sub else 0:.3f}")
        if pos:
            qs = statistics.quantiles(pos, n=10) if len(pos) >= 2 else pos
            print(f"priority>0: min {min(pos):.4f}, max {max(pos):.4f}; thập phân vị: " + ", ".join(f"{q:.2f}" for q in qs))
        print(f"giá trị priority>0 trùng nhau (cần hòa theo id text): {ties}")
        hit = [r for r in log_rows if r["sha"] and full.startswith(r["sha"])]
        print("khớp LOG: " + (", ".join(f"#{r['n']} {r['exp']} Public {fmt(r['public'], '.5f')}" for r in hit) if hit else "không có dòng nào khớp SHA-256"))
        print()
    return rc


def _counts(vals: list[float]) -> dict[float, int]:
    out: dict[float, int] = {}
    for v in vals:
        out[v] = out.get(v, 0) + 1
    return out


# ----------------------------------------------------------------------------- selftest

def cmd_selftest(_a) -> int:
    ok = True

    def check(name: str, cond: bool) -> None:
        nonlocal ok
        print(f"{'PASS' if cond else 'FAIL'} {name}")
        ok = ok and cond

    def close(x: float, y: float) -> bool:
        return abs(x - y) < 1e-9

    # S1: hòa theo id TEXT ("10" < "9"), priority 0 bị loại
    check("S1 thứ tự: hòa theo id text", evaluator_order({"10": 5, "9": 5, "2": 0, "1": 7}) == ["1", "10", "9"])
    # S2: Spearman / Kendall
    check("S2 spearman=1", close(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0))
    check("S2 spearman=-1", close(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0))
    check("S2 kendall=-1", close(kendall_tau_b([1, 2, 3], [3, 2, 1]), -1.0))
    check("S2 average_ranks có hòa", average_ranks([1, 1, 2]) == [1.5, 1.5, 3.0])
    # S3: compare với kết quả tính tay
    a = {"a": 3.0, "b": 2.0, "c": 1.0, "d": 0.0}
    b = {"a": 3.0, "b": 1.0, "c": 2.0, "d": 5.0}
    c = compare(a, b, ks=(2,))
    check("S3 thêm/bỏ", c["added"] == ["d"] and c["dropped"] == [] and c["changed"] == 1)
    check("S3 spearman=0.5", close(c["spearman"], 0.5))
    check("S3 kendall=1/3", close(c["kendall"], 1 / 3))
    check("S3 jaccard=3/4", close(c["jaccard"], 0.75))
    check("S3 top-2 trùng 1/2", close(c["topk"][2], 0.5))
    # S4: kỳ vọng số bài đổi rơi vào Public
    check("S4 n=0", public_share_of_changed(0) == (0.0, 0.0))
    m, s = public_share_of_changed(TOTAL_N)
    check("S4 n=596 -> 298, sd 0", close(m, 298.0) and close(s, 0.0))
    m, _ = public_share_of_changed(20)
    check("S4 n=20 -> 10", close(m, 10.0))
    # S5: parse LOG (cột sắp xếp tự do, ô ghi chú có dấu |, Public bọc **)
    sample = (
        "| # | Ngày UTC | EXP id | File | SHA-256 (12 ký tự đầu) | Commit | Local CV (mean±std) | Public | Kaggle submission id | Ghi chú |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n"
        "| 2 | 2026-12-03 | exp_b | `submissions/b.csv` | `ABCDEF012345` | x | 0.6361 ± 0.0081 (Q 0.5233, R 0.8124; honest 0.6366) | **0.67286** | 1 | a | b |\n"
        "| 1 | 2026-11-13 | exp_a | `submissions/a.csv` | `0123456789ab` | x | 0.5768 ± 0.0111 (Q 0.451, R 0.802) | | | |\n"
    )
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "LOG.md"
        lp.write_text(sample, encoding="utf-8")
        rows = parse_log(lp)
        check("S5 sắp theo #", [r["n"] for r in rows] == [1, 2])
        check("S5 số liệu dòng 2", rows[1]["cv"] == 0.6361 and rows[1]["cv_sd"] == 0.0081 and rows[1]["q"] == 0.5233
              and rows[1]["r"] == 0.8124 and rows[1]["public"] == 0.67286 and rows[1]["sha"] == "abcdef012345")
        check("S5 Public trống -> None", rows[0]["public"] is None)
        check("S5 ghi chú giữ dấu |", rows[1]["exp"] == "exp_b")

        # S6: read_submission từ chối file sai
        good, bad_h, bad_neg, bad_dup = (Path(td) / n for n in ("g.csv", "h.csv", "n.csv", "d.csv"))
        good.write_text("id,priority\n1,2.5\n2,0\n", encoding="utf-8")
        bad_h.write_text("id,score\n1,2\n", encoding="utf-8")
        bad_neg.write_text("id,priority\n1,-1\n", encoding="utf-8")
        bad_dup.write_text("id,priority\n1,1\n1,2\n", encoding="utf-8")
        check("S6 file hợp lệ", read_submission(str(good)) == {"1": 2.5, "2": 0.0})
        for nm, p in (("header", bad_h), ("âm", bad_neg), ("id trùng", bad_dup)):
            try:
                read_submission(str(p))
                check(f"S6 từ chối {nm}", False)
            except ValueError:
                check(f"S6 từ chối {nm}", True)

        # S7: tỉ lệ bài đáng đọc, bỏ iclp
        tr = Path(td) / "train.csv"
        tr.write_text('id,title,venue,year,authors,doi,Label\n0,"t, x",iclp,2025,a,d,1\n1,t,kr,2025,a,d,1\n2,t,kr,2025,a,d,3\n3,t,kr,2025,a,d,5\n4,t,kr,2025,a,d,1\n', encoding="utf-8")
        check("S7 worthwhile_share bỏ iclp (2/4)", close(worthwhile_share(tr) or -1, 0.5))
    print("ALL PASS" if ok else "SELFTEST FAILED")
    return 0 if ok else 1


# ----------------------------------------------------------------------------- main

def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("log", help="phân tích submissions/LOG.md")
    p.add_argument("--log", default="submissions/LOG.md")
    p.add_argument("--root", default=None, help="thư mục gốc để tìm file ghi trong LOG (mặc định: cha của thư mục chứa LOG)")
    p.add_argument("--train", default="data/raw/train.csv", help="tùy chọn, để ước lượng số bài đáng đọc trong Public")
    p.add_argument("--noise", type=float, default=NOISE_DEFAULT)
    p.set_defaults(fn=cmd_log)

    p = sp.add_parser("compare", help="so sánh hai file submission")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--show", type=int, default=30, help="số id thêm/bỏ in ra")
    p.set_defaults(fn=cmd_compare)

    p = sp.add_parser("matrix", help="ma trận so sánh nhiều file (hỗ trợ glob)")
    p.add_argument("files", nargs="+")
    p.set_defaults(fn=cmd_matrix)

    p = sp.add_parser("inspect", help="thống kê một hoặc nhiều file")
    p.add_argument("files", nargs="+")
    p.add_argument("--log", default="submissions/LOG.md")
    p.set_defaults(fn=cmd_inspect)

    p = sp.add_parser("selftest", help="kiểm thử nội bộ")
    p.set_defaults(fn=cmd_selftest)

    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
