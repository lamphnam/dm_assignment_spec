"""Fetch and cache unified public metadata from OpenAlex (+ Crossref title->DOI & abstract backfill) for all 3,090 papers.

Strictly processes train (2,494) and test (596) through the exact same deterministic pipeline
and saves incremental/resumable JSONL cache to `data/external/openalex_all.jsonl`.

    .venv-gpu\\Scripts\\python.exe -m scripts.fetch_openalex
"""
from __future__ import annotations

import difflib
import html
import json
import random
import re
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.data import ROOT, load_all

CACHE_PATH = ROOT / "data" / "external" / "openalex_all.jsonl"
USER_AGENT = "CO3029-DataMining-Academic/1.0 (mailto:co3029-study@hcmut.edu.vn)"
SELECT_FIELDS = (
    "id,doi,title,publication_year,abstract_inverted_index,referenced_works,"
    "referenced_works_count,cited_by_count,primary_topic,topics,keywords,"
    "concepts,authorships,type,biblio,open_access"
)
DOI_RE = re.compile(r"(10\.\d{4,9}/\S+)", re.IGNORECASE)
TAG_RE = re.compile(r"<[^>]+>")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")

_tl = threading.local()


class RateLimiter:
    """Thread-safe slot-reservation rate limiter (sleeps outside the lock)."""

    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._next_time = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_time)
            self._next_time = slot + self.min_interval
        delay = slot - now
        if delay > 0:
            time.sleep(delay)

    def backoff(self, seconds: float) -> None:
        with self._lock:
            self._next_time = max(self._next_time, time.monotonic() + seconds)


CR_LIMITER = RateLimiter(0.35)   # <= 2.85 req/s (strictly respects Crossref 3/1s)
OA_LIMITER = RateLimiter(0.06)   # OpenAlex singleton GET (0 credits)


def _session() -> requests.Session:
    if not hasattr(_tl, "sess"):
        s = requests.Session()
        s.headers.update({"User-Agent": USER_AGENT})
        _tl.sess = s
    return _tl.sess


def _get_json(url: str, limiter: RateLimiter, params: dict | None = None, max_retries: int = 5, timeout: int = 20) -> tuple[int, dict | None]:
    sess = _session()
    for attempt in range(max_retries):
        limiter.wait()
        try:
            resp = sess.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return 200, resp.json()
            if resp.status_code in (400, 404, 414):
                return resp.status_code, None
            if resp.status_code in (429, 500, 502, 503, 504):
                delay = min(15.0, (1.6 ** attempt) * (1.0 + 0.3 * random.random()))
                limiter.backoff(delay * 0.5)
                time.sleep(delay)
                continue
            return resp.status_code, None
        except Exception:
            if attempt == max_retries - 1:
                return -1, None
            time.sleep(min(8.0, 0.8 * (attempt + 1)))
    return -1, None


def extract_doi(raw_doi: str) -> str | None:
    m = DOI_RE.search(str(raw_doi or "").strip())
    if not m:
        return None
    return m.group(1).rstrip(".,;)>]").lower()


def norm_doi_url(doi_url: str | None) -> str | None:
    if not doi_url:
        return None
    s = str(doi_url).strip().lower()
    for pref in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/"):
        if s.startswith(pref):
            s = s[len(pref):]
    return s.strip()


def short_oa_id(url: str | None) -> str | None:
    if not url:
        return None
    return str(url).rstrip("/").split("/")[-1]


def reconstruct_abstract(inv_idx: dict | None) -> str | None:
    if not inv_idx or not isinstance(inv_idx, dict):
        return None
    pairs: list[tuple[int, str]] = []
    for word, positions in inv_idx.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            pairs.append((int(pos), word))
    if not pairs:
        return None
    pairs.sort(key=lambda t: t[0])
    txt = " ".join(w for _, w in pairs).strip()
    return txt or None


def clean_cr_abstract(raw_abs: str | None) -> str | None:
    if not raw_abs:
        return None
    cleaned = TAG_RE.sub(" ", html.unescape(str(raw_abs)))
    cleaned = " ".join(cleaned.split()).strip()
    return cleaned or None


def parse_page_count_biblio(biblio: dict | None) -> int | None:
    if not biblio or not isinstance(biblio, dict):
        return None
    fp = str(biblio.get("first_page") or "").strip()
    lp = str(biblio.get("last_page") or "").strip()
    if fp.isdigit() and lp.isdigit():
        diff = int(lp) - int(fp) + 1
        if 1 <= diff <= 500:
            return diff
    return None


def parse_page_count_str(page_str: str | None) -> int | None:
    if not page_str:
        return None
    m = re.match(r"^\s*(\d+)\s*[-–]\s*(\d+)\s*$", str(page_str))
    if m:
        diff = int(m.group(2)) - int(m.group(1)) + 1
        if 1 <= diff <= 500:
            return diff
    return None


def norm_title(s: str | None) -> str:
    s = html.unescape(str(s or "")).replace("\xa0", " ").lower()
    s = NON_ALNUM_RE.sub(" ", s)
    return " ".join(s.split())


def author_lastnames_from_row(authors: list[str]) -> set[str]:
    out = set()
    for a in authors:
        parts = NON_ALNUM_RE.sub(" ", str(a).lower()).split()
        if parts:
            out.add(parts[-1])
    return out


def author_lastnames_from_cr(item: dict) -> set[str]:
    out = set()
    for au in item.get("author") or []:
        fam = str(au.get("family") or "").strip().lower()
        parts = NON_ALNUM_RE.sub(" ", fam).split()
        if parts:
            out.add(parts[-1])
    return out


def extract_cr_year(item: dict) -> int | None:
    for key in ("published", "published-print", "published-online", "issued", "created"):
        parts = ((item.get(key) or {}).get("date-parts") or [[]])[0]
        if parts and isinstance(parts[0], int):
            return int(parts[0])
    return None


def work_to_record(pid: int, split: str, doi_norm: str | None, work: dict | None, match_method: str) -> dict:
    if not work:
        return {
            "id": pid,
            "split": split,
            "matched": False,
            "match_method": "unmatched",
            "oa_id": None,
            "doi_norm": doi_norm,
            "oa_year": None,
            "abstract": None,
            "abstract_source": None,
            "referenced_works": [],
            "referenced_works_count": 0,
            "cited_by_count": 0,
            "type": None,
            "page_count": None,
            "is_oa": None,
            "primary_topic": None,
            "topics": [],
            "keywords": [],
            "concepts": [],
            "author_ids": [],
            "institution_ids": [],
        }

    abs_txt = reconstruct_abstract(work.get("abstract_inverted_index"))
    refs = [r for r in (short_oa_id(u) for u in (work.get("referenced_works") or [])) if r]

    pt = work.get("primary_topic")
    pt_out = None
    if isinstance(pt, dict) and pt.get("display_name"):
        pt_out = {
            "name": pt.get("display_name"),
            "score": float(pt.get("score") or 0.0),
            "subfield": (pt.get("subfield") or {}).get("display_name"),
            "field": (pt.get("field") or {}).get("display_name"),
            "domain": (pt.get("domain") or {}).get("display_name"),
        }

    topics_out = [
        [t.get("display_name"), float(t.get("score") or 0.0)]
        for t in (work.get("topics") or [])
        if t.get("display_name")
    ]
    kw_out = [
        str(k.get("display_name"))
        for k in (work.get("keywords") or [])
        if k.get("display_name")
    ]
    concepts_out = [
        [c.get("display_name"), float(c.get("score") or 0.0)]
        for c in (work.get("concepts") or [])
        if c.get("display_name")
    ]

    auth_ids: list[str] = []
    inst_ids: list[str] = []
    for au in work.get("authorships") or []:
        aid = short_oa_id((au.get("author") or {}).get("id"))
        if aid:
            auth_ids.append(aid)
        for inst in au.get("institutions") or []:
            iid = short_oa_id(inst.get("id"))
            if iid and iid not in inst_ids:
                inst_ids.append(iid)

    oa_doi = norm_doi_url(work.get("doi"))
    return {
        "id": pid,
        "split": split,
        "matched": True,
        "match_method": match_method,
        "oa_id": short_oa_id(work.get("id")),
        "doi_norm": doi_norm or oa_doi,
        "oa_year": work.get("publication_year"),
        "abstract": abs_txt,
        "abstract_source": "openalex" if abs_txt else None,
        "referenced_works": refs,
        "referenced_works_count": int(work.get("referenced_works_count") or len(refs)),
        "cited_by_count": int(work.get("cited_by_count") or 0),
        "type": work.get("type"),
        "page_count": parse_page_count_biblio(work.get("biblio")),
        "is_oa": (work.get("open_access") or {}).get("is_oa"),
        "primary_topic": pt_out,
        "topics": topics_out,
        "keywords": kw_out,
        "concepts": concepts_out,
        "author_ids": auth_ids,
        "institution_ids": inst_ids,
    }


def cr_item_to_record(pid: int, split: str, doi_norm: str, item: dict) -> dict:
    abs_txt = clean_cr_abstract(item.get("abstract"))
    refs = []
    for ref in item.get("reference") or []:
        rdoi = norm_doi_url(ref.get("DOI"))
        if rdoi:
            refs.append(f"cr:{rdoi}")
    cr_auths = []
    for au in item.get("author") or []:
        fam = str(au.get("family") or "").strip()
        giv = str(au.get("given") or "").strip()
        if fam:
            cr_auths.append(f"cr:{fam.lower()}_{(giv[:1] or '').lower()}")
    return {
        "id": pid,
        "split": split,
        "matched": True,
        "match_method": "crossref_only",
        "oa_id": None,
        "doi_norm": doi_norm,
        "oa_year": extract_cr_year(item),
        "abstract": abs_txt,
        "abstract_source": "crossref" if abs_txt else None,
        "referenced_works": refs,
        "referenced_works_count": len(item.get("reference") or []),
        "cited_by_count": int(item.get("is-referenced-by-count") or 0),
        "type": item.get("type"),
        "page_count": parse_page_count_str(item.get("page")),
        "is_oa": None,
        "primary_topic": None,
        "topics": [],
        "keywords": [],
        "concepts": [],
        "author_ids": cr_auths,
        "institution_ids": [],
    }


def fetch_doi_batch(dois: list[str]) -> dict[str, dict]:
    if not dois:
        return {}
    flt = "|".join(dois)
    status, data = _get_json(
        "https://api.openalex.org/works",
        OA_LIMITER,
        params={"filter": f"doi:{flt}", "per-page": "50", "select": SELECT_FIELDS},
    )
    if status in (400, 414) and len(dois) > 1:
        mid = len(dois) // 2
        out = fetch_doi_batch(dois[:mid])
        out.update(fetch_doi_batch(dois[mid:]))
        return out
    if status != 200 or not data or not data.get("results"):
        return {}
    out: dict[str, dict] = {}
    for w in data["results"]:
        nd = norm_doi_url(w.get("doi"))
        if nd:
            out[nd] = w
    return out


def fetch_oa_singleton_by_doi(doi_norm: str) -> dict | None:
    enc_doi = urllib.parse.quote(doi_norm, safe="/")
    url = f"https://api.openalex.org/works/https://doi.org/{enc_doi}"
    status, data = _get_json(url, OA_LIMITER, params={"select": SELECT_FIELDS})
    if status == 200 and isinstance(data, dict) and data.get("id"):
        return data
    return None


def resolve_via_crossref_and_oa(row: pd.Series) -> dict:
    pid = int(row["id"])
    split = str(row["split"])
    raw_doi_norm = row["doi_norm"] if isinstance(row["doi_norm"], str) and row["doi_norm"] else None
    title = str(row["title"])
    year = int(row["year"])
    t_norm = norm_title(title)

    # If the row already has a DOI (e.g. from Pass 1 leftover), try OpenAlex singleton first
    if raw_doi_norm:
        w = fetch_oa_singleton_by_doi(raw_doi_norm)
        if w is not None:
            return work_to_record(pid, split, raw_doi_norm, w, "doi_singleton")

    if not t_norm:
        return work_to_record(pid, split, raw_doi_norm, None, "unmatched")

    status, data = _get_json(
        "https://api.crossref.org/works",
        CR_LIMITER,
        params={
            "query.title": title[:250],
            "rows": "3",
            "select": "DOI,title,published,published-print,published-online,issued,created,author,abstract,reference,page,type,is-referenced-by-count",
        },
    )
    if status != 200 or not data:
        return work_to_record(pid, split, raw_doi_norm, None, "unmatched")

    items = (data.get("message") or {}).get("items") or []
    toks1 = set(t_norm.split())
    row_auths = author_lastnames_from_row(row["authors"])

    best_score = -1.0
    best_item = None
    best_doi = None
    for it in items:
        cr_titles = it.get("title") or []
        if not cr_titles:
            continue
        w_title = norm_title(cr_titles[0])
        if not w_title:
            continue
        seq_ratio = difflib.SequenceMatcher(None, t_norm, w_title).ratio()
        toks2 = set(w_title.split())
        tok_jacc = len(toks1 & toks2) / max(1, len(toks1 | toks2))
        pub_year = extract_cr_year(it)
        yr_ok = (pub_year is not None) and (abs(pub_year - year) <= 2)
        shared_auth = bool(row_auths & author_lastnames_from_cr(it))
        accepted = (seq_ratio >= 0.88) or (seq_ratio >= 0.80 and yr_ok and (tok_jacc >= 0.75 or shared_auth))
        doi_it = norm_doi_url(it.get("DOI"))
        if accepted and doi_it:
            rank_score = seq_ratio + (0.05 if yr_ok else 0.0) + (0.05 if shared_auth else 0.0)
            if rank_score > best_score:
                best_score = rank_score
                best_item = it
                best_doi = doi_it

    if best_item is None or best_doi is None:
        return work_to_record(pid, split, raw_doi_norm, None, "unmatched")

    # Fetch OpenAlex full record via 0-credit singleton GET
    w = fetch_oa_singleton_by_doi(best_doi)
    if w is not None:
        rec = work_to_record(pid, split, best_doi, w, "crossref_oa")
        if not rec["abstract"]:
            cr_abs = clean_cr_abstract(best_item.get("abstract"))
            if cr_abs:
                rec["abstract"] = cr_abs
                rec["abstract_source"] = "crossref"
        return rec

    return cr_item_to_record(pid, split, best_doi, best_item)


def crossref_abstract(doi_norm: str) -> str | None:
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi_norm, safe='/')}"
    status, data = _get_json(url, CR_LIMITER, max_retries=3, timeout=15)
    if status != 200 or not data:
        return None
    msg = data.get("message") or {}
    return clean_cr_abstract(msg.get("abstract"))


def load_cache(path: Path) -> dict[int, dict]:
    cache: dict[int, dict] = {}
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    cache[int(rec["id"])] = rec
    return cache


def write_cache_sorted(path: Path, cache: dict[int, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for pid in sorted(cache):
            fh.write(json.dumps(cache[pid], ensure_ascii=False) + "\n")
    tmp.replace(path)


def print_coverage(df_all: pd.DataFrame, cache: dict[int, dict]) -> None:
    rows = []
    for _, r in df_all.iterrows():
        rec = cache[int(r["id"])]
        rows.append({
            "id": int(r["id"]),
            "split": r["split"],
            "venue": r["venue"],
            "matched": bool(rec["matched"]),
            "has_oa_id": bool(rec.get("oa_id")),
            "has_abs": bool(rec.get("abstract")),
            "has_refs": len(rec.get("referenced_works") or []) > 0,
            "n_refs": len(rec.get("referenced_works") or []),
            "has_topics": len(rec.get("topics") or []) > 0,
            "has_authors": len(rec.get("author_ids") or []) > 0,
        })
    cov = pd.DataFrame(rows)

    def summarize(sub: pd.DataFrame) -> dict:
        return {
            "n": len(sub),
            "matched%": sub["matched"].mean() * 100.0,
            "oa_id%": sub["has_oa_id"].mean() * 100.0,
            "abs%": sub["has_abs"].mean() * 100.0,
            "refs%": sub["has_refs"].mean() * 100.0,
            "med_refs": float(np.median(sub.loc[sub["matched"], "n_refs"])) if sub["matched"].any() else 0.0,
            "topics%": sub["has_topics"].mean() * 100.0,
            "authors%": sub["has_authors"].mean() * 100.0,
        }

    print("\n=== UNIFIED OPENALEX/CROSSREF COVERAGE BY SPLIT ===")
    sp_tbl = pd.DataFrame({s: summarize(g) for s, g in cov.groupby("split")}).T
    sp_tbl.loc["train_no_iclp"] = summarize(cov[(cov["split"] == "train") & (cov["venue"] != "iclp")])
    print(sp_tbl.round(2).to_string())

    print("\n=== COVERAGE BY SPLIT x VENUE ===")
    vx = pd.DataFrame({f"{s}:{v}": summarize(g) for (s, v), g in cov.groupby(["split", "venue"])}).T
    print(vx.round(2).to_string())


def main() -> int:
    tr, te = load_all(check=True)
    tr_part = tr[["id", "title", "venue", "year", "authors", "doi"]].assign(split="train")
    te_part = te[["id", "title", "venue", "year", "authors", "doi"]].assign(split="test")
    df_all = pd.concat([tr_part, te_part], ignore_index=True)
    df_all["doi_norm"] = df_all["doi"].map(extract_doi)
    assert len(df_all) == 3090 and df_all["id"].is_unique

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache = load_cache(CACHE_PATH)
    already_ok = sum(1 for r in cache.values() if r.get("matched"))
    print(f"Loaded {len(cache)} cached records ({already_ok} matched) from {CACHE_PATH}", flush=True)

    # Pass 1: Batch DOI lookup (only for DOI rows not yet cached/matched)
    split_map = dict(zip(df_all["id"].astype(int), df_all["split"]))
    for pid, rec in cache.items():
        if pid in split_map:
            rec["split"] = split_map[pid]
    need_doi_rows = df_all[
        df_all["doi_norm"].map(lambda d: isinstance(d, str) and len(d) > 0)
        & (~df_all["id"].map(lambda i: bool((cache.get(int(i)) or {}).get("matched"))))
    ]
    unique_dois = sorted(set(need_doi_rows["doi_norm"].tolist()))
    print(f"Pass 1 (DOI batch): {len(need_doi_rows)} rows ({len(unique_dois)} unique DOIs) pending", flush=True)
    if unique_dois:
        doi_works: dict[str, dict] = {}
        t0 = time.time()
        for i in range(0, len(unique_dois), 40):
            batch = unique_dois[i : i + 40]
            doi_works.update(fetch_doi_batch(batch))
        p1_matched = 0
        for _, r in need_doi_rows.iterrows():
            w = doi_works.get(r["doi_norm"])
            if w is not None:
                cache[int(r["id"])] = work_to_record(int(r["id"]), r["split"], r["doi_norm"], w, "doi")
                p1_matched += 1
        if p1_matched:
            write_cache_sorted(CACHE_PATH, cache)
        print(f"Pass 1 complete: matched {p1_matched}/{len(need_doi_rows)} DOI rows in {time.time() - t0:.1f}s.", flush=True)

    # Pass 2: Crossref Title->DOI + OpenAlex 0-credit singleton GET for missing/unmatched rows
    need_p2 = df_all[~df_all["id"].map(lambda i: bool((cache.get(int(i)) or {}).get("matched")))]
    print(f"Pass 2 (Crossref title->DOI + OpenAlex singleton): {len(need_p2)} rows pending", flush=True)
    if len(need_p2) > 0:
        t1 = time.time()
        done_cnt = 0
        matched_cnt = 0
        oa_cnt = 0
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = {ex.submit(resolve_via_crossref_and_oa, r): int(r["id"]) for _, r in need_p2.iterrows()}
            for fut in as_completed(futs):
                pid = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    print(f"  [WARN] Pass 2 error id={pid}: {exc!r}", flush=True)
                    rec = work_to_record(pid, split_map[pid], None, None, "unmatched")
                if rec["matched"]:
                    matched_cnt += 1
                if rec.get("oa_id"):
                    oa_cnt += 1
                cache[pid] = rec
                done_cnt += 1
                if done_cnt % 100 == 0 or done_cnt == len(need_p2):
                    write_cache_sorted(CACHE_PATH, cache)
                    print(
                        f"  Pass 2: {done_cnt}/{len(need_p2)} (matched {matched_cnt}, oa_id {oa_cnt}) {time.time() - t1:.1f}s",
                        flush=True,
                    )

    # Pass 3: Crossref abstract backfill for matched rows with doi_norm still missing abstract
    need_cr = [
        (int(r["id"]), cache[int(r["id"])]["doi_norm"])
        for _, r in df_all.iterrows()
        if cache.get(int(r["id"]), {}).get("matched")
        and isinstance(cache[int(r["id"])].get("doi_norm"), str)
        and cache[int(r["id"])].get("doi_norm")
        and not cache[int(r["id"])].get("abstract")
        and cache[int(r["id"])].get("match_method") not in ("crossref_only",)
    ]
    print(f"Pass 3 (Crossref abstract backfill): {len(need_cr)} rows pending", flush=True)
    if need_cr:
        t2 = time.time()
        done_cr = 0
        filled_cr = 0
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = {ex.submit(crossref_abstract, dn): pid for pid, dn in need_cr}
            for fut in as_completed(futs):
                pid = futs[fut]
                txt = None
                try:
                    txt = fut.result()
                except Exception:
                    txt = None
                if txt:
                    cache[pid]["abstract"] = txt
                    cache[pid]["abstract_source"] = "crossref"
                    filled_cr += 1
                done_cr += 1
                if done_cr % 100 == 0 or done_cr == len(need_cr):
                    write_cache_sorted(CACHE_PATH, cache)
                    print(f"  Pass 3: {done_cr}/{len(need_cr)} (filled {filled_cr}) {time.time() - t2:.1f}s", flush=True)

    write_cache_sorted(CACHE_PATH, cache)
    assert len(cache) == 3090
    print_coverage(df_all, cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
