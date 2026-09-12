# collect_gsw_q2_acquisition_data.py
# Robust scraper for ICM 2026 Problem D (Q2) acquisition/roster-building datasets (Warriors).
# - Works without API keys
# - Has fallback HTML table parsing (bs4) if pandas.read_html can't parse
# - Saves debug HTML when no tables found
# - RealGM 403 -> auto fallback to Fanspo/Spotrac/ProSportsTransactions

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

try:
    from bs4 import BeautifulSoup, Comment  # type: ignore
except Exception:
    BeautifulSoup = None  # type: ignore
    Comment = None  # type: ignore

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/121.0.0.0 Safari/537.36"
)

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def save_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")

def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            " ".join([str(x).strip() for x in col if str(x).strip()])
            for col in df.columns.values
        ]
    df.columns = [str(c).strip() for c in df.columns]
    return df

def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": DEFAULT_UA,
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Connection": "keep-alive",
        "DNT": "1",
        "Upgrade-Insecure-Requests": "1",
    })
    return s

@dataclass
class SourceRecord:
    source_url: str
    fetched_at_utc: str
    status: str
    http_status: Optional[int] = None
    error: Optional[str] = None
    note: Optional[str] = None

def fetch_text(
    session: requests.Session,
    url: str,
    timeout: int = 30,
    proxy: Optional[str] = None,
    max_retry: int = 6,
    sleep_base: float = 1.2,
) -> Tuple[Optional[str], SourceRecord]:
    proxies = {"http": proxy, "https": proxy} if proxy else None
    last_err = None
    last_status = None
    for k in range(max_retry):
        try:
            r = session.get(url, timeout=timeout, proxies=proxies)
            last_status = r.status_code
            if r.status_code in (429, 503, 520, 521, 522, 524):
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.text, SourceRecord(url, now_iso(), "ok", r.status_code, None)
        except Exception as e:
            last_err = str(e)
            delay = min(sleep_base * (2 ** k) + random.random(), 18.0)
            time.sleep(delay)
    return None, SourceRecord(url, now_iso(), "failed", last_status, last_err)

# ---------- Fallback table parsing ----------
def bs4_tables_to_dfs(html: str) -> List[pd.DataFrame]:
    if BeautifulSoup is None:
        return []
    soup = BeautifulSoup(html, "html.parser")
    dfs: List[pd.DataFrame] = []
    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            if cells:
                rows.append(cells)
        if len(rows) >= 2:
            ncols = max(len(r) for r in rows)
            header = rows[0] + [f"col{i}" for i in range(len(rows[0]), ncols)]
            data = [r + [""] * (ncols - len(r)) for r in rows[1:]]
            df = pd.DataFrame(data, columns=header[:ncols])
            dfs.append(normalize_cols(df))
    return dfs

def read_tables_robust(html: str) -> List[pd.DataFrame]:
    # 1) pandas.read_html (best when dependencies exist)
    try:
        dfs = [normalize_cols(t) for t in pd.read_html(html)]
        if dfs:
            return dfs
    except Exception:
        pass

    # 2) b-ref sometimes hides tables inside HTML comments
    if BeautifulSoup is not None and Comment is not None:
        try:
            soup = BeautifulSoup(html, "lxml") if "lxml" in str(type(BeautifulSoup)) else BeautifulSoup(html, "html.parser")
            comments = soup.find_all(string=lambda t: isinstance(t, Comment))
            extracted = []
            for c in comments:
                s = str(c)
                if "<table" in s:
                    extracted.extend(bs4_tables_to_dfs(s))
            if extracted:
                return extracted
        except Exception:
            pass

    # 3) pure bs4 fallback on main html
    dfs2 = bs4_tables_to_dfs(html)
    return dfs2

def drop_repeat_header_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if len(df) == 0:
        return df
    # remove repeated header rows like "Rk"
    for col in df.columns[:3]:
        try:
            df = df[df[col].astype(str).str.strip() != str(col).strip()]
        except Exception:
            pass
    return df.reset_index(drop=True)

def looks_blocked(html: str) -> bool:
    h = html.lower()
    bad = [
        "enable javascript", "access denied", "forbidden", "captcha",
        "cloudflare", "verify you are human", "/sorry/index", "blocked"
    ]
    return any(x in h for x in bad)

def save_debug_html(outdir: str, tag: str, html: str) -> None:
    dbg = os.path.join(outdir, "debug_html")
    ensure_dir(dbg)
    path = os.path.join(dbg, f"{tag}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)

# ---------- Site scrapers ----------
def scrape_and_save_all_tables(
    session: requests.Session, outdir: str, url: str, base_name: str,
    timeout: int, proxy: Optional[str], sources: Dict[str, dict]
) -> List[str]:
    html, rec = fetch_text(session, url, timeout=timeout, proxy=proxy)
    outputs = []
    sources[f"{base_name}.source"] = rec.__dict__
    if not html:
        return outputs
    if looks_blocked(html):
        rec.note = "page looks like an anti-bot / blocked response (saved raw html)"
        sources[f"{base_name}.source"] = rec.__dict__
        save_debug_html(outdir, f"{base_name}_blocked", html)
        return outputs

    tables = read_tables_robust(html)
    if not tables:
        rec.note = "no tables parsed (saved raw html); install pandas[html] may help"
        sources[f"{base_name}.source"] = rec.__dict__
        save_debug_html(outdir, f"{base_name}_notables", html)
        return outputs

    for i, t in enumerate(tables, 1):
        df = drop_repeat_header_rows(t)
        df["source_url"] = url
        fname = f"{base_name}_table{i}.csv" if len(tables) > 1 else f"{base_name}.csv"
        save_csv(df, os.path.join(outdir, fname))
        outputs.append(fname)
        sources[fname] = rec.__dict__
    return outputs

def scrape_nbacaptracker_gsw(session, outdir, timeout, proxy, sources):
    url = "https://www.nbacaptracker.com/teams/golden-state-warriors"
    # Save tables; nbacaptracker has cap summary/tax summary tables in html
    scrape_and_save_all_tables(session, outdir, url, "nbacaptracker_gsw", timeout, proxy, sources)

def scrape_spotrac_gsw_cap(session, outdir, timeout, proxy, sources):
    url = "https://www.spotrac.com/nba/golden-state-warriors/cap"
    scrape_and_save_all_tables(session, outdir, url, "spotrac_gsw_cap", timeout, proxy, sources)

def scrape_spotrac_free_agents(session, outdir, year, fa_type, timeout, proxy, sources):
    url = f"https://www.spotrac.com/nba/free-agents/_/year/{year}/type/{fa_type}"
    scrape_and_save_all_tables(session, outdir, url, f"spotrac_free_agents_{year}_{fa_type}", timeout, proxy, sources)

def scrape_bref_advanced(session, outdir, season_end_year, timeout, proxy, sources):
    url = f"https://www.basketball-reference.com/leagues/NBA_{season_end_year}_advanced.html"
    base = f"bref_advanced_{season_end_year-1}-{str(season_end_year)[-2:]}"
    outs = scrape_and_save_all_tables(session, outdir, url, base, timeout, proxy, sources)
    # If multiple tables dumped, keep; if one, rename to friendly name
    # (no rename to avoid Windows file lock issues; use stable base name)

def scrape_bref_contracts_gsw(session, outdir, timeout, proxy, sources):
    url = "https://www.basketball-reference.com/contracts/GSW.html"
    scrape_and_save_all_tables(session, outdir, url, "bref_contracts_gsw", timeout, proxy, sources)

def scrape_future_picks(session, outdir, timeout, proxy, sources):
    # 1) RealGM often 403; try anyway
    realgm_url = "https://basketball.realgm.com/nba/teams/Golden-State-Warriors/9/draft-picks"
    html, rec = fetch_text(session, realgm_url, timeout=timeout, proxy=proxy)
    sources["future_picks_realgm.source"] = rec.__dict__
    if html and not looks_blocked(html):
        tables = read_tables_robust(html)
        if tables:
            for i, t in enumerate(tables, 1):
                df = drop_repeat_header_rows(t)
                df["source_url"] = realgm_url
                fname = f"future_draft_picks_realgm_table{i}.csv" if len(tables) > 1 else "future_draft_picks_realgm.csv"
                save_csv(df, os.path.join(outdir, fname))
                sources[fname] = rec.__dict__
            return
        else:
            save_debug_html(outdir, "future_picks_realgm_notables", html)

    # 2) Fanspo fallback (often accessible)
    fanspo_url = "https://fanspo.com/nba/teams/golden-state-warriors/10/draft-picks"
    scrape_and_save_all_tables(session, outdir, fanspo_url, "future_draft_picks_fanspo", timeout, proxy, sources)

    # 3) Spotrac future draft picks (league-wide; still useful)
    spotrac_future = "https://www.spotrac.com/nba/draft/future"
    scrape_and_save_all_tables(session, outdir, spotrac_future, "future_draft_picks_spotrac_league", timeout, proxy, sources)

    # 4) ProSportsTransactions (team page)
    pst_url = "https://www.prosportstransactions.com/basketball/DraftTrades/Future/Warriors.htm"
    scrape_and_save_all_tables(session, outdir, pst_url, "future_draft_picks_pst_warriors", timeout, proxy, sources)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="out_q2_acquisition")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--proxy", default=None)
    ap.add_argument("--free_agent_year", type=int, default=2026)
    ap.add_argument("--bref_seasons", default="2024,2025,2026")
    ap.add_argument("--only", default="", help="nbacaptracker|spotrac|bref|picks")
    args = ap.parse_args()

    ensure_dir(args.outdir)
    sources: Dict[str, dict] = {}
    session = make_session()

    only = args.only.strip().lower()

    if only in ("", "nbacaptracker"):
        scrape_nbacaptracker_gsw(session, args.outdir, args.timeout, args.proxy, sources)

    if only in ("", "spotrac"):
        scrape_spotrac_gsw_cap(session, args.outdir, args.timeout, args.proxy, sources)
        scrape_spotrac_free_agents(session, args.outdir, args.free_agent_year, "ufa", args.timeout, args.proxy, sources)
        scrape_spotrac_free_agents(session, args.outdir, args.free_agent_year, "rfa", args.timeout, args.proxy, sources)

    if only in ("", "bref"):
        years = [int(x.strip()) for x in args.bref_seasons.split(",") if x.strip()]
        for y in years:
            scrape_bref_advanced(session, args.outdir, y, args.timeout, args.proxy, sources)
        scrape_bref_contracts_gsw(session, args.outdir, args.timeout, args.proxy, sources)

    if only in ("", "picks"):
        scrape_future_picks(session, args.outdir, args.timeout, args.proxy, sources)

    with open(os.path.join(args.outdir, "sources.json"), "w", encoding="utf-8") as f:
        json.dump(sources, f, ensure_ascii=False, indent=2)

    print(f"[OK] outdir = {os.path.abspath(args.outdir)}")
    # quick summary
    csvs = [k for k in sources.keys() if k.lower().endswith(".csv")]
    print(f"[OK] CSV files recorded in sources.json: {len(csvs)}")
    if len(csvs) == 0:
        print("[WARN] 0 CSV produced. Check outdir/debug_html for blocked/notables pages and install pandas[html].")

if __name__ == "__main__":
    main()
