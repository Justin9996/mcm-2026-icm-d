# collect_gsw_transactions.py
# -*- coding: utf-8 -*-
"""
Collect Warriors-related player transactions / movements.

Primary source (recommended): NBA official static JSON
- https://stats.nba.com/js/data/playermovement/NBA_Player_Movement.json

Secondary source (best-effort): ProSportsTransactions HTML table (may 403)
- https://www.prosportstransactions.com/basketball/Search/SearchResults.php?...&Team=GSW...

Outputs:
- nba_player_movement_all.csv
- nba_player_movement_gsw.csv
- prosportstransactions_gsw.csv (optional; only if accessible)
- sources.json (data provenance)
"""

from __future__ import annotations
import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


NBA_PLAYER_MOVEMENT_JSON = "https://stats.nba.com/js/data/playermovement/NBA_Player_Movement.json"
DEFAULT_GSW_TEAM_ID = 1610612744  # Golden State Warriors


USER_AGENTS = [
    # Keep a small rotating pool
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_6) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
]

BASE_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
    "Connection": "keep-alive",
}


@dataclass
class SourceLog:
    source_url: str
    fetched_at_utc: str
    status: str
    http_status: Optional[int] = None
    error: Optional[str] = None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_session(timeout: int = 30) -> requests.Session:
    """
    Robust requests session with retry/backoff.
    Uses urllib3 Retry's modern parameter names (allowed_methods).
    """
    s = requests.Session()
    retries = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=0.8,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "HEAD"]),
        raise_on_status=False,
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=10, pool_maxsize=10)
    s.mount("https://", adapter)
    s.mount("http://", adapter)

    # default headers (UA will be set per-request)
    s.headers.update(BASE_HEADERS)
    s.timeout = timeout  # type: ignore[attr-defined]
    return s


def http_get(session: requests.Session, url: str, timeout: int) -> Tuple[Optional[bytes], SourceLog]:
    headers = dict(session.headers)
    headers["User-Agent"] = random.choice(USER_AGENTS)

    try:
        resp = session.get(url, headers=headers, timeout=timeout)
        status = resp.status_code
        if 200 <= status < 300:
            return resp.content, SourceLog(
                source_url=url,
                fetched_at_utc=utc_now_iso(),
                status="ok",
                http_status=status,
                error=None,
            )
        return None, SourceLog(
            source_url=url,
            fetched_at_utc=utc_now_iso(),
            status="failed",
            http_status=status,
            error=f"HTTP {status}",
        )
    except Exception as e:
        return None, SourceLog(
            source_url=url,
            fetched_at_utc=utc_now_iso(),
            status="failed",
            http_status=None,
            error=repr(e),
        )


def parse_nba_player_movement_json(content: bytes) -> pd.DataFrame:
    data = json.loads(content.decode("utf-8", errors="replace"))
    rows = data.get("NBA_Player_Movement", {}).get("rows", [])
    if not isinstance(rows, list):
        rows = []
    df = pd.DataFrame(rows)

    # Normalize types & dates
    if "TRANSACTION_DATE" in df.columns:
        df["TRANSACTION_DATE"] = pd.to_datetime(df["TRANSACTION_DATE"], errors="coerce").dt.date
    for col in ["TEAM_ID", "PLAYER_ID", "Additional_Sort"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def filter_by_team_and_date(
    df: pd.DataFrame,
    team_id: Optional[int],
    start_date: Optional[str],
    end_date: Optional[str],
) -> pd.DataFrame:
    out = df.copy()

    if team_id is not None and "TEAM_ID" in out.columns:
        out = out[out["TEAM_ID"].fillna(-1).astype(int) == int(team_id)]

    # start_date/end_date accept YYYY-MM-DD
    if start_date:
        sd = pd.to_datetime(start_date, errors="coerce").date()
        if "TRANSACTION_DATE" in out.columns:
            out = out[out["TRANSACTION_DATE"].notna() & (out["TRANSACTION_DATE"] >= sd)]
    if end_date:
        ed = pd.to_datetime(end_date, errors="coerce").date()
        if "TRANSACTION_DATE" in out.columns:
            out = out[out["TRANSACTION_DATE"].notna() & (out["TRANSACTION_DATE"] <= ed)]

    return out.reset_index(drop=True)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def collect_prosportstransactions_gsw(
    session: requests.Session,
    outdir: Path,
    begin: str,
    end: str,
    timeout: int,
) -> Tuple[Optional[pd.DataFrame], SourceLog]:
    """
    Best-effort scrape of ProSportsTransactions search results.
    This site may return 403 (Cloudflare). If so, we just skip.
    """
    url = (
        "https://www.prosportstransactions.com/basketball/Search/SearchResults.php"
        f"?Player=&Team=GSW&BeginDate={begin}&EndDate={end}&PlayerMovementChkBx=yes"
    )

    content, slog = http_get(session, url, timeout=timeout)
    if content is None:
        return None, slog

    # Try parse tables via pandas (robust for HTML tables)
    try:
        # Use lxml if installed; pandas will auto-detect
        tables = pd.read_html(content)
        if not tables:
            return None, SourceLog(**{**asdict(slog), "status": "failed", "error": "No HTML tables found"})
        # Choose the most relevant table: has "Date" column, else largest
        best = None
        for t in tables:
            cols = [str(c).strip().lower() for c in t.columns]
            if any("date" == c or "date" in c for c in cols):
                best = t
                break
        if best is None:
            best = max(tables, key=lambda x: x.shape[0] * max(1, x.shape[1]))

        best = best.copy()
        best.columns = [str(c).strip() for c in best.columns]
        write_csv(best, outdir / "prosportstransactions_gsw.csv")
        return best, slog
    except Exception as e:
        return None, SourceLog(**{**asdict(slog), "status": "failed", "error": f"HTML parse error: {repr(e)}"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=str, default="out_transactions", help="Output directory")
    ap.add_argument("--years", type=int, default=3, help="How many years back (approx) to keep")
    ap.add_argument("--team_id", type=int, default=DEFAULT_GSW_TEAM_ID, help="NBA Team ID (GSW=1610612744)")
    ap.add_argument("--start", type=str, default="", help="Start date YYYY-MM-DD (optional)")
    ap.add_argument("--end", type=str, default="", help="End date YYYY-MM-DD (optional)")
    ap.add_argument("--timeout", type=int, default=45, help="HTTP timeout seconds")
    ap.add_argument("--try_prosports", action="store_true", help="Try ProSportsTransactions (may 403)")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Default date range: last N years up to today (UTC)
    today = datetime.now(timezone.utc).date()
    default_start = today - timedelta(days=int(args.years * 365.25))
    start_date = args.start.strip() or default_start.isoformat()
    end_date = args.end.strip() or today.isoformat()

    session = make_session(timeout=args.timeout)
    sources: Dict[str, Any] = {}

    # 1) NBA official JSON
    content, slog = http_get(session, NBA_PLAYER_MOVEMENT_JSON, timeout=args.timeout)
    sources["nba_player_movement_json"] = asdict(slog)

    if content is None:
        # Hard fail: this is our primary source
        (outdir / "sources.json").write_text(json.dumps(sources, indent=2, ensure_ascii=False), encoding="utf-8")
        print("ERROR: Failed to fetch NBA player movement JSON. See sources.json")
        sys.exit(1)

    df_all = parse_nba_player_movement_json(content)
    df_all = filter_by_team_and_date(df_all, team_id=None, start_date=start_date, end_date=end_date)
    write_csv(df_all, outdir / "nba_player_movement_all.csv")

    df_gsw = filter_by_team_and_date(df_all, team_id=args.team_id, start_date=start_date, end_date=end_date)
    write_csv(df_gsw, outdir / "nba_player_movement_gsw.csv")

    print(f"NBA player movement rows (all): {len(df_all)}")
    print(f"NBA player movement rows (team_id={args.team_id}): {len(df_gsw)}")

    # 2) ProSportsTransactions (optional)
    if args.try_prosports:
        begin_mmddyyyy = datetime.fromisoformat(start_date).strftime("%m/%d/%Y")
        end_mmddyyyy = datetime.fromisoformat(end_date).strftime("%m/%d/%Y")
        df_pst, slog2 = collect_prosportstransactions_gsw(
            session=session,
            outdir=outdir,
            begin=begin_mmddyyyy,
            end=end_mmddyyyy,
            timeout=args.timeout,
        )
        sources["prosportstransactions_gsw"] = asdict(slog2)
        if df_pst is None:
            print("ProSportsTransactions: skipped/failed (often 403). See sources.json")
        else:
            print(f"ProSportsTransactions rows: {len(df_pst)}")

    # provenance
    (outdir / "sources.json").write_text(json.dumps(sources, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nDone. Outputs:")
    for p in sorted(outdir.glob("*.csv")):
        print(" -", p.name)
    print(" - sources.json")


if __name__ == "__main__":
    main()
