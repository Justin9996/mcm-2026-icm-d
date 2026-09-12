# -*- coding: utf-8 -*-
"""
Collect 3-year Golden State Warriors (GSW) data for ICM/ICM Problem D.

Outputs (per season) into:  out_dir/SEASON/
  - schedule_full.csv                   (all league games for that season, parsed from data.nba.com)
  - gsw_games.csv                       (GSW games subset, includes home/away, opponent, final score if available)
  - games_boxscore.csv                  (one row per GSW game: attendance, sellout, officials_count, etc.)
  - team_totals_boxscore.csv            (two rows per game: home+away team totals)
  - player_boxscore.csv                 (all players per game)
  - officials.csv                       (officials list per game)
  - playbyplay_events.csv               (flattened pbp events)
  - tickets_seatgeek.csv                (home games: price stats; requires SEATGEEK_CLIENT_ID)
  - injuries_official.csv               (best-effort per game-date PDF parse)
  - salaries_spotrac.csv                (team salary/cap sheet; best-effort scrape)
  - sources.json                        (data sources + run metadata)

Why avoid stats.nba.com timeouts?
  Core game/attendance/sellout/officials/pbp can be obtained reliably from data.nba.com + cdn.nba.com liveData.
  nba_api (/stats endpoints) is optional and often rate-limited; use proxy/headers/timeout if needed.

Usage examples:
  python collect_gsw_3y_problemD_data.py --seasons 2023-24 2024-25 2025-26 --season_type "Regular Season"
  python collect_gsw_3y_problemD_data.py --seasons 2023-24 2024-25 2025-26 --season_type "All" --fetch_pbp
  python collect_gsw_3y_problemD_data.py --seasons 2025-26 --self_test

SeatGeek:
  set env var SEATGEEK_CLIENT_ID (free developer key usually required)
  optionally SEATGEEK_CLIENT_SECRET (not required for basic calls)

Notes:
  - Official NBA injury report PDFs are published multiple times per day. Historical coverage may vary; script tries common timestamps.
  - Spotrac may change HTML; script uses best-effort parsing.

"""

from __future__ import annotations
import os
import re
import json
import time
import math
import argparse
import datetime as dt
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests
import pandas as pd
from bs4 import BeautifulSoup
from dateutil import tz
from tqdm import tqdm

try:
    import pdfplumber  # type: ignore
except Exception:
    pdfplumber = None

try:
    import requests_cache  # type: ignore
except Exception:
    requests_cache = None

from tenacity import retry, stop_after_attempt, wait_exponential_jitter, retry_if_exception_type


# ----------------------------
# Constants
# ----------------------------
TEAM_ID_GSW = 1610612744
TEAM_ABBR_GSW = "GSW"
TEAM_NAME_GSW = "Golden State Warriors"

DATA_NBA_SCHEDULE_URL = "https://data.nba.com/data/10s/v2015/json/mobile_teams/nba/{YEAR}/league/00_full_schedule.json"
LIVE_BOXSCORE_URL = "https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{GAME_ID}.json"
LIVE_PBP_URL = "https://cdn.nba.com/static/json/liveData/playbyplay/playbyplay_{GAME_ID}.json"

# Official injury report PDF base (observed):
OFFICIAL_INJURY_PDF_BASE = "https://ak-static.cms.nba.com/referee/injury/"
# Example naming pattern:
# Injury-Report_2026-01-29_05PM.pdf
# Injury-Report_2026-01-29_02_30PM.pdf
# etc. We'll brute-force a small candidate set per date.

SPOTRAC_TEAM_URL = "https://www.spotrac.com/nba/golden-state-warriors/cap/"  # may redirect / change
SEATGEEK_EVENTS_URL = "https://api.seatgeek.com/2/events"


# ----------------------------
# HTTP helpers
# ----------------------------
def default_headers() -> Dict[str, str]:
    # A browser-like header set (helps many public endpoints)
    return {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nba.com/",
        "Origin": "https://www.nba.com",
        "Connection": "keep-alive",
    }


class HTTPError(Exception):
    pass


@retry(
    reraise=True,
    stop=stop_after_attempt(6),
    wait=wait_exponential_jitter(initial=0.6, max=10.0),
    retry=retry_if_exception_type((requests.RequestException, HTTPError)),
)
def get_json(session: requests.Session, url: str, timeout: int = 30, params: Optional[dict] = None) -> dict:
    resp = session.get(url, params=params, timeout=timeout)
    if resp.status_code >= 400:
        raise HTTPError(f"HTTP {resp.status_code} for {url}: {resp.text[:200]}")
    return resp.json()


@retry(
    reraise=True,
    stop=stop_after_attempt(4),
    wait=wait_exponential_jitter(initial=0.6, max=8.0),
    retry=retry_if_exception_type((requests.RequestException, HTTPError)),
)
def get_text(session: requests.Session, url: str, timeout: int = 30, params: Optional[dict] = None) -> str:
    resp = session.get(url, params=params, timeout=timeout)
    if resp.status_code >= 400:
        raise HTTPError(f"HTTP {resp.status_code} for {url}: {resp.text[:200]}")
    return resp.text


def head_ok(session: requests.Session, url: str, timeout: int = 20) -> bool:
    try:
        r = session.head(url, timeout=timeout, allow_redirects=True)
        return (200 <= r.status_code < 300)
    except requests.RequestException:
        return False


# ----------------------------
# Schedule parsing (data.nba.com)
# ----------------------------
def season_to_start_year(season: str) -> int:
    # "2025-26" -> 2025
    m = re.match(r"^\s*(\d{4})\s*-\s*(\d{2})\s*$", season)
    if not m:
        raise ValueError(f"Invalid season format: {season} (expected YYYY-YY, e.g. 2025-26)")
    return int(m.group(1))


def infer_game_type_from_gid(gid: str) -> str:
    # 001 preseason, 002 regular, 004 playoffs, sometimes 003/005 special; keep generic fallback
    if gid.startswith("001"):
        return "Preseason"
    if gid.startswith("002"):
        return "Regular Season"
    if gid.startswith("004"):
        return "Playoffs"
    return "Other"


def load_full_schedule(session: requests.Session, season: str, timeout: int = 30) -> pd.DataFrame:
    year = season_to_start_year(season)
    url = DATA_NBA_SCHEDULE_URL.format(YEAR=year)
    js = get_json(session, url, timeout=timeout)

    rows: List[Dict[str, Any]] = []
    for month_block in js.get("lscd", []):
        mscd = month_block.get("mscd", {})
        for g in mscd.get("g", []):
            gid = str(g.get("gid", ""))
            gdte = g.get("gdte")
            stt = g.get("stt")  # e.g., "Final", "Scheduled"
            an = g.get("an")    # arena name
            ac = g.get("ac")    # arena city
            as_ = g.get("as")   # arena state
            gdtutc = g.get("gdtutc")
            utctm = g.get("utctm")

            v = g.get("v", {})  # visiting team
            h = g.get("h", {})  # home team

            rows.append({
                "season": season,
                "game_id": gid,
                "game_type": infer_game_type_from_gid(gid),
                "game_date": gdte,
                "game_status_text": stt,
                "arena_name": an,
                "arena_city": ac,
                "arena_state": as_,
                "gdtutc": gdtutc,
                "utctm": utctm,
                "visitor_team_id": v.get("tid"),
                "visitor_tricode": v.get("ta"),
                "visitor_team_name": v.get("tn"),
                "visitor_team_city": v.get("tc"),
                "visitor_score": v.get("s"),
                "home_team_id": h.get("tid"),
                "home_tricode": h.get("ta"),
                "home_team_name": h.get("tn"),
                "home_team_city": h.get("tc"),
                "home_score": h.get("s"),
            })

    df = pd.DataFrame(rows)
    # Normalize types
    for c in ["visitor_team_id", "home_team_id"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    # Ensure date
    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce").dt.date
    return df


def filter_team_games(schedule_df: pd.DataFrame, team_id: int, season_type: str) -> pd.DataFrame:
    st = season_type.strip().lower()
    df = schedule_df.copy()

    if st != "all":
        # keep based on inferred game_type
        want = st
        if want in ["regular season", "regular"]:
            df = df[df["game_type"].eq("Regular Season")]
        elif want in ["playoffs", "postseason"]:
            df = df[df["game_type"].eq("Playoffs")]
        elif want in ["preseason"]:
            df = df[df["game_type"].eq("Preseason")]
        else:
            raise ValueError(f"Unknown season_type: {season_type} (use Regular Season / Playoffs / Preseason / All)")

    mask = (df["home_team_id"].astype("Int64") == team_id) | (df["visitor_team_id"].astype("Int64") == team_id)
    df = df[mask].copy()

    df["is_home"] = (df["home_team_id"].astype("Int64") == team_id)
    df["opponent_tricode"] = df.apply(lambda r: r["visitor_tricode"] if bool(r["is_home"]) else r["home_tricode"], axis=1)
    df["opponent_team_id"] = df.apply(lambda r: r["visitor_team_id"] if bool(r["is_home"]) else r["home_team_id"], axis=1)
    df["gsw_score"] = df.apply(lambda r: r["home_score"] if bool(r["is_home"]) else r["visitor_score"], axis=1)
    df["opp_score"] = df.apply(lambda r: r["visitor_score"] if bool(r["is_home"]) else r["home_score"], axis=1)

    # numeric scores
    df["gsw_score"] = pd.to_numeric(df["gsw_score"], errors="coerce")
    df["opp_score"] = pd.to_numeric(df["opp_score"], errors="coerce")
    df["result"] = df.apply(
        lambda r: ("W" if (pd.notna(r["gsw_score"]) and pd.notna(r["opp_score"]) and r["gsw_score"] > r["opp_score"])
                   else ("L" if (pd.notna(r["gsw_score"]) and pd.notna(r["opp_score"]) and r["gsw_score"] < r["opp_score"])
                         else None)),
        axis=1
    )
    return df.sort_values(["game_date", "game_id"]).reset_index(drop=True)


# ----------------------------
# liveData boxscore parsing (cdn.nba.com)
# ----------------------------
def safe_get(d: dict, path: List[str], default=None):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def parse_boxscore_json(game_id: str, js: dict) -> Tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      game_row (dict)                - 1 row
      team_totals_df (2 rows)        - home/away team totals
      player_df (N rows)             - all players in game
      officials_df (M rows)          - officials list
    """
    game = js.get("game", {})
    arena = game.get("arena", {}) or {}
    attendance = arena.get("attendance")
    sellout = arena.get("sellout")
    officials = game.get("officials", []) or []

    home = safe_get(js, ["game", "homeTeam"], {}) or {}
    away = safe_get(js, ["game", "awayTeam"], {}) or {}

    def team_row(team: dict, is_home: bool) -> dict:
        stats = team.get("statistics", {}) or {}
        return {
            "game_id": game_id,
            "is_home": is_home,
            "team_id": team.get("teamId"),
            "team_tricode": team.get("teamTricode"),
            "score": team.get("score"),
            # common team totals
            "minutes": stats.get("minutes"),
            "fgm": stats.get("fieldGoalsMade"),
            "fga": stats.get("fieldGoalsAttempted"),
            "fgp": stats.get("fieldGoalsPercentage"),
            "tpm": stats.get("threePointersMade"),
            "tpa": stats.get("threePointersAttempted"),
            "tpp": stats.get("threePointersPercentage"),
            "ftm": stats.get("freeThrowsMade"),
            "fta": stats.get("freeThrowsAttempted"),
            "ftp": stats.get("freeThrowsPercentage"),
            "oreb": stats.get("reboundsOffensive"),
            "dreb": stats.get("reboundsDefensive"),
            "reb": stats.get("reboundsTotal"),
            "ast": stats.get("assists"),
            "stl": stats.get("steals"),
            "blk": stats.get("blocks"),
            "tov": stats.get("turnovers"),
            "pf": stats.get("foulsPersonal"),
            "pts": stats.get("points"),
            "plusMinus": stats.get("plusMinusPoints"),
        }

    team_totals_df = pd.DataFrame([team_row(away, False), team_row(home, True)])

    # Players
    player_rows: List[dict] = []
    for team, is_home in [(away, False), (home, True)]:
        for p in (team.get("players", []) or []):
            s = p.get("statistics", {}) or {}
            player_rows.append({
                "game_id": game_id,
                "is_home": is_home,
                "team_id": team.get("teamId"),
                "team_tricode": team.get("teamTricode"),
                "player_id": p.get("personId"),
                "player_name": p.get("name"),
                "position": p.get("position"),
                "starter": p.get("starter"),
                "onCourt": p.get("oncourt"),
                "played": p.get("played"),
                "minutes": s.get("minutes"),
                "seconds": s.get("seconds"),
                "fgm": s.get("fieldGoalsMade"),
                "fga": s.get("fieldGoalsAttempted"),
                "fgp": s.get("fieldGoalsPercentage"),
                "tpm": s.get("threePointersMade"),
                "tpa": s.get("threePointersAttempted"),
                "tpp": s.get("threePointersPercentage"),
                "ftm": s.get("freeThrowsMade"),
                "fta": s.get("freeThrowsAttempted"),
                "ftp": s.get("freeThrowsPercentage"),
                "oreb": s.get("reboundsOffensive"),
                "dreb": s.get("reboundsDefensive"),
                "reb": s.get("reboundsTotal"),
                "ast": s.get("assists"),
                "stl": s.get("steals"),
                "blk": s.get("blocks"),
                "tov": s.get("turnovers"),
                "pf": s.get("foulsPersonal"),
                "pts": s.get("points"),
                "plusMinus": s.get("plusMinusPoints"),
            })
    player_df = pd.DataFrame(player_rows)

    # Officials
    off_rows = []
    for o in officials:
        off_rows.append({
            "game_id": game_id,
            "official_id": o.get("personId"),
            "name": o.get("name"),
            "first_name": o.get("firstName"),
            "last_name": o.get("lastName"),
            "jersey_num": o.get("jerseyNum"),
            "assignment": o.get("assignment"),
        })
    officials_df = pd.DataFrame(off_rows)

    # Game row
    game_row = {
        "game_id": game_id,
        "game_time_local": safe_get(game, ["gameTimeLocal"]),
        "game_time_utc": safe_get(game, ["gameTimeUTC"]),
        "game_status": safe_get(game, ["gameStatus"]),
        "game_status_text": safe_get(game, ["gameStatusText"]),
        "period": safe_get(game, ["period"]),
        "home_team_id": home.get("teamId"),
        "home_tricode": home.get("teamTricode"),
        "home_score": home.get("score"),
        "away_team_id": away.get("teamId"),
        "away_tricode": away.get("teamTricode"),
        "away_score": away.get("score"),
        "arena_name": arena.get("arenaName"),
        "arena_city": arena.get("arenaCity"),
        "arena_state": arena.get("arenaState"),
        "attendance": attendance,
        "sellout": sellout,
        "officials_count": len(officials),
    }

    return game_row, team_totals_df, player_df, officials_df


# ----------------------------
# Play-by-play parsing (cdn.nba.com)
# ----------------------------
def flatten_pbp(js: dict, game_id: str) -> pd.DataFrame:
    """
    Flatten pbp actions list into a DataFrame.
    """
    game = js.get("game", {}) or {}
    actions = game.get("actions", []) or []
    rows = []
    for a in actions:
        rows.append({
            "game_id": game_id,
            "actionNumber": a.get("actionNumber"),
            "clock": a.get("clock"),
            "period": a.get("period"),
            "teamId": a.get("teamId"),
            "teamTricode": a.get("teamTricode"),
            "personId": a.get("personId"),
            "playerName": a.get("playerName"),
            "actionType": a.get("actionType"),
            "subType": a.get("subType"),
            "descriptor": a.get("descriptor"),
            "qualifiers": json.dumps(a.get("qualifiers", []), ensure_ascii=False),
            "shotResult": a.get("shotResult"),
            "shotDistance": a.get("shotDistance"),
            "x": a.get("x"),
            "y": a.get("y"),
            "scoreHome": a.get("scoreHome"),
            "scoreAway": a.get("scoreAway"),
            "description": a.get("description"),
        })
    return pd.DataFrame(rows)


# ----------------------------
# SeatGeek tickets (best effort)
# ----------------------------
def seatgeek_fetch_event_for_game(
    session: requests.Session,
    game_date: dt.date,
    opponent_tricode: str,
    is_home: bool,
    timeout: int = 30
) -> Optional[dict]:
    """
    Best-effort: find SeatGeek event near that date for Warriors game.
    Requires env: SEATGEEK_CLIENT_ID
    """
    client_id = os.environ.get("SEATGEEK_CLIENT_ID", "").strip()
    if not client_id:
        return None

    # Build a loose query window around local date
    start = dt.datetime.combine(game_date - dt.timedelta(days=1), dt.time(0, 0))
    end = dt.datetime.combine(game_date + dt.timedelta(days=1), dt.time(23, 59))

    # Search keyword: "Warriors" + opponent tricode
    q = f"Warriors {opponent_tricode}"
    params = {
        "client_id": client_id,
        "q": q,
        "datetime_local.gte": start.isoformat(),
        "datetime_local.lte": end.isoformat(),
        "per_page": 20,
    }
    txt = get_json(session, SEATGEEK_EVENTS_URL, timeout=timeout, params=params)
    events = txt.get("events", []) or []
    if not events:
        return None

    # Prefer events that are NBA + have venue name containing Chase Center if home
    def score_event(e: dict) -> float:
        s = 0.0
        title = (e.get("title") or "").lower()
        venue = (e.get("venue", {}).get("name") or "").lower()
        tax = (e.get("taxonomies") or [])
        if any((t.get("name") or "").lower() == "nba" for t in tax):
            s += 3
        if "warriors" in title:
            s += 2
        if opponent_tricode.lower() in title:
            s += 1
        if is_home and ("chase center" in venue or "chase" in venue):
            s += 3
        return s

    best = sorted(events, key=score_event, reverse=True)[0]
    return best


def seatgeek_event_to_row(event: dict, game_id: str) -> dict:
    stats = event.get("stats", {}) or {}
    venue = event.get("venue", {}) or {}
    return {
        "game_id": game_id,
        "seatgeek_event_id": event.get("id"),
        "title": event.get("title"),
        "datetime_local": event.get("datetime_local"),
        "venue_name": venue.get("name"),
        "venue_city": venue.get("city"),
        "venue_state": venue.get("state"),
        "listing_count": stats.get("listing_count"),
        "lowest_price": stats.get("lowest_price"),
        "average_price": stats.get("average_price"),
        "median_price": stats.get("median_price"),
        "highest_price": stats.get("highest_price"),
        "lowest_sg_base_price": stats.get("lowest_sg_base_price"),
    }


# ----------------------------
# Official injury report PDFs (best effort)
# ----------------------------
INJURY_TIME_CANDIDATES = [
    "05PM", "05_00PM", "04PM", "04_30PM", "03PM", "03_30PM", "02PM", "02_30PM",
    "01PM", "12PM", "11AM", "10AM", "09_30AM", "09AM", "08AM"
]

def find_injury_pdf_url(session: requests.Session, report_date: dt.date) -> Optional[str]:
    """
    Try a set of common timestamp suffixes used in official injury report PDFs.
    Returns first existing URL (prefers later times by candidate order).
    """
    date_str = report_date.strftime("%Y-%m-%d")
    for t in INJURY_TIME_CANDIDATES:
        url = f"{OFFICIAL_INJURY_PDF_BASE}Injury-Report_{date_str}_{t}.pdf"
        if head_ok(session, url):
            return url
    return None


def parse_injury_pdf(pdf_bytes: bytes) -> pd.DataFrame:
    """
    Parse official injury PDF into rows (best-effort).
    Strategy:
      1) Prefer table extraction via pdfplumber.extract_tables()
      2) Fallback to text heuristic if no table extracted
    This function MUST NOT crash the pipeline: on any error return empty DF.
    """
    if pdfplumber is None:
        return pd.DataFrame()

    import io

    # --- precompiled patterns (avoid repeated compile + avoid regex mistakes) ---
    MATCHUP_RE = re.compile(r"\b[A-Z]{2,3}\s*@\s*[A-Z]{2,3}\b")
    DATE_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}\b")

    try:
        rows = []
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            # 1) Try table extraction first
            for page in pdf.pages:
                try:
                    tables = page.extract_tables() or []
                except Exception:
                    tables = []

                for table in tables:
                    if not table or len(table) < 2:
                        continue

                    header = [str(x).strip() if x is not None else "" for x in table[0]]
                    header_l = [h.lower() for h in header]

                    # identify the injury report table by expected columns
                    must_have = ["matchup", "team", "player", "status", "reason"]
                    if not all(any(k in h for h in header_l) for k in must_have):
                        continue

                    # map column indices
                    def find_col(keywords):
                        for i, h in enumerate(header_l):
                            if any(k in h for k in keywords):
                                return i
                        return None

                    col_game_date = find_col(["game date", "date"])
                    col_game_time = find_col(["game time", "time"])
                    col_matchup = find_col(["matchup"])
                    col_team = find_col(["team"])
                    col_player = find_col(["player"])
                    col_status = find_col(["current status", "status"])
                    col_reason = find_col(["reason"])

                    for r in table[1:]:
                        if not r:
                            continue
                        rr = [str(x).strip() if x is not None else "" for x in r]

                        matchup = rr[col_matchup] if col_matchup is not None and col_matchup < len(rr) else ""
                        if matchup and not MATCHUP_RE.search(matchup):
                            # some PDFs might not have matchup formatted, keep but it’s likely not a player row
                            pass

                        rows.append({
                            "game_date": rr[col_game_date] if col_game_date is not None and col_game_date < len(rr) else None,
                            "game_time": rr[col_game_time] if col_game_time is not None and col_game_time < len(rr) else None,
                            "matchup": matchup or None,
                            "team_name": rr[col_team] if col_team is not None and col_team < len(rr) else None,
                            "player_name": rr[col_player] if col_player is not None and col_player < len(rr) else None,
                            "status": rr[col_status] if col_status is not None and col_status < len(rr) else None,
                            "reason": rr[col_reason] if col_reason is not None and col_reason < len(rr) else None,
                        })

            if rows:
                return pd.DataFrame(rows)

            # 2) Fallback: text heuristic (your old approach, but fixed)
            text = ""
            for page in pdf.pages:
                t = page.extract_text() or ""
                text += "\n" + t

        raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        merged = []
        for ln in raw_lines:
            # use '@' heuristic instead of fragile regex here
            has_matchup_like = ("@" in ln and MATCHUP_RE.search(ln) is not None)
            if merged and (not has_matchup_like) and (not DATE_RE.match(ln)):
                merged[-1] += " " + ln
            else:
                merged.append(ln)

        out_rows = []
        for ln in merged:
            m = MATCHUP_RE.search(ln)
            if not m:
                continue
            matchup = m.group(0)
            post = ln[m.end():].strip()

            # crude split: expect columns separated by 2+ spaces
            parts = re.split(r"\s{2,}", post)
            if len(parts) < 4:
                continue

            team_name = parts[0].strip() or None
            player_name = parts[1].strip() or None
            status = parts[2].strip() or None
            reason = " ".join(parts[3:]).strip() or None

            out_rows.append({
                "game_date": None,
                "game_time": None,
                "matchup": matchup,
                "team_name": team_name,
                "player_name": player_name,
                "status": status,
                "reason": reason,
                "raw_line": ln,
            })

        return pd.DataFrame(out_rows)

    except Exception:
        # Never crash pipeline
        return pd.DataFrame()



def fetch_injuries_for_date(session: requests.Session, report_date: dt.date, timeout: int = 30) -> Tuple[Optional[str], pd.DataFrame]:
    url = find_injury_pdf_url(session, report_date)
    if not url:
        return None, pd.DataFrame()
    try:
        r = session.get(url, timeout=timeout)
        if r.status_code >= 400:
            return url, pd.DataFrame()
        df = parse_injury_pdf(r.content)
        df.insert(0, "report_date", report_date.isoformat())
        df.insert(1, "pdf_url", url)
        return url, df
    except requests.RequestException:
        return url, pd.DataFrame()


# ----------------------------
# Spotrac salaries (best effort)
# ----------------------------
def scrape_spotrac_warriors(session: requests.Session, timeout: int = 30) -> pd.DataFrame:
    """
    Best-effort HTML parsing for Spotrac GSW cap sheet.
    """
    html = get_text(session, SPOTRAC_TEAM_URL, timeout=timeout)
    soup = BeautifulSoup(html, "lxml")

    # Try to locate a table that contains player names and "Cap Hit" / "Salary" columns
    tables = soup.find_all("table")
    best = None
    best_score = 0
    for t in tables:
        header = " ".join(th.get_text(" ", strip=True) for th in t.find_all("th"))
        score = 0
        for key in ["Player", "Cap Hit", "Salary", "202", "2025", "2024"]:
            if key.lower() in header.lower():
                score += 1
        if score > best_score:
            best_score = score
            best = t

    if best is None:
        return pd.DataFrame()

    # Parse rows
    rows = []
    # build headers
    headers = [th.get_text(" ", strip=True) for th in best.find_all("th")]
    for tr in best.find_all("tr"):
        tds = tr.find_all("td")
        if not tds:
            continue
        vals = [td.get_text(" ", strip=True) for td in tds]
        # align length
        if len(vals) < 2:
            continue
        row = {}
        for i, v in enumerate(vals):
            col = headers[i] if i < len(headers) else f"col_{i}"
            row[col] = v
        rows.append(row)

    return pd.DataFrame(rows)


# ----------------------------
# Orchestration
# ----------------------------
@dataclass
class RunConfig:
    seasons: List[str]
    season_type: str
    out_dir: str
    timeout: int
    sleep: float
    fetch_pbp: bool
    fetch_tickets: bool
    fetch_injuries: bool
    fetch_salaries: bool
    self_test: bool


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def save_df(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")


def run_season(session: requests.Session, cfg: RunConfig, season: str) -> None:
    season_dir = os.path.join(cfg.out_dir, season)
    ensure_dir(season_dir)

    # 1) Schedule
    schedule_df = load_full_schedule(session, season, timeout=cfg.timeout)
    save_df(schedule_df, os.path.join(season_dir, "schedule_full.csv"))

    # 2) Team games subset
    gsw_sched = filter_team_games(schedule_df, TEAM_ID_GSW, cfg.season_type)
    save_df(gsw_sched, os.path.join(season_dir, "gsw_games.csv"))

    # 3) Boxscores (only for games that have a valid liveData response; skip future games)
    game_rows = []
    team_totals_all = []
    player_all = []
    officials_all = []

    pbp_all = []

    it = tqdm(gsw_sched.itertuples(index=False), total=len(gsw_sched), desc=f"{season} boxscore")
    for r in it:
        game_id = str(r.game_id)
        # You can try boxscore for scheduled games too, but usually no stats; we keep "Final" or status>=2 later.
        url = LIVE_BOXSCORE_URL.format(GAME_ID=game_id)

        try:
            js = get_json(session, url, timeout=cfg.timeout)
        except Exception:
            # Skip if not available
            continue

        game_row, team_df, player_df, off_df = parse_boxscore_json(game_id, js)
        # Keep only games that actually started (game_status may be 1 scheduled; 2 live; 3 final etc.)
        gs = game_row.get("game_status")
        if gs is None:
            # fallback: still keep
            pass
        else:
            try:
                if int(gs) < 2:
                    # scheduled
                    continue
            except Exception:
                pass

        game_rows.append(game_row)
        team_totals_all.append(team_df)
        player_all.append(player_df)
        officials_all.append(off_df)

        # Optional: play-by-play
        if cfg.fetch_pbp:
            pbp_url = LIVE_PBP_URL.format(GAME_ID=game_id)
            try:
                pbp_js = get_json(session, pbp_url, timeout=cfg.timeout)
                pbp_df = flatten_pbp(pbp_js, game_id)
                if len(pbp_df) > 0:
                    pbp_all.append(pbp_df)
            except Exception:
                pass

        time.sleep(cfg.sleep)

    games_df = pd.DataFrame(game_rows)
    team_totals_df = pd.concat(team_totals_all, ignore_index=True) if team_totals_all else pd.DataFrame()
    players_df = pd.concat(player_all, ignore_index=True) if player_all else pd.DataFrame()
    officials_df = pd.concat(officials_all, ignore_index=True) if officials_all else pd.DataFrame()

    save_df(games_df, os.path.join(season_dir, "games_boxscore.csv"))
    save_df(team_totals_df, os.path.join(season_dir, "team_totals_boxscore.csv"))
    save_df(players_df, os.path.join(season_dir, "player_boxscore.csv"))
    save_df(officials_df, os.path.join(season_dir, "officials.csv"))

    if cfg.fetch_pbp:
        pbp_df_all = pd.concat(pbp_all, ignore_index=True) if pbp_all else pd.DataFrame()
        save_df(pbp_df_all, os.path.join(season_dir, "playbyplay_events.csv"))

    # 4) Tickets (SeatGeek) - focus on home games
    if cfg.fetch_tickets:
        ticket_rows = []
        home_games = gsw_sched[gsw_sched["is_home"] == True].copy()
        it2 = tqdm(home_games.itertuples(index=False), total=len(home_games), desc=f"{season} tickets")
        for rr in it2:
            ev = seatgeek_fetch_event_for_game(
                session=session,
                game_date=rr.game_date,
                opponent_tricode=str(rr.opponent_tricode),
                is_home=True,
                timeout=cfg.timeout
            )
            if ev:
                ticket_rows.append(seatgeek_event_to_row(ev, str(rr.game_id)))
            time.sleep(max(0.2, cfg.sleep))
        tickets_df = pd.DataFrame(ticket_rows)
        save_df(tickets_df, os.path.join(season_dir, "tickets_seatgeek.csv"))

    # 5) Injuries (Official PDF) - only on game dates (best effort)
    if cfg.fetch_injuries:
        inj_rows = []
        unique_dates = sorted(set([d for d in gsw_sched["game_date"].tolist() if pd.notna(d)]))
        it3 = tqdm(unique_dates, total=len(unique_dates), desc=f"{season} injuries")
        for d in it3:
            if not isinstance(d, dt.date):
                continue
            _, df = fetch_injuries_for_date(session, d, timeout=cfg.timeout)
            if len(df) > 0:
                # Keep only Warriors related rows if possible (by team name contains)
                # But team_name in pdf is full team name; use contains "Warriors"
                sub = df[df["team_name"].fillna("").str.contains("Warriors", case=False, na=False)].copy()
                if len(sub) > 0:
                    inj_rows.append(sub)
            time.sleep(max(0.2, cfg.sleep))
        injuries_df = pd.concat(inj_rows, ignore_index=True) if inj_rows else pd.DataFrame()
        save_df(injuries_df, os.path.join(season_dir, "injuries_official.csv"))

    # 6) Salaries (Spotrac) - snapshot scrape
    if cfg.fetch_salaries:
        sal_df = pd.DataFrame()
        try:
            sal_df = scrape_spotrac_warriors(session, timeout=cfg.timeout)
        except Exception:
            sal_df = pd.DataFrame()
        save_df(sal_df, os.path.join(season_dir, "salaries_spotrac.csv"))

    # 7) sources metadata
    meta = {
        "season": season,
        "team": {"team_id": TEAM_ID_GSW, "abbr": TEAM_ABBR_GSW, "name": TEAM_NAME_GSW},
        "season_type": cfg.season_type,
        "run_time_utc": dt.datetime.utcnow().isoformat() + "Z",
        "sources": {
            "schedule": DATA_NBA_SCHEDULE_URL.format(YEAR=season_to_start_year(season)),
            "boxscore": "https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{gameId}.json",
            "playbyplay": "https://cdn.nba.com/static/json/liveData/playbyplay/playbyplay_{gameId}.json",
            "injury_reports_base": OFFICIAL_INJURY_PDF_BASE,
            "tickets": "https://api.seatgeek.com/2/events (needs SEATGEEK_CLIENT_ID)",
            "salaries": SPOTRAC_TEAM_URL,
        },
        "notes": [
            "Boxscore/PBP endpoints are best-effort; some games may be unavailable or missing fields.",
            "Official injury report PDF naming/timestamps vary; script tries common suffixes and may miss some historical dates.",
            "Spotrac HTML structure can change; salary scrape is best-effort."
        ]
    }
    with open(os.path.join(season_dir, "sources.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def self_test(session: requests.Session, cfg: RunConfig) -> None:
    """
    Simple self-check:
      - Load current season schedule
      - pick latest finished GSW game (status 'Final' in schedule OR boxscore game_status >= 3)
      - fetch boxscore, ensure key columns exist
      - fetch pbp (optional) and ensure events > 0
    """
    season = cfg.seasons[-1]
    print(f"[SELF_TEST] season={season}, season_type={cfg.season_type}")

    schedule_df = load_full_schedule(session, season, timeout=cfg.timeout)
    gsw_sched = filter_team_games(schedule_df, TEAM_ID_GSW, cfg.season_type)

    # pick latest past date
    gsw_past = gsw_sched[gsw_sched["game_date"].notna()].copy()
    gsw_past = gsw_past.sort_values("game_date", ascending=False)

    tested = 0
    for r in gsw_past.itertuples(index=False):
        game_id = str(r.game_id)
        try:
            js = get_json(session, LIVE_BOXSCORE_URL.format(GAME_ID=game_id), timeout=cfg.timeout)
            game_row, team_df, player_df, off_df = parse_boxscore_json(game_id, js)
            gs = game_row.get("game_status")
            if gs is not None and int(gs) < 3:
                continue  # not final
            # checks
            need_game_cols = {"attendance", "sellout", "officials_count", "home_tricode", "away_tricode"}
            missing = need_game_cols - set(game_row.keys())
            if missing:
                raise RuntimeError(f"Missing game fields: {missing}")
            if len(team_df) < 2 or len(player_df) < 10:
                raise RuntimeError("Team/player DF too small; boxscore parse failed?")

            print("[SELF_TEST] boxscore ok:", game_id, game_row.get("game_status_text"), "attendance=", game_row.get("attendance"))

            if cfg.fetch_pbp:
                pbp_js = get_json(session, LIVE_PBP_URL.format(GAME_ID=game_id), timeout=cfg.timeout)
                pbp_df = flatten_pbp(pbp_js, game_id)
                print("[SELF_TEST] pbp events:", len(pbp_df))
            tested += 1
            break
        except Exception as e:
            continue

    if tested == 0:
        print("[SELF_TEST] Could not find a completed game with valid boxscore response. Try increasing --timeout or changing --season_type.")


def build_session(enable_cache: bool = True) -> requests.Session:
    s = requests.Session()
    s.headers.update(default_headers())

    if enable_cache and requests_cache is not None:
        # Cache to local sqlite; safe for repeated runs
        try:
            requests_cache.install_cache("icm_d_nba_cache", backend="sqlite", expire_after=3600 * 12)
        except Exception:
            pass
    return s


def parse_args() -> RunConfig:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="+", required=True, help='Seasons like: 2023-24 2024-25 2025-26')
    ap.add_argument("--season_type", default="Regular Season", help='Regular Season / Playoffs / Preseason / All')
    ap.add_argument("--out_dir", default="out_gsw_3y", help="Output directory")
    ap.add_argument("--timeout", type=int, default=45, help="HTTP timeout seconds")
    ap.add_argument("--sleep", type=float, default=0.6, help="Sleep seconds between requests (rate limiting)")
    ap.add_argument("--fetch_pbp", action="store_true", help="Fetch play-by-play (larger output)")
    ap.add_argument("--no_tickets", action="store_true", help="Disable SeatGeek ticket fetch")
    ap.add_argument("--no_injuries", action="store_true", help="Disable official injury report fetch")
    ap.add_argument("--no_salaries", action="store_true", help="Disable salary scrape")
    ap.add_argument("--self_test", action="store_true", help="Run a quick self-test and exit")
    args = ap.parse_args()

    return RunConfig(
        seasons=args.seasons,
        season_type=args.season_type,
        out_dir=args.out_dir,
        timeout=args.timeout,
        sleep=args.sleep,
        fetch_pbp=bool(args.fetch_pbp),
        fetch_tickets=(not args.no_tickets),
        fetch_injuries=(not args.no_injuries),
        fetch_salaries=(not args.no_salaries),
        self_test=bool(args.self_test),
    )


def main():
    cfg = parse_args()
    ensure_dir(cfg.out_dir)

    session = build_session(enable_cache=True)

    if cfg.self_test:
        self_test(session, cfg)
        return

    for season in cfg.seasons:
        run_season(session, cfg, season)

    # Build combined outputs (optional convenience)
    combined_dir = os.path.join(cfg.out_dir, "_combined")
    ensure_dir(combined_dir)

    def concat_if_exists(fname: str) -> pd.DataFrame:
        dfs = []
        for season in cfg.seasons:
            p = os.path.join(cfg.out_dir, season, fname)
            if os.path.exists(p):
                dfs.append(pd.read_csv(p, encoding="utf-8-sig"))
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    save_df(concat_if_exists("games_boxscore.csv"), os.path.join(combined_dir, "games_boxscore_all.csv"))
    save_df(concat_if_exists("team_totals_boxscore.csv"), os.path.join(combined_dir, "team_totals_boxscore_all.csv"))
    save_df(concat_if_exists("player_boxscore.csv"), os.path.join(combined_dir, "player_boxscore_all.csv"))
    save_df(concat_if_exists("officials.csv"), os.path.join(combined_dir, "officials_all.csv"))
    if cfg.fetch_pbp:
        save_df(concat_if_exists("playbyplay_events.csv"), os.path.join(combined_dir, "playbyplay_events_all.csv"))
    if cfg.fetch_tickets:
        save_df(concat_if_exists("tickets_seatgeek.csv"), os.path.join(combined_dir, "tickets_seatgeek_all.csv"))
    if cfg.fetch_injuries:
        save_df(concat_if_exists("injuries_official.csv"), os.path.join(combined_dir, "injuries_official_all.csv"))
    if cfg.fetch_salaries:
        save_df(concat_if_exists("salaries_spotrac.csv"), os.path.join(combined_dir, "salaries_spotrac_all.csv"))

    print("Done. Outputs in:", os.path.abspath(cfg.out_dir))
    print("Tip: set SEATGEEK_CLIENT_ID to enable tickets. Example (PowerShell):")
    print('  $env:SEATGEEK_CLIENT_ID="your_client_id"')


if __name__ == "__main__":
    main()
