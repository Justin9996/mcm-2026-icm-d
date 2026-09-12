# collect_gsw_problemD_data.py
# -*- coding: utf-8 -*-
"""
Collect Warriors (GSW) data for ICM Problem D:
- Schedule & results (season games for team)
- Per-game attendance & sellout (from NBA live boxscore JSON)
- Per-game player boxscore stats (from NBA live boxscore JSON)

Outputs (CSV) under --outdir:
1) games.csv                    每场比赛元数据 + 上座 + 主客场 + 比分
2) player_boxscores.csv         每场比赛每位球员的基础统计
3) team_totals_boxscore.csv     每场比赛两队汇总统计(由球员统计汇总得到)

Data sources:
- NBA CDN schedule JSON (primary) / data.nba.com schedule (fallback)
- NBA CDN live boxscore JSON (attendance/sellout + players stats)
"""

import argparse
import json
import os
import random
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# "结合 nba_api"：用它做球队静态信息映射（本地静态数据，不走 stats.nba.com）
from nba_api.stats.static import teams as static_teams


# -----------------------------
# HTTP utilities (retry/backoff)
# -----------------------------
def build_session(
    timeout: Tuple[float, float] = (10.0, 60.0),
    proxy: Optional[str] = None,
) -> Tuple[requests.Session, Tuple[float, float]]:
    """
    Returns a requests session with retries + a timeout tuple (connect, read).
    """
    sess = requests.Session()

    retry = Retry(
        total=6,
        connect=6,
        read=6,
        backoff_factor=1.2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=20, pool_maxsize=20)
    sess.mount("http://", adapter)
    sess.mount("https://", adapter)

    # NBA CDN 一般不需要“花哨 headers”，但加个 UA 更稳
    sess.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json,text/plain,*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Connection": "keep-alive",
        }
    )

    if proxy:
        sess.proxies.update({"http": proxy, "https": proxy})

    return sess, timeout


def get_json(sess: requests.Session, url: str, timeout: Tuple[float, float]) -> Dict[str, Any]:
    r = sess.get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()


def jitter_sleep(base: float) -> None:
    # 给 CDN 适度降频，避免偶发风控
    time.sleep(base + random.random() * base)


# -----------------------------
# NBA schedule sources
# -----------------------------
def try_fetch_schedule(sess: requests.Session, timeout: Tuple[float, float], season: str) -> Dict[str, Any]:
    """
    Try multiple schedule endpoints.
    Preference:
      1) NBA CDN scheduleLeagueV2 (some seasons use suffix versions; we try a few)
      2) data.nba.com full schedule (year = season start year)
    """
    # season like "2025-26"
    start_year = season.split("-")[0]

    # 1) CDN candidates (some suffixes exist historically; try a set)
    # NOTE: In practice many folks use scheduleLeagueV2.json; suffix versions exist too.
    cdn_candidates = [
        "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json",
        "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2_1.json",
        "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2_9.json",
    ]

    last_err = None
    for u in cdn_candidates:
        try:
            data = get_json(sess, u, timeout)
            # We accept it if it has the expected structure
            if isinstance(data, dict) and "leagueSchedule" in data:
                # some CDN versions embed seasonYear; not always reliable
                return data
        except Exception as e:
            last_err = e

    # 2) data.nba.com (documented pattern)
    # Example pattern: https://data.nba.com/data/10s/v2015/json/mobile_teams/nba/{YEAR}/league/00_full_schedule.json
    # YEAR is season start year (e.g., 2025 for 2025-26)
    data_nba_url = f"https://data.nba.com/data/10s/v2015/json/mobile_teams/nba/{start_year}/league/00_full_schedule.json"
    try:
        return get_json(sess, data_nba_url, timeout)
    except Exception as e:
        last_err = e

    raise RuntimeError(f"Failed to fetch schedule from all known endpoints. Last error: {last_err}")


def parse_schedule_games(schedule_json: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Normalize schedule JSON into a list of games.
    Supports two shapes:
      A) CDN scheduleLeagueV2: data['leagueSchedule']['gameDates'][*]['games'][*]
      B) data.nba.com 00_full_schedule: data['lscd'][*]['mscd']['g'][*]
    Returns list with keys at least:
      - gameId (string)
      - gameDate (YYYY-MM-DD)
      - homeTricode, awayTricode
      - homeTeamId, awayTeamId (may be None for data.nba.com)
      - gameStatus (if available)
    """
    games: List[Dict[str, Any]] = []

    # A) CDN scheduleLeagueV2
    if "leagueSchedule" in schedule_json and isinstance(schedule_json["leagueSchedule"], dict):
        ls = schedule_json["leagueSchedule"]
        game_dates = ls.get("gameDates", [])
        for gd in game_dates:
            for g in gd.get("games", []):
                home = g.get("homeTeam", {}) or {}
                away = g.get("awayTeam", {}) or {}
                games.append(
                    {
                        "gameId": g.get("gameId") or g.get("game_id") or "",
                        "gameDate": (g.get("gameDateEst") or g.get("gameDate") or "")[:10],
                        "gameDateTimeUTC": g.get("gameDateTimeUTC") or g.get("gameDateTimeUtc") or "",
                        "seasonType": g.get("gameType") or "",  # may be "2" for regular in some docs
                        "status": g.get("gameStatus") or g.get("gameStatusText") or "",
                        "homeTricode": home.get("teamTricode") or home.get("teamTricode".lower()) or "",
                        "awayTricode": away.get("teamTricode") or away.get("teamTricode".lower()) or "",
                        "homeTeamId": home.get("teamId"),
                        "awayTeamId": away.get("teamId"),
                    }
                )
        return [x for x in games if x["gameId"]]

    # B) data.nba.com 00_full_schedule
    if "lscd" in schedule_json:
        for month in schedule_json.get("lscd", []):
            mscd = (month or {}).get("mscd", {}) or {}
            for g in mscd.get("g", []):
                # gid is like "0022500001"
                gid = g.get("gid") or ""
                gdte = g.get("gdte") or ""  # "2025-10-xx"
                home = g.get("h", {}) or {}
                away = g.get("v", {}) or {}
                games.append(
                    {
                        "gameId": gid,
                        "gameDate": gdte[:10],
                        "gameDateTimeUTC": "",  # not always present
                        "seasonType": g.get("st") or "",  # might be season type marker
                        "status": g.get("stt") or "",      # status text
                        "homeTricode": home.get("ta") or "",  # team abbrev
                        "awayTricode": away.get("ta") or "",
                        "homeTeamId": None,
                        "awayTeamId": None,
                    }
                )
        return [x for x in games if x["gameId"]]

    raise ValueError("Unknown schedule JSON structure.")


# -----------------------------
# Boxscore (attendance + players)
# -----------------------------
def fetch_boxscore(sess: requests.Session, timeout: Tuple[float, float], game_id: str) -> Dict[str, Any]:
    url = f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{game_id}.json"
    return get_json(sess, url, timeout)


def iso_duration_to_minutes(s: str) -> Optional[float]:
    # example: "PT35M35.00S" / "PT10M55.00S"
    if not s or not isinstance(s, str):
        return None
    m = re.match(r"^PT(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?$", s)
    if not m:
        return None
    mm = float(m.group(1)) if m.group(1) else 0.0
    ss = float(m.group(2)) if m.group(2) else 0.0
    return mm + ss / 60.0


def flatten_player_rows(game: Dict[str, Any], team_key: str) -> List[Dict[str, Any]]:
    """
    team_key: "homeTeam" or "awayTeam"
    """
    team = game.get(team_key, {}) or {}
    players = team.get("players", []) or []
    out = []
    for p in players:
        stats = (p.get("statistics", {}) or {})
        mins_iso = stats.get("minutes")
        out.append(
            {
                "game_id": game.get("gameId"),
                "team_id": team.get("teamId"),
                "team_tricode": team.get("teamTricode"),
                "team_name": team.get("teamName"),
                "team_city": team.get("teamCity"),
                "is_home": 1 if team_key == "homeTeam" else 0,
                "person_id": p.get("personId"),
                "player_name": p.get("name"),
                "starter": int(p.get("starter") == "1") if p.get("starter") is not None else None,
                "played": int(p.get("played") == "1") if p.get("played") is not None else None,
                "status": p.get("status"),
                "minutes_iso": mins_iso,
                "minutes": iso_duration_to_minutes(mins_iso),
                # core boxscore stats
                "points": stats.get("points"),
                "assists": stats.get("assists"),
                "rebounds_total": stats.get("reboundsTotal"),
                "rebounds_off": stats.get("reboundsOffensive"),
                "rebounds_def": stats.get("reboundsDefensive"),
                "steals": stats.get("steals"),
                "blocks": stats.get("blocks"),
                "turnovers": stats.get("turnovers"),
                "fouls_personal": stats.get("foulsPersonal"),
                "fgm": stats.get("fieldGoalsMade"),
                "fga": stats.get("fieldGoalsAttempted"),
                "fg_pct": stats.get("fieldGoalsPercentage"),
                "tpm": stats.get("threePointersMade"),
                "tpa": stats.get("threePointersAttempted"),
                "tp_pct": stats.get("threePointersPercentage"),
                "ftm": stats.get("freeThrowsMade"),
                "fta": stats.get("freeThrowsAttempted"),
                "ft_pct": stats.get("freeThrowsPercentage"),
                "plus_minus": stats.get("plusMinusPoints"),
            }
        )
    return out


def team_totals_from_players(player_rows: List[Dict[str, Any]]) -> Dict[Tuple[str, Any], Dict[str, Any]]:
    """
    Aggregate simple additive stats by (game_id, team_id).
    plus_minus is NOT additive; we drop it.
    """
    agg: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    add_keys = [
        "points", "assists", "rebounds_total", "rebounds_off", "rebounds_def",
        "steals", "blocks", "turnovers", "fouls_personal",
        "fgm", "fga", "tpm", "tpa", "ftm", "fta",
    ]
    for r in player_rows:
        k = (r["game_id"], r["team_id"])
        if k not in agg:
            agg[k] = {
                "game_id": r["game_id"],
                "team_id": r["team_id"],
                "team_tricode": r["team_tricode"],
                "team_name": r["team_name"],
                "is_home": r["is_home"],
                **{kk: 0 for kk in add_keys},
            }
        for kk in add_keys:
            v = r.get(kk)
            if isinstance(v, (int, float)) and v is not None:
                agg[k][kk] += v
    # compute percentages if possible
    for k, v in agg.items():
        v["fg_pct"] = (v["fgm"] / v["fga"]) if v["fga"] else None
        v["tp_pct"] = (v["tpm"] / v["tpa"]) if v["tpa"] else None
        v["ft_pct"] = (v["ftm"] / v["fta"]) if v["fta"] else None
    return agg


# -----------------------------
# Main pipeline
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2025-26", help='Season like "2025-26"')
    ap.add_argument("--team", default="GSW", help='Team tricode, e.g., "GSW"')
    ap.add_argument("--outdir", default="outputs_gsw_problemD", help="Output directory")
    ap.add_argument("--sleep", type=float, default=0.6, help="Base sleep seconds between requests")
    ap.add_argument("--timeout", type=float, default=60.0, help="Read timeout seconds (connect fixed at 10s)")
    ap.add_argument("--proxy", default=os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY"), help="Optional proxy URL")
    ap.add_argument("--resume", action="store_true", help="Resume: skip games already saved as raw json")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    raw_dir = os.path.join(args.outdir, "boxscore_raw")
    os.makedirs(raw_dir, exist_ok=True)

    sess, timeout_tuple = build_session(timeout=(10.0, float(args.timeout)), proxy=args.proxy)

    # Team mapping via nba_api static dataset
    team_list = static_teams.get_teams()
    team = next((t for t in team_list if t.get("abbreviation") == args.team.upper()), None)
    if not team:
        raise SystemExit(f"Unknown team tricode: {args.team}. Try one of {[t['abbreviation'] for t in team_list]}")
    team_id = team["id"]
    team_name = team["full_name"]

    print(f"[info] Team: {team_name} (team_id={team_id}, tricode={args.team.upper()})")
    print(f"[info] Season: {args.season}")
    if args.proxy:
        print(f"[info] Using proxy: {args.proxy}")

    # 1) schedule
    schedule_json = try_fetch_schedule(sess, timeout_tuple, args.season)
    games_all = parse_schedule_games(schedule_json)

    # Keep only games involving the team
    gsw_games = [
        g for g in games_all
        if g.get("homeTricode", "").upper() == args.team.upper()
        or g.get("awayTricode", "").upper() == args.team.upper()
    ]
    if not gsw_games:
        raise SystemExit("No games found for that team in schedule. (Check season/team code.)")

    # Sort by date where possible
    def _date_key(x: Dict[str, Any]) -> str:
        return x.get("gameDate") or "9999-99-99"

    gsw_games.sort(key=_date_key)

    games_rows: List[Dict[str, Any]] = []
    player_rows: List[Dict[str, Any]] = []

    # 2) boxscore for each game (only completed games will have final stats)
    for i, g in enumerate(gsw_games, 1):
        gid = g["gameId"]
        raw_path = os.path.join(raw_dir, f"{gid}.json")

        if args.resume and os.path.exists(raw_path):
            with open(raw_path, "r", encoding="utf-8") as f:
                box = json.load(f)
        else:
            try:
                box = fetch_boxscore(sess, timeout_tuple, gid)
                with open(raw_path, "w", encoding="utf-8") as f:
                    json.dump(box, f, ensure_ascii=False)
                jitter_sleep(args.sleep)
            except requests.HTTPError as e:
                # future game / not available yet -> skip
                print(f"[warn] ({i}/{len(gsw_games)}) game {gid}: HTTP error, skip. {e}")
                continue
            except Exception as e:
                print(f"[warn] ({i}/{len(gsw_games)}) game {gid}: error, skip. {e}")
                continue

        game = (box.get("game") or {})
        if not game:
            continue

        # Completed?
        game_status = game.get("gameStatus")
        status_text = game.get("gameStatusText")
        # gameStatus==3 generally means Final in this feed
        if game_status != 3 and (status_text or "").lower() != "final":
            # allow partial but skip for modeling if you only want finished
            # you can change this behavior if needed
            continue

        home = game.get("homeTeam") or {}
        away = game.get("awayTeam") or {}

        home_tri = (home.get("teamTricode") or "").upper()
        away_tri = (away.get("teamTricode") or "").upper()

        is_home = int(home_tri == args.team.upper())
        gsw_score = home.get("score") if is_home else away.get("score")
        opp_score = away.get("score") if is_home else home.get("score")

        games_rows.append(
            {
                "season": args.season,
                "team_tricode": args.team.upper(),
                "team_id": team_id,
                "game_id": gid,
                "game_time_utc": game.get("gameTimeUTC"),
                "game_status": game_status,
                "game_status_text": status_text,
                "home_team_id": home.get("teamId"),
                "home_tricode": home_tri,
                "away_team_id": away.get("teamId"),
                "away_tricode": away_tri,
                "home_score": home.get("score"),
                "away_score": away.get("score"),
                "is_home": is_home,
                "gsw_score": gsw_score,
                "opp_score": opp_score,
                "gsw_win": int((gsw_score is not None and opp_score is not None and gsw_score > opp_score)),
                # ticketing/attendance related (核心！)
                "attendance": game.get("attendance"),
                "sellout": game.get("sellout"),
                "arena_name": (game.get("arena") or {}).get("arenaName"),
                "arena_city": (game.get("arena") or {}).get("arenaCity"),
                "arena_state": (game.get("arena") or {}).get("arenaState"),
                "arena_country": (game.get("arena") or {}).get("arenaCountry"),
                "officials_count": len(game.get("officials") or []),
            }
        )

        # players
        player_rows.extend(flatten_player_rows(game, "homeTeam"))
        player_rows.extend(flatten_player_rows(game, "awayTeam"))

        print(f"[ok] ({i}/{len(gsw_games)}) {gid} Final | attendance={game.get('attendance')}")

    # 3) save CSVs
    games_df = pd.DataFrame(games_rows).sort_values(["game_time_utc", "game_id"], na_position="last")
    players_df = pd.DataFrame(player_rows).sort_values(["game_id", "team_tricode", "starter"], ascending=[True, True, False])

    # team totals (from players)
    totals_map = team_totals_from_players(player_rows)
    totals_df = pd.DataFrame(list(totals_map.values())).sort_values(["game_id", "is_home"], ascending=[True, False])

    games_csv = os.path.join(args.outdir, "games.csv")
    players_csv = os.path.join(args.outdir, "player_boxscores.csv")
    totals_csv = os.path.join(args.outdir, "team_totals_boxscore.csv")

    games_df.to_csv(games_csv, index=False, encoding="utf-8-sig")
    players_df.to_csv(players_csv, index=False, encoding="utf-8-sig")
    totals_df.to_csv(totals_csv, index=False, encoding="utf-8-sig")

    print("\n[done] Saved:")
    print(" -", games_csv)
    print(" -", players_csv)
    print(" -", totals_csv)
    print(f"[done] Raw boxscores cached in: {raw_dir}")


if __name__ == "__main__":
    main()
