# collect_gsw_popularbasketballers_fixed.py
# -*- coding: utf-8 -*-

import os
import re
import time
import argparse
from urllib.parse import urljoin, quote_plus

import requests
import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm

BASE = "https://www.popularbasketballers.com/"

POS_SET = {"PG", "SG", "SF", "PF", "C", "G", "F", "PF/C", "C/PF", "SG/SF", "SG/PG", "SF/PF"}

def parse_human_number(s):
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    s = s.replace("followers", "").replace("Followers", "").strip()
    sign = -1 if s.startswith("-") else 1
    s2 = s.lstrip("+-").strip().replace(",", "")
    m = re.match(r"^(\d+(?:\.\d+)?)([MK])?$", s2, re.IGNORECASE)
    if m:
        num = float(m.group(1))
        suf = (m.group(2) or "").upper()
        if suf == "M":
            num *= 1_000_000
        elif suf == "K":
            num *= 1_000
        return int(round(sign * num))
    try:
        return int(sign * float(s2))
    except Exception:
        return None

def parse_percent(s):
    if s is None:
        return None
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*%", str(s))
    return float(m.group(1)) if m else None

class HTTP:
    def __init__(self, timeout=30, sleep=0.25, max_retries=5, backoff=1.7):
        self.timeout = timeout
        self.sleep = sleep
        self.max_retries = max_retries
        self.backoff = backoff
        self.s = requests.Session()
        self.s.headers.update({
            "User-Agent": "Mozilla/5.0 (compatible; research; +requests)"
        })

    def get_text(self, url, params=None):
        last = None
        for i in range(self.max_retries):
            try:
                r = self.s.get(url, params=params, timeout=self.timeout)
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep((self.backoff ** i) + 0.2)
                    continue
                r.raise_for_status()
                if self.sleep:
                    time.sleep(self.sleep)
                return r.text
            except Exception as e:
                last = e
                time.sleep((self.backoff ** i) + 0.2)
        raise last

def extract_lines(html: str):
    soup = BeautifulSoup(html, "lxml")
    lines = [ln.strip() for ln in soup.get_text("\n").splitlines() if ln.strip()]
    return lines

def parse_team_summary(team_html: str, team_name: str, team_url: str):
    # team page has: Team Rank / Total Followers / Average Followers / Players :contentReference[oaicite:2]{index=2}
    lines = extract_lines(team_html)

    def get_value_after(label):
        # label line then value in next few lines
        for idx, ln in enumerate(lines):
            if ln.strip().lower() == label.lower():
                for j in range(1, 5):
                    v = lines[idx + j] if idx + j < len(lines) else None
                    if v and v.lower() not in {"among all nba teams", "combined team following", "per player", "on instagram"}:
                        return v
        return None

    team_rank_raw = get_value_after("Team Rank")
    total_raw = get_value_after("Total Followers")
    avg_raw = get_value_after("Average Followers")
    players_raw = get_value_after("Players")

    return {
        "team_name": team_name,
        "team_rank": parse_human_number(str(team_rank_raw).lstrip("#")) if team_rank_raw else None,
        "total_followers": parse_human_number(total_raw) if total_raw else None,
        "average_followers": parse_human_number(avg_raw) if avg_raw else None,
        "players_count": parse_human_number(players_raw) if players_raw else None,
        "source_team_url": team_url,
    }

def parse_team_roster_table(team_html: str):
    soup = BeautifulSoup(team_html, "lxml")

    # Find the correct table by headers containing Player + Followers
    target_table = None
    for tbl in soup.find_all("table"):
        headers = [th.get_text(strip=True) for th in tbl.find_all("th")]
        hset = {h.lower() for h in headers}
        if ("player" in hset) and ("followers" in hset):
            target_table = tbl
            break

    if target_table is None:
        raise RuntimeError("找不到包含 Player/Followers 的表格。页面结构可能变了。")

    rows = []
    tbody = target_table.find("tbody")
    trs = tbody.find_all("tr") if tbody else target_table.find_all("tr")

    for tr in trs:
        tds = tr.find_all("td")
        if not tds:
            continue

        # expected 7 columns: Team Rank, NBA Rank, Player(link), Followers, Position, Height, Weight :contentReference[oaicite:3]{index=3}
        cols = [td.get_text(" ", strip=True) for td in tds]
        while len(cols) < 7:
            cols.append(None)

        team_rank = cols[0]
        nba_rank = cols[1]
        player_cell = tds[2]
        a = player_cell.find("a", href=True)
        player_name = a.get_text(strip=True) if a else cols[2]
        player_url = urljoin(BASE, a["href"]) if a else None

        followers = parse_human_number(cols[3])
        position = cols[4]
        height = cols[5]
        weight = cols[6]

        rows.append({
            "team_rank_in_team": parse_human_number(str(team_rank).lstrip("#")) if team_rank else None,
            "nba_rank_on_team_page": parse_human_number(str(nba_rank).lstrip("#")) if nba_rank else None,
            "player_name": player_name,
            "followers_on_team_page": followers,
            "position_on_team_page": position,
            "height_on_team_page": height,
            "weight_on_team_page": weight,
            "player_url": player_url,
        })

    df = pd.DataFrame(rows)
    return df

def parse_player_page(player_html: str):
    # player page includes: NBA Rank, Followers, Top Percentile, Bio, Growth Trends, Next Milestone, Gains/Drops :contentReference[oaicite:4]{index=4}
    lines = extract_lines(player_html)
    text = "\n".join(lines)

    # Name: "#  Stephen Curry"
    name = None
    m = re.search(r"#\s{0,2}([A-Za-z\.\-\' ]{2,})\n", text)
    if m:
        name = m.group(1).strip()

    # team + position appears like "Golden State Warriors  PG"
    team_name = None
    pos = None
    for ln in lines[:30]:
        m2 = re.search(r"\b(PG|SG|SF|PF|C|G|F)\b", ln)
        if m2 and "warriors" in ln.lower():
            pos = m2.group(1)
            team_name = ln.replace(pos, "").strip()
            break

    nba_rank = None
    m = re.search(r"#\s*(\d+)\s*NBA Rank", text, re.IGNORECASE)
    if m:
        nba_rank = int(m.group(1))

    followers = None
    m = re.search(r"(\d+(?:\.\d+)?\s*[MK]?)\s*Followers", text, re.IGNORECASE)
    if m:
        followers = parse_human_number(m.group(1))

    top_percentile = None
    m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*Top Percentile", text, re.IGNORECASE)
    if m:
        top_percentile = float(m.group(1))

    def value_after(label):
        for i, ln in enumerate(lines):
            if ln.lower() == label.lower():
                return lines[i + 1] if i + 1 < len(lines) else None
        return None

    height = value_after("Height")
    weight = value_after("Weight")
    birthplace = value_after("Birthplace")
    country = value_after("Country")

    # Growth Trends
    def block_after(marker, k=6):
        for i, ln in enumerate(lines):
            if ln.lower() == marker.lower():
                return lines[i + 1:i + 1 + k]
        return []

    g48 = block_after("48 Hours", 4)
    g7 = block_after("7 Days", 4)

    growth_48h_pct = parse_percent(g48[0]) if len(g48) > 0 else None
    growth_48h_abs = parse_human_number(g48[1]) if len(g48) > 1 else None
    growth_7d_pct = parse_percent(g7[0]) if len(g7) > 0 else None
    growth_7d_abs = parse_human_number(g7[1]) if len(g7) > 1 else None

    # Next Milestone
    mil = block_after("Next Milestone", 12)
    milestone_target = parse_human_number(mil[0]) if len(mil) > 0 else None
    milestone_progress = None
    milestone_remaining = None
    for ln in mil:
        if "Progress" in ln:
            milestone_progress = parse_percent(ln)
    for i in range(len(mil) - 1):
        if mil[i + 1].lower() == "followers to go":
            milestone_remaining = parse_human_number(mil[i])
            break

    # Biggest Gains / Drops (pairs of delta + "followers gained/lost" + date)
    def parse_events(section_title, kind):
        evs = []
        # find section start
        start = None
        for i, ln in enumerate(lines):
            if ln.lower() == section_title.lower():
                start = i + 1
                break
        if start is None:
            return evs
        chunk = lines[start:start + 30]
        i = 0
        while i + 2 < len(chunk):
            delta, mid, date = chunk[i], chunk[i + 1], chunk[i + 2]
            if re.match(r"^[\+\-]\d", delta) and "followers" in mid.lower():
                evs.append({"event_kind": kind, "delta_followers": parse_human_number(delta), "date": date})
                i += 3
            else:
                i += 1
        return evs

    gains = parse_events("Biggest Gains", "gain")
    drops = parse_events("Biggest Drops", "drop")

    return {
        "page_player_name": name,
        "page_team_name": team_name,
        "page_position": pos,
        "page_followers": followers,
        "page_nba_rank": nba_rank,
        "page_top_percentile": top_percentile,
        "page_height": height,
        "page_weight": weight,
        "page_birthplace": birthplace,
        "page_country": country,
        "page_growth_48h_pct": growth_48h_pct,
        "page_growth_48h_abs": growth_48h_abs,
        "page_growth_7d_pct": growth_7d_pct,
        "page_growth_7d_abs": growth_7d_abs,
        "page_milestone_target": milestone_target,
        "page_milestone_progress_pct": milestone_progress,
        "page_milestone_remaining": milestone_remaining,
        "events_gains": gains,
        "events_drops": drops,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default="Golden State Warriors")
    ap.add_argument("--out_dir", default="out_pop")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--sleep", type=float, default=0.25)
    ap.add_argument("--max_players", type=int, default=0)
    ap.add_argument("--save_html", action="store_true", help="保存抓到的HTML用于排查，但不打印到控制台")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.save_html:
        os.makedirs(os.path.join(args.out_dir, "_html"), exist_ok=True)

    http = HTTP(timeout=args.timeout, sleep=args.sleep)

    team_url = urljoin(BASE, f"team.php?team={quote_plus(args.team)}")
    team_html = http.get_text(team_url)
    if args.save_html:
        with open(os.path.join(args.out_dir, "_html", "team.html"), "w", encoding="utf-8") as f:
            f.write(team_html)

    team_summary = parse_team_summary(team_html, args.team, team_url)
    roster_df = parse_team_roster_table(team_html)

    if args.max_players and args.max_players > 0:
        roster_df = roster_df.head(args.max_players).copy()

    players_rows = []
    events_rows = []

    for _, r in tqdm(roster_df.iterrows(), total=len(roster_df), desc="players"):
        purl = r.get("player_url")
        if not purl or not isinstance(purl, str):
            continue
        html = http.get_text(purl)
        if args.save_html:
            pid = re.sub(r"[^0-9A-Za-z]+", "_", str(r.get("player_name", "player")))
            with open(os.path.join(args.out_dir, "_html", f"{pid}.html"), "w", encoding="utf-8") as f:
                f.write(html)

        metrics = parse_player_page(html)

        row = {}
        row.update(team_summary)
        row.update({f"roster_{c}": r.get(c) for c in roster_df.columns})
        row.update({k: v for k, v in metrics.items() if not k.startswith("events_")})
        players_rows.append(row)

        for ev in (metrics.get("events_gains") or []) + (metrics.get("events_drops") or []):
            events_rows.append({
                "player_name": r.get("player_name"),
                "player_url": purl,
                **ev
            })

    # Self-check
    if len(players_rows) == 0:
        raise RuntimeError("0 个球员抓取成功：请检查网络/是否被拦截/页面结构是否变化（建议加 --save_html 看 team.html）")

    pd.DataFrame([team_summary]).to_csv(os.path.join(args.out_dir, "gsw_team.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(players_rows).to_csv(os.path.join(args.out_dir, "gsw_players.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(events_rows).to_csv(os.path.join(args.out_dir, "gsw_gains_drops.csv"), index=False, encoding="utf-8-sig")

    print(f"[OK] team={args.team} players={len(players_rows)} events={len(events_rows)} out_dir={args.out_dir}")

if __name__ == "__main__":
    main()
