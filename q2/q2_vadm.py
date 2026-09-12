# -*- coding: utf-8 -*-
"""
Q2 (VADM) - Fixed & Robust Version

Fixes included:
1) Pandas: replaced deprecated/removed fillna(method="ffill") with ffill().
2) ID alignment: normalize game_id across ALL tables to string keys to prevent
   empty joins/mappings (int vs str mismatch -> no matches).

Run (PowerShell):
  cd D:\2026meisai\zhengsai\q2
  python .\q2_vadm.py

Optional environment overrides:
  $env:Q2_DATA_ROOT="D:\2026meisai\zhengsai\q2"
  $env:Q2_TARGET_SEASON="2025-26"
  $env:Q2_CUTOFF_DATE="2026-01-31"   # optional

Dependencies:
  pip install -U pandas numpy matplotlib statsmodels scikit-learn
"""

from __future__ import annotations

import os
import re
import json
import math
import warnings
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, roc_curve


# =========================================================
# 0) CONFIG (defaults are safe: root = script directory)
# =========================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("Q2_DATA_ROOT", SCRIPT_DIR)

OUTPUT_DIR = os.path.join(DATA_ROOT, "_outputs_q2_vadm")

TARGET_SEASON = os.environ.get("Q2_TARGET_SEASON", "2025-26")

# If set, use as the cutoff date; else infer from last completed game
HARD_CUTOFF_DATE = os.environ.get("Q2_CUTOFF_DATE", "").strip() or None

ROSTER_TOPN = 10
TEAMINDEX_ROLLING_N = 10
ATTENDANCE_SCALE = 1e-3  # persons -> thousands

# ability stability controls (prevents 1-minute games exploding per36)
MIN_MINUTES_FOR_ABILITY = 80.0
MIN_GAMES_FOR_ABILITY = 3

# optional user files
CANDIDATES_CSV = os.path.join(DATA_ROOT, "candidates.csv")
SALARY_INPUTS_CSV = os.path.join(DATA_ROOT, "salary_inputs.csv")
MODEL_CONFIG_JSON = os.path.join(DATA_ROOT, "model_config.json")

DEFAULT_ETA1 = 1.0
DEFAULT_PRICE_BASE = 120.0
DEFAULT_LAMBDA_RISK = 1.0
DEFAULT_CAP_USD = 141_000_000.0


# =========================================================
# 1) UTILITIES
# =========================================================
def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def read_csv_safely(path: str, **kwargs) -> pd.DataFrame:
    encodings = ["utf-8-sig", "utf-8", "latin1"]
    last_err = None
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False, **kwargs)
            df.columns = [str(c).strip() for c in df.columns]
            df = df.loc[:, [c for c in df.columns if not str(c).lower().startswith("unnamed")]]
            return df
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to read CSV: {path}\nLast error: {last_err}")


def normalize_id_series(s: pd.Series) -> pd.Series:
    """
    Convert IDs (int/float/str) to a canonical string key WITHOUT trailing .0,
    and with whitespace stripped.
    """
    s2 = s.astype(str).str.strip()
    # remove trailing ".0" that happens when numbers are read as float
    s2 = s2.str.replace(r"\.0$", "", regex=True)
    return s2


def canonical_key(name: str) -> str:
    if name is None:
        return ""
    s = str(name).replace("_", " ").lower()
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_money_usd(x) -> float:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none", "null", "-"}:
        return np.nan
    s = s.replace("$", "").replace(",", "").replace("USD", "").strip()
    s = re.sub(r"[^\d\.\-]", "", s)
    try:
        return float(s)
    except Exception:
        return np.nan


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -60, 60)
    return 1.0 / (1.0 + np.exp(-z))


def set_plot_style_times_new_roman() -> None:
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False

    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


# =========================================================
# 2) DATA LOADING
# =========================================================
@dataclass
class DataBundle:
    games: pd.DataFrame
    schedule: pd.DataFrame
    team_totals: pd.DataFrame
    player_box: pd.DataFrame
    wiki_daily: pd.DataFrame
    transactions: pd.DataFrame
    salaries_spotrac: Optional[pd.DataFrame] = None
    gsw_players_social: Optional[pd.DataFrame] = None


def load_data(root: str) -> DataBundle:
    # required
    paths_required = {
        "games": os.path.join(root, "games.csv"),
        "schedule": os.path.join(root, "schedule_full.csv"),
        "team_totals": os.path.join(root, "team_totals_boxscore.csv"),
        "player_box": os.path.join(root, "player_boxscores.csv"),
        "wiki_daily": os.path.join(root, "wiki_pageviews_daily.csv"),
        "transactions": os.path.join(root, "nba_player_movement_all.csv"),
    }
    for k, p in paths_required.items():
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing required file: {p}")

    # optional
    path_spotrac = os.path.join(root, "salaries_spotrac.csv")
    path_gsw_players = os.path.join(root, "gsw_players.csv")

    games = read_csv_safely(paths_required["games"])
    schedule = read_csv_safely(paths_required["schedule"])
    team_totals = read_csv_safely(paths_required["team_totals"])
    player_box = read_csv_safely(paths_required["player_box"])
    wiki_daily = read_csv_safely(paths_required["wiki_daily"])
    transactions = read_csv_safely(paths_required["transactions"])

    salaries_spotrac = read_csv_safely(path_spotrac) if os.path.exists(path_spotrac) else None
    gsw_players_social = read_csv_safely(path_gsw_players) if os.path.exists(path_gsw_players) else None

    # ----- CRITICAL FIX: normalize game_id everywhere -----
    for df, col in [
        (games, "game_id"),
        (schedule, "game_id"),
        (team_totals, "game_id"),
        (player_box, "game_id"),
    ]:
        if col in df.columns:
            df[col] = normalize_id_series(df[col])

    # also normalize tricodes where relevant
    for df, col in [
        (games, "home_tricode"),
        (games, "away_tricode"),
        (games, "team_tricode"),
        (schedule, "home_tricode"),
        (schedule, "visitor_tricode"),
        (team_totals, "team_tricode"),
        (player_box, "team_tricode"),
    ]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper()

    return DataBundle(
        games=games,
        schedule=schedule,
        team_totals=team_totals,
        player_box=player_box,
        wiki_daily=wiki_daily,
        transactions=transactions,
        salaries_spotrac=salaries_spotrac,
        gsw_players_social=gsw_players_social,
    )


# =========================================================
# 3) FEATURE ENGINEERING
# =========================================================
def prep_schedule(schedule: pd.DataFrame) -> pd.DataFrame:
    df = schedule.copy()

    if "game_date" not in df.columns:
        raise ValueError("schedule_full.csv must contain 'game_date'")

    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce")
    df["season"] = df.get("season", "").astype(str).str.strip()

    # GSW detection
    df["home_tricode"] = df.get("home_tricode", "").astype(str).str.upper()
    df["visitor_tricode"] = df.get("visitor_tricode", "").astype(str).str.upper()

    df["is_gsw_game"] = (df["home_tricode"] == "GSW") | (df["visitor_tricode"] == "GSW")
    df["gsw_is_home"] = np.where(df["home_tricode"] == "GSW", 1, 0)
    df["opponent_tricode"] = np.where(df["home_tricode"] == "GSW", df["visitor_tricode"], df["home_tricode"])

    df["is_weekend"] = df["game_date"].dt.weekday.isin([5, 6]).astype(int)
    return df


def build_team_index(team_totals: pd.DataFrame, schedule: pd.DataFrame, rolling_n: int = 10) -> pd.DataFrame:
    """
    Rolling team strength proxy per team per game:
      net_points = points - opp_points
      team_index = rolling mean of net_points (past games only)
    """
    tt = team_totals.copy()
    sch = schedule[["game_id", "season", "game_date"]].copy()

    for c in ["game_id", "team_tricode", "points"]:
        if c not in tt.columns:
            raise ValueError(f"team_totals_boxscore.csv missing column: {c}")

    tt["points"] = pd.to_numeric(tt["points"], errors="coerce")

    # attach date/season
    tt = tt.merge(sch, on="game_id", how="left")
    tt["game_date"] = pd.to_datetime(tt["game_date"], errors="coerce")

    # opponent points via self-merge on (game_id) then filter team != opp
    opp = tt[["game_id", "team_tricode", "points"]].rename(
        columns={"team_tricode": "opp_tricode", "points": "opp_points"}
    )
    merged = tt.merge(opp, on="game_id", how="left")
    merged = merged[merged["team_tricode"] != merged["opp_tricode"]].copy()

    merged["opp_points"] = pd.to_numeric(merged["opp_points"], errors="coerce")
    merged["net_points"] = merged["points"] - merged["opp_points"]

    merged.sort_values(["team_tricode", "game_date"], inplace=True)

    # rolling mean on past games only: shift(1)
    merged["team_index"] = (
        merged.groupby("team_tricode")["net_points"]
        .transform(lambda s: s.shift(1).rolling(rolling_n, min_periods=3).mean())
    )

    # forward-fill within team, then default 0
    merged["team_index"] = merged.groupby("team_tricode")["team_index"].transform(lambda s: s.ffill())
    merged["team_index"] = merged["team_index"].fillna(0.0)

    out = merged[["season", "game_id", "game_date", "team_tricode", "team_index", "net_points"]].copy()
    return out


def compute_rest_pressure_from_dates(df_games: pd.DataFrame) -> pd.DataFrame:
    """
    Compute rest_days / b2b / Q_g per season for a game list that already has:
      - season
      - game_id
      - game_date (datetime)
    """
    df = df_games[["season", "game_id", "game_date"]].copy()
    df = df[df["game_date"].notna()].copy()
    df.sort_values(["season", "game_date"], inplace=True)

    df["rest_days"] = df.groupby("season")["game_date"].diff().dt.days
    df["rest_days"] = df["rest_days"].fillna(2).clip(lower=0)
    df["is_b2b"] = (df["rest_days"] <= 1).astype(int)

    # same deterministic proxy as before
    df["Q_g"] = 0.25 * (df["rest_days"] - 2.0) - 1.0 * df["is_b2b"]

    return df[["season", "game_id", "rest_days", "is_b2b", "Q_g"]]


def build_wiki_popularity(wiki_daily: pd.DataFrame, lookback_days: int = 180) -> Dict[str, float]:
    w = wiki_daily.copy()
    for c in ["date", "article", "views"]:
        if c not in w.columns:
            raise ValueError("wiki_pageviews_daily.csv must contain columns: date, article, views")

    w["date"] = pd.to_datetime(w["date"], errors="coerce")
    w["views"] = pd.to_numeric(w["views"], errors="coerce").fillna(0.0)

    anchor = w["date"].max()
    if pd.isna(anchor):
        anchor = pd.Timestamp.today()
    start = anchor - pd.Timedelta(days=lookback_days)

    w = w[(w["date"] >= start) & (w["date"] <= anchor)].copy()
    article_views = w.groupby("article", as_index=False)["views"].sum()
    article_views["pop"] = np.log1p(article_views["views"])

    pop_key: Dict[str, float] = {}
    for _, r in article_views.iterrows():
        k = canonical_key(r["article"])
        pop_key[k] = max(pop_key.get(k, 0.0), float(r["pop"]))
    return pop_key


def match_popularity(pop_key: Dict[str, float], name: str) -> float:
    k = canonical_key(name)
    return float(pop_key.get(k, 0.0))


def make_team_name_map(schedule: pd.DataFrame) -> Dict[str, str]:
    rows = []
    if "home_tricode" in schedule.columns and "home_team_name" in schedule.columns:
        rows.append(
            schedule[["home_tricode", "home_team_name"]]
            .rename(columns={"home_tricode": "tricode", "home_team_name": "name"})
        )
    if "visitor_tricode" in schedule.columns and "visitor_team_name" in schedule.columns:
        rows.append(
            schedule[["visitor_tricode", "visitor_team_name"]]
            .rename(columns={"visitor_tricode": "tricode", "visitor_team_name": "name"})
        )
    if not rows:
        return {}

    df = pd.concat(rows, ignore_index=True)
    df["tricode"] = df["tricode"].astype(str).str.upper()
    df["name"] = df["name"].astype(str)

    out = {}
    for tri, sub in df.groupby("tricode"):
        out[tri] = sub["name"].value_counts().index[0]
    return out


def build_player_ability_overall(player_box: pd.DataFrame) -> pd.DataFrame:
    """
    Ability proxy from player boxscores across all rows:
      impact_per36 = linear boxscore impact / minutes * 36
    Then aggregate by player_name and z-score normalize.
    Filter low-minute / low-game players for stability.
    """
    pb = player_box.copy()
    for c in ["player_name", "minutes"]:
        if c not in pb.columns:
            raise ValueError(f"player_boxscores.csv missing column: {c}")

    pb["player_name"] = pb["player_name"].astype(str)

    # played flag
    if "played" in pb.columns:
        pb["played_flag"] = pd.to_numeric(pb["played"], errors="coerce").fillna(0).astype(int)
    else:
        pb["minutes"] = pd.to_numeric(pb["minutes"], errors="coerce").fillna(0.0)
        pb["played_flag"] = (pb["minutes"] > 0).astype(int)

    pb["minutes"] = pd.to_numeric(pb["minutes"], errors="coerce").fillna(0.0)

    def col_num(name: str) -> pd.Series:
        return pd.to_numeric(pb[name], errors="coerce").fillna(0.0) if name in pb.columns else pd.Series(0.0, index=pb.index)

    pts = col_num("points")
    ast = col_num("assists")
    reb = col_num("rebounds_total")
    stl = col_num("steals")
    blk = col_num("blocks")
    tov = col_num("turnovers")
    pf  = col_num("fouls_personal")
    pm  = col_num("plus_minus") if "plus_minus" in pb.columns else pd.Series(0.0, index=pb.index)

    pb["impact"] = (
        1.00 * pts +
        0.70 * reb +
        0.90 * ast +
        1.20 * stl +
        1.20 * blk -
        1.00 * tov -
        0.40 * pf +
        0.10 * pm
    )
    pb["impact_per36"] = np.where(pb["minutes"] > 0, pb["impact"] / pb["minutes"] * 36.0, np.nan)

    g = pb[pb["played_flag"] == 1].groupby("player_name", as_index=False).agg(
        ability=("impact_per36", "mean"),
        minutes_total=("minutes", "sum"),
        games_played=("played_flag", "sum"),
    )

    # stability filters
    g = g[(g["minutes_total"] >= MIN_MINUTES_FOR_ABILITY) & (g["games_played"] >= MIN_GAMES_FOR_ABILITY)].copy()

    mu = g["ability"].mean()
    sd = g["ability"].std(ddof=0)
    if not np.isfinite(sd) or sd < 1e-9:
        sd = 1.0
    g["ability_z"] = (g["ability"] - mu) / sd
    return g


def build_player_risk(player_box: pd.DataFrame, season: str, schedule: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Risk = 1 - played_rate within a season.
    If schedule is provided, we map game_id -> season; else use player_box['season'] if exists.
    """
    pb = player_box.copy()

    # attach season
    if schedule is not None and "season" in schedule.columns:
        gid_to_season = schedule.set_index("game_id")["season"].to_dict()
        pb["season"] = pb["game_id"].map(gid_to_season)
    elif "season" in pb.columns:
        pb["season"] = pb["season"].astype(str)
    else:
        pb["season"] = ""

    pb = pb[pb["season"].astype(str) == season].copy()

    if "played" in pb.columns:
        pb["played_flag"] = pd.to_numeric(pb["played"], errors="coerce").fillna(0).astype(int)
    else:
        pb["minutes"] = pd.to_numeric(pb.get("minutes", 0), errors="coerce").fillna(0.0)
        pb["played_flag"] = (pb["minutes"] > 0).astype(int)

    pb["player_name"] = pb["player_name"].astype(str)

    g = pb.groupby("player_name", as_index=False).agg(
        eligible_games=("game_id", "nunique"),
        played_games=("played_flag", "sum")
    )
    g["played_rate"] = np.where(g["eligible_games"] > 0, g["played_games"] / g["eligible_games"], 0.0)
    g["risk"] = (1.0 - g["played_rate"]).clip(0.0, 1.0)
    return g


# =========================================================
# 4) MODEL FITTING
# =========================================================
@dataclass
class WinModel:
    beta: pd.Series
    fit_summary: str
    auc: float


@dataclass
class AttendModel:
    gamma: pd.Series
    fit_summary: str
    r2: float


def fit_win_model(df: pd.DataFrame) -> WinModel:
    """
    Logit: win ~ const + S_game + Q_g + OppStrength
    """
    need = ["win", "S_game", "Q_g", "OppStrength"]
    use = df.dropna(subset=need).copy()
    if len(use) < 26:
        raise RuntimeError(f"Not enough training rows for win model: {len(use)} (need >= 30)")

    y = use["win"].astype(int)
    X = sm.add_constant(use[["S_game", "Q_g", "OppStrength"]].astype(float), has_constant="add")

    res = sm.Logit(y, X).fit(disp=False, maxiter=300)
    p = res.predict(X)
    auc = roc_auc_score(y, p)
    return WinModel(beta=res.params, fit_summary=str(res.summary()), auc=float(auc))


def fit_attendance_model(df_home: pd.DataFrame) -> AttendModel:
    """
    OLS log-linear: log(attendance) ~ const + p_hat + Star_g + is_weekend + OppPop
    """
    need = ["attendance", "p_hat", "Star_g", "is_weekend", "OppPop"]
    use = df_home.dropna(subset=need).copy()
    use = use[use["attendance"].astype(float) > 0].copy()
    if len(use) < 27:
        raise RuntimeError(f"Not enough training rows for attendance model: {len(use)} (need >= 27)")

    y = np.log(use["attendance"].astype(float))
    X = sm.add_constant(use[["p_hat", "Star_g", "is_weekend", "OppPop"]].astype(float), has_constant="add")

    res = sm.OLS(y, X).fit()
    return AttendModel(gamma=res.params, fit_summary=str(res.summary()), r2=float(res.rsquared))


# =========================================================
# 5) CANDIDATES & CONFIG
# =========================================================
def load_candidates(transactions: pd.DataFrame) -> pd.DataFrame:
    if os.path.exists(CANDIDATES_CSV):
        c = read_csv_safely(CANDIDATES_CSV)
        if "player_name" not in c.columns or "channel" not in c.columns:
            raise ValueError("candidates.csv must contain columns: player_name, channel")
        c = c[["player_name", "channel"]].copy()
        c["player_name"] = c["player_name"].astype(str)
        c["channel"] = c["channel"].astype(str).str.lower().str.strip()
        return c.drop_duplicates(subset=["player_name"], keep="first").copy()

    # auto build from nba_player_movement_all.csv
    tx = transactions.copy()

    if "TRANSACTION_DATE" in tx.columns:
        tx["TRANSACTION_DATE"] = pd.to_datetime(tx["TRANSACTION_DATE"], errors="coerce")
    else:
        tx["TRANSACTION_DATE"] = pd.NaT

    name_col = None
    for col in ["PLAYER_SLUG", "PLAYER_NAME", "PLAYER", "PLAYER_ID"]:
        if col in tx.columns:
            name_col = col
            break
    if name_col is None:
        raise ValueError("transactions file has no player identifier column")

    def slug_to_name(s: str) -> str:
        s = str(s).replace("-", " ").replace("_", " ")
        s = re.sub(r"\s+", " ", s).strip()
        return s.title()

    tx["player_name"] = tx[name_col].apply(slug_to_name)

    def map_channel(ttype: str) -> str:
        s = str(ttype).lower()
        if "draft" in s:
            return "draft"
        if "sign" in s or "waive" in s or "release" in s or "free agent" in s:
            return "fa"
        if "trade" in s:
            return "trade"
        return "trade"

    ttype_col = "Transaction_Type" if "Transaction_Type" in tx.columns else ("TRANSACTION_TYPE" if "TRANSACTION_TYPE" in tx.columns else None)
    if ttype_col is None:
        tx["channel"] = "trade"
    else:
        tx["channel"] = tx[ttype_col].apply(map_channel)

    tx.sort_values("TRANSACTION_DATE", ascending=False, inplace=True)
    last = tx.groupby("player_name", as_index=False).head(1)[["player_name", "channel"]].copy()

    # keep pool size reasonable
    return last.head(250)


def load_salary_inputs() -> Dict[str, float]:
    if os.path.exists(SALARY_INPUTS_CSV):
        s = read_csv_safely(SALARY_INPUTS_CSV)
        if "player_name" not in s.columns or "salary_usd" not in s.columns:
            raise ValueError("salary_inputs.csv must contain columns: player_name, salary_usd")
        s["player_name"] = s["player_name"].astype(str)
        s["salary_usd"] = s["salary_usd"].apply(parse_money_usd)
        return dict(zip(s["player_name"], s["salary_usd"].fillna(0.0).astype(float)))

    # create template
    tmpl = pd.DataFrame({"player_name": ["Example Player"], "salary_usd": [10_000_000]})
    tmpl.to_csv(SALARY_INPUTS_CSV, index=False, encoding="utf-8-sig")
    print(f"[Info] salary_inputs.csv not found -> template created at: {SALARY_INPUTS_CSV}")
    return {}


def load_model_config() -> Dict[str, float]:
    cfg = {}
    if os.path.exists(MODEL_CONFIG_JSON):
        with open(MODEL_CONFIG_JSON, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    return {
        "eta1": float(cfg.get("eta1", DEFAULT_ETA1)),
        "price_base": float(cfg.get("price_base", DEFAULT_PRICE_BASE)),
        "lambda_risk": float(cfg.get("lambda_risk", DEFAULT_LAMBDA_RISK)),
        "cap_usd": float(cfg.get("cap_usd", DEFAULT_CAP_USD)),
    }


# =========================================================
# 6) MAIN
# =========================================================
def main() -> None:
    warnings.filterwarnings("ignore")

    ensure_dir(OUTPUT_DIR)
    set_plot_style_times_new_roman()

    data = load_data(DATA_ROOT)
    schedule = prep_schedule(data.schedule)

    # -------------------------
    # TeamIndex (all teams)
    # -------------------------
    team_index = build_team_index(data.team_totals, schedule, rolling_n=TEAMINDEX_ROLLING_N)
    team_index.to_csv(os.path.join(OUTPUT_DIR, "team_index_by_game.csv"), index=False, encoding="utf-8-sig")
    print("\n[Table] team_index_by_game (head):")
    print(team_index.head(10).to_string(index=False))

    # -------------------------
    # Games (GSW) from games.csv
    # -------------------------
    games = data.games.copy()
    games["season"] = games.get("season", "").astype(str).str.strip()
    games["team_tricode"] = games.get("team_tricode", "").astype(str).str.upper()

    # only keep GSW rows (games.csv should be gsw anyway, but be safe)
    games = games[games["team_tricode"] == "GSW"].copy()

    # parse datetime from game_time_utc (preferred, avoids schedule mapping failures)
    if "game_time_utc" in games.columns:
        games["game_dt"] = pd.to_datetime(games["game_time_utc"], errors="coerce", utc=True)
        games["game_date"] = games["game_dt"].dt.tz_convert(None)  # drop tz
    else:
        # fallback: merge schedule date
        games = games.merge(schedule[["game_id", "game_date"]], on="game_id", how="left")

    games["game_date"] = pd.to_datetime(games["game_date"], errors="coerce")

    # opponent tricode
    if "opponent_tricode" not in games.columns:
        games["is_home"] = pd.to_numeric(games.get("is_home", 0), errors="coerce").fillna(0).astype(int)
        games["home_tricode"] = games.get("home_tricode", "").astype(str).str.upper()
        games["away_tricode"] = games.get("away_tricode", "").astype(str).str.upper()
        games["opponent_tricode"] = np.where(games["is_home"] == 1, games["away_tricode"], games["home_tricode"])
    games["opponent_tricode"] = games["opponent_tricode"].astype(str).str.upper()

    # win label
    if "gsw_win" in games.columns:
        games["win"] = pd.to_numeric(games["gsw_win"], errors="coerce")
    else:
        games["gsw_score"] = pd.to_numeric(games.get("gsw_score", np.nan), errors="coerce")
        games["opp_score"] = pd.to_numeric(games.get("opp_score", np.nan), errors="coerce")
        games["win"] = (games["gsw_score"] > games["opp_score"]).astype(int)

    # attendance
    games["attendance"] = pd.to_numeric(games.get("attendance", np.nan), errors="coerce")

    # weekend
    games["is_weekend"] = games["game_date"].dt.weekday.isin([5, 6]).astype(int)

    # -------------------------
    # Rest pressure Q_g based on actual game dates (GSW only)
    # -------------------------
    q_df = compute_rest_pressure_from_dates(games[["season", "game_id", "game_date"]].copy())
    games = games.merge(q_df[["season", "game_id", "Q_g", "rest_days", "is_b2b"]], on=["season", "game_id"], how="left")
    games["Q_g"] = games["Q_g"].fillna(0.0)

    # -------------------------
    # OppStrength from TeamIndex
    # -------------------------
    ti = team_index.copy()
    ti["team_tricode"] = ti["team_tricode"].astype(str).str.upper()

    opp_ti = ti[["game_id", "team_tricode", "team_index"]].rename(
        columns={"team_tricode": "opponent_tricode", "team_index": "OppStrength"}
    )
    games = games.merge(opp_ti, on=["game_id", "opponent_tricode"], how="left")
    games["OppStrength"] = games["OppStrength"].fillna(0.0)

    # -------------------------
    # Player ability (overall) + per-game S_game, Star_g (GSW only)
    # -------------------------
    ability_all = build_player_ability_overall(data.player_box)
    ability_all.to_csv(os.path.join(OUTPUT_DIR, "player_ability_overall.csv"), index=False, encoding="utf-8-sig")

    ab_map = dict(zip(ability_all["player_name"].astype(str), ability_all["ability_z"].astype(float)))

    pop_key = build_wiki_popularity(data.wiki_daily, lookback_days=180)
    team_name_map = make_team_name_map(schedule)

    pb = data.player_box.copy()
    pb["player_name"] = pb["player_name"].astype(str)
    pb["team_tricode"] = pb.get("team_tricode", "").astype(str).str.upper()

    # played flag
    if "played" in pb.columns:
        pb["played_flag"] = pd.to_numeric(pb["played"], errors="coerce").fillna(0).astype(int)
    else:
        pb["minutes"] = pd.to_numeric(pb.get("minutes", 0), errors="coerce").fillna(0.0)
        pb["played_flag"] = (pb["minutes"] > 0).astype(int)

    # only GSW players for game-level sums
    pb_gsw = pb[pb["team_tricode"] == "GSW"].copy()
    pb_gsw["ability_z"] = pb_gsw["player_name"].map(ab_map).fillna(0.0)
    pb_gsw["pop"] = pb_gsw["player_name"].apply(lambda x: match_popularity(pop_key, x))
    pb_gsw["star_component"] = pb_gsw["pop"] * pb_gsw["played_flag"]

    s_game = pb_gsw[pb_gsw["played_flag"] == 1].groupby("game_id", as_index=False)["ability_z"].sum().rename(columns={"ability_z": "S_game"})
    star_game = pb_gsw.groupby("game_id", as_index=False)["star_component"].sum().rename(columns={"star_component": "Star_g"})

    games = games.merge(s_game, on="game_id", how="left")
    games = games.merge(star_game, on="game_id", how="left")
    games["S_game"] = games["S_game"].fillna(0.0)
    games["Star_g"] = games["Star_g"].fillna(0.0)

    # OppPop
    def get_team_pop(tricode: str) -> float:
        tri = str(tricode).upper()
        name = team_name_map.get(tri, tri)
        return match_popularity(pop_key, name)

    games["OppPop"] = games["opponent_tricode"].apply(get_team_pop).astype(float)

    # -------------------------
    # Training sets (use all completed games we have)
    # -------------------------
    # completed indicator
    if "game_status_text" in games.columns:
        completed_mask = games["game_status_text"].astype(str).str.contains("Final", case=False, na=False)
    else:
        completed_mask = games["win"].notna()

    train = games[completed_mask & games["win"].notna() & games["game_date"].notna()].copy()

    # DEBUG guard: show mapping success
    print("\n[Debug] training rows after filters:", len(train))
    print("[Debug] non-null game_date:", int(games["game_date"].notna().sum()), " / total:", len(games))

    # -------------------------
    # Fit win model
    # -------------------------
    win_model = fit_win_model(train)
    print("\n========== WIN MODEL (Logit) ==========")
    print(win_model.fit_summary)
    print(f"[Metric] In-sample AUC = {win_model.auc:.4f}")

    win_coef = win_model.beta.reset_index()
    win_coef.columns = ["term", "beta"]
    win_coef.to_csv(os.path.join(OUTPUT_DIR, "win_model_coefficients.csv"), index=False, encoding="utf-8-sig")

    # ROC
    Xw = sm.add_constant(train[["S_game", "Q_g", "OppStrength"]].astype(float), has_constant="add")
    pw = sigmoid(np.dot(Xw.values, win_model.beta.values))
    fpr, tpr, _ = roc_curve(train["win"].astype(int).values, pw)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Win Model ROC Curve (GSW)")
    plt.tight_layout()
    roc_path = os.path.join(OUTPUT_DIR, "win_model_roc.png")
    plt.savefig(roc_path)
    print(f"[Saved] {roc_path}")

    # Predict p_hat for ALL games (for attendance model)
    X_all = sm.add_constant(games[["S_game", "Q_g", "OppStrength"]].astype(float), has_constant="add")
    games["p_hat"] = sigmoid(np.dot(X_all.values, win_model.beta.values))

    # -------------------------
    # Fit attendance model (home only)
    # -------------------------
    games["is_home"] = pd.to_numeric(games.get("is_home", 0), errors="coerce").fillna(0).astype(int)
    home_train = games[(games["is_home"] == 1) & completed_mask].copy()

    att_model = fit_attendance_model(home_train)
    print("\n========== ATTENDANCE MODEL (OLS log-linear) ==========")
    print(att_model.fit_summary)
    print(f"[Metric] R^2 = {att_model.r2:.4f}")

    att_coef = att_model.gamma.reset_index()
    att_coef.columns = ["term", "gamma"]
    att_coef.to_csv(os.path.join(OUTPUT_DIR, "attendance_model_coefficients.csv"), index=False, encoding="utf-8-sig")

    # Fit plot (pred vs actual)
    Xa = sm.add_constant(home_train[["p_hat", "Star_g", "is_weekend", "OppPop"]].astype(float), has_constant="add")
    logA_hat = np.dot(Xa.values, att_model.gamma.values)
    A_hat = np.exp(logA_hat)

    plt.figure(figsize=(7, 5))
    plt.scatter(home_train["attendance"].astype(float), A_hat, s=30, alpha=0.7)
    plt.xlabel("Actual Attendance")
    plt.ylabel("Predicted Attendance")
    plt.title("Attendance Model Fit (Home Games)")
    mn = float(min(home_train["attendance"].min(), A_hat.min()))
    mx = float(max(home_train["attendance"].max(), A_hat.max()))
    plt.plot([mn, mx], [mn, mx], linestyle="--", linewidth=1)
    plt.tight_layout()
    fit_path = os.path.join(OUTPUT_DIR, "attendance_fit_pred_vs_actual.png")
    plt.savefig(fit_path)
    print(f"[Saved] {fit_path}")

    # -------------------------
    # Future window games from schedule_full (regular season schedule)
    # -------------------------
    gsw_sched = schedule[(schedule["season"] == TARGET_SEASON) & (schedule["is_gsw_game"] == True)].copy()
    gsw_sched.sort_values("game_date", inplace=True)

    # cutoff
    if HARD_CUTOFF_DATE is not None:
        cutoff = pd.to_datetime(HARD_CUTOFF_DATE, errors="coerce")
    else:
        # last completed date in TARGET_SEASON
        done_target = train[train["season"] == TARGET_SEASON].copy()
        cutoff = done_target["game_date"].max()
    if pd.isna(cutoff):
        cutoff = gsw_sched["game_date"].min()

    print(f"\n[Info] TARGET_SEASON = {TARGET_SEASON}")
    print(f"[Info] Future window cutoff date = {cutoff.date() if pd.notna(cutoff) else cutoff}")

    future = gsw_sched[gsw_sched["game_date"] > cutoff].copy()

    # rest pressure for future schedule
    q_future = compute_rest_pressure_from_dates(future[["season", "game_id", "game_date"]].copy())
    future = future.merge(q_future, on=["season", "game_id"], how="left")
    future["Q_g"] = future["Q_g"].fillna(0.0)

    # OppStrength for future games:
    # Use team_index if game_id exists; otherwise approximate by latest known value for team <= date
    ti_ts = team_index.copy()
    ti_ts["game_date"] = pd.to_datetime(ti_ts["game_date"], errors="coerce")
    ti_ts.sort_values(["team_tricode", "game_date"], inplace=True)

    def latest_team_index(team: str, dt: pd.Timestamp) -> float:
        sub = ti_ts[ti_ts["team_tricode"] == str(team).upper()]
        sub = sub[sub["game_date"] <= dt]
        if sub.empty:
            return 0.0
        return float(sub.iloc[-1]["team_index"])

    future["OppStrength"] = future.apply(lambda r: latest_team_index(r["opponent_tricode"], r["game_date"]), axis=1)
    future["OppPop"] = future["opponent_tricode"].apply(get_team_pop).astype(float)
    future["is_weekend"] = future["game_date"].dt.weekday.isin([5, 6]).astype(int)
    future["is_home"] = future["gsw_is_home"].astype(int)

    # -------------------------
    # Baseline roster (Top minutes in TARGET_SEASON)
    # -------------------------
    # Map pb_gsw to season via schedule if possible
    gid_to_season = schedule.set_index("game_id")["season"].to_dict()
    pb_gsw["season"] = pb_gsw["game_id"].map(gid_to_season)
    pb_gsw_target = pb_gsw[pb_gsw["season"].astype(str) == TARGET_SEASON].copy()

    # if no season mapping available for some games, fall back to games.csv season for those game_ids
    if pb_gsw_target.empty:
        gid_to_season2 = games.set_index("game_id")["season"].to_dict()
        pb_gsw["season"] = pb_gsw["game_id"].map(gid_to_season2)
        pb_gsw_target = pb_gsw[pb_gsw["season"].astype(str) == TARGET_SEASON].copy()

    pb_gsw_target["minutes"] = pd.to_numeric(pb_gsw_target.get("minutes", 0), errors="coerce").fillna(0.0)
    mins = pb_gsw_target.groupby("player_name", as_index=False)["minutes"].sum().rename(columns={"minutes": "minutes_total"})
    mins.sort_values("minutes_total", ascending=False, inplace=True)
    roster = mins.head(ROSTER_TOPN)["player_name"].astype(str).tolist()

    # risk map for TARGET_SEASON
    risk_target = build_player_risk(data.player_box, TARGET_SEASON, schedule=schedule)
    risk_map = dict(zip(risk_target["player_name"].astype(str), risk_target["risk"].astype(float)))

    # baseline S_base and Star_base using expected availability (1 - risk)
    S_base = 0.0
    Star_base = 0.0
    for name in roster:
        avail = 1.0 - float(risk_map.get(name, 0.2))
        S_base += float(ab_map.get(name, 0.0)) * avail
        Star_base += float(match_popularity(pop_key, name)) * avail

    print("\n[Info] Baseline roster (Top by minutes):")
    print(roster)
    print(f"[Info] S_base = {S_base:.4f}, Star_base = {Star_base:.4f}")

    # baseline predictions for future games
    if not future.empty:
        z_base = (
            win_model.beta.get("const", 0.0)
            + win_model.beta.get("S_game", 0.0) * S_base
            + win_model.beta.get("Q_g", 0.0) * future["Q_g"].astype(float).values
            + win_model.beta.get("OppStrength", 0.0) * future["OppStrength"].astype(float).values
        )
        future["p_base"] = sigmoid(z_base)

        # attendance baseline for home games
        gamma = att_model.gamma
        gamma_vec = np.array([
            gamma.get("const", 0.0),
            gamma.get("p_hat", 0.0),
            gamma.get("Star_g", 0.0),
            gamma.get("is_weekend", 0.0),
            gamma.get("OppPop", 0.0),
        ], dtype=float)

        home_future = future[future["is_home"] == 1].copy()
        if not home_future.empty:
            Xa_base = np.column_stack([
                np.ones(len(home_future)),
                home_future["p_base"].astype(float).values,
                np.full(len(home_future), Star_base, dtype=float),
                home_future["is_weekend"].astype(float).values,
                home_future["OppPop"].astype(float).values,
            ])
            home_future["A_base"] = np.exp(Xa_base @ gamma_vec)
            future = future.merge(home_future[["game_id", "A_base"]], on="game_id", how="left")
        future["A_base"] = future["A_base"].fillna(0.0)

    future.to_csv(os.path.join(OUTPUT_DIR, "future_games_features_and_baseline.csv"), index=False, encoding="utf-8-sig")
    print("\n[Table] future_games_features_and_baseline (head):")
    print(future.head(10).to_string(index=False))

    # -------------------------
    # Candidate evaluation (ΔW, ΔA, Value)
    # -------------------------
    candidates = load_candidates(data.transactions)
    candidates["player_name"] = candidates["player_name"].astype(str)
    candidates["channel"] = candidates["channel"].astype(str).str.lower().str.strip()
    candidates = candidates.drop_duplicates(subset=["player_name"], keep="first").copy()

    salary_map = load_salary_inputs()
    cfg = load_model_config()
    eta1 = cfg["eta1"]
    price_base = cfg["price_base"]
    lambda_risk = cfg["lambda_risk"]
    cap_usd = cfg["cap_usd"]

    gamma2 = float(att_model.gamma.get("Star_g", 0.0))
    a_prime = eta1
    b_prime = price_base * gamma2
    denom = abs(a_prime) + abs(b_prime)
    if denom < 1e-9:
        denom = 1.0
    a = a_prime / denom
    b = b_prime / denom
    c = lambda_risk
    d = 1.0

    print("\n[Info] Value weights:")
    print(f"  eta1={eta1:.4f}, price_base={price_base:.2f}, gamma2={gamma2:.6f}, lambda={lambda_risk:.4f}, cap_usd={cap_usd:,.0f}")
    print(f"  a={a:.6f}, b={b:.6f}, c={c:.6f}, d={d:.6f}")

    # risk fallback: if not in TARGET_SEASON risk_map, use moderate default
    def get_candidate_risk(name: str) -> float:
        return float(risk_map.get(name, 0.35))

    rows = []
    warned_salary = False

    for _, r in candidates.iterrows():
        name = str(r["player_name"])
        channel = str(r["channel"])

        s_i = float(ab_map.get(name, 0.0))
        risk_i = get_candidate_risk(name)
        pop_i = float(match_popularity(pop_key, name))

        salary_i = float(salary_map.get(name, 0.0))
        if salary_i == 0.0 and not warned_salary:
            warned_salary = True
            print("\n[Warning] Some candidates have missing salary. Fill salary_inputs.csv for realistic cost penalty.")

        if future.empty:
            dW = 0.0
            dA = 0.0
        else:
            S_new = S_base + s_i

            z_new = (
                win_model.beta.get("const", 0.0)
                + win_model.beta.get("S_game", 0.0) * S_new
                + win_model.beta.get("Q_g", 0.0) * future["Q_g"].astype(float).values
                + win_model.beta.get("OppStrength", 0.0) * future["OppStrength"].astype(float).values
            )
            p_new = sigmoid(z_new)
            p_base = future["p_base"].astype(float).values if "p_base" in future.columns else np.zeros(len(future))
            dW = float(np.sum(p_new - p_base))

            home_future = future[future["is_home"] == 1].copy()
            if home_future.empty:
                dA = 0.0
            else:
                avail_i = 1.0 - risk_i
                Star_new = Star_base + pop_i * avail_i

                # align p_new for home games
                home_mask = (future["is_home"].astype(int).values == 1)
                p_new_h = p_new[home_mask]
                p_base_h = home_future["p_base"].astype(float).values

                Xa_base = np.column_stack([
                    np.ones(len(home_future)),
                    p_base_h,
                    np.full(len(home_future), Star_base, dtype=float),
                    home_future["is_weekend"].astype(float).values,
                    home_future["OppPop"].astype(float).values,
                ])
                Xa_new = np.column_stack([
                    np.ones(len(home_future)),
                    p_new_h,
                    np.full(len(home_future), Star_new, dtype=float),
                    home_future["is_weekend"].astype(float).values,
                    home_future["OppPop"].astype(float).values,
                ])

                A_base = np.exp(Xa_base @ gamma_vec)
                A_new = np.exp(Xa_new @ gamma_vec)
                dA = float(np.sum(A_new - A_base))

        value = a * dW + b * (dA * ATTENDANCE_SCALE) - c * risk_i - d * (salary_i / cap_usd if cap_usd > 0 else 0.0)

        rows.append({
            "player_name": name,
            "channel": channel,
            "dW": dW,
            "dA": dA,
            "risk": risk_i,
            "salary_usd": salary_i,
            "salary_over_cap": (salary_i / cap_usd) if cap_usd > 0 else np.nan,
            "ability_z": s_i,
            "pop": pop_i,
            "Value": value,
        })

    result = pd.DataFrame(rows).sort_values("Value", ascending=False).reset_index(drop=True)

    ranking_path = os.path.join(OUTPUT_DIR, "candidate_ranking_all.csv")
    result.to_csv(ranking_path, index=False, encoding="utf-8-sig")
    print(f"\n[Saved] {ranking_path}")

    print("\n[Table] Top 15 candidates (overall):")
    print(result.head(15).to_string(index=False))

    # per channel
    topk = 10
    for ch in ["draft", "fa", "trade"]:
        sub = result[result["channel"] == ch].head(topk).copy()
        if sub.empty:
            continue
        outp = os.path.join(OUTPUT_DIR, f"top_{topk}_{ch}.csv")
        sub.to_csv(outp, index=False, encoding="utf-8-sig")
        print(f"\n[Saved] {outp}")
        print(f"\n[Table] Top {topk} - channel={ch}:")
        print(sub.to_string(index=False))

    # -------------------------
    # Visualizations
    # -------------------------
    # ΔW vs ΔA scatter
    plt.figure(figsize=(8, 6))
    x = result["dW"].astype(float).values
    y = result["dA"].astype(float).values
    s = np.clip(result["salary_usd"].astype(float).values / 1e6, 10, 300)  # size by salary ($M)
    cval = result["risk"].astype(float).values

    sc = plt.scatter(x, y, s=s, c=cval, alpha=0.75)
    plt.xlabel("Delta Wins (dW)")
    plt.ylabel("Delta Attendance (dA)")
    plt.title("Candidate Value Landscape (GSW)")
    plt.axvline(0, linewidth=1)
    plt.axhline(0, linewidth=1)
    cb = plt.colorbar(sc)
    cb.set_label("Risk (1 - Availability Rate)")

    # annotate top 8
    top_anno = result.head(8).copy()
    for _, rr in top_anno.iterrows():
        plt.annotate(rr["player_name"], (rr["dW"], rr["dA"]), textcoords="offset points", xytext=(5, 5), fontsize=9)

    plt.tight_layout()
    scatter_path = os.path.join(OUTPUT_DIR, "scatter_dW_dA_risk_salary.png")
    plt.savefig(scatter_path)
    print(f"\n[Saved] {scatter_path}")

    # coefficient bars
    plt.figure(figsize=(7, 5))
    wc = win_coef[win_coef["term"] != "const"].copy()
    plt.bar(wc["term"], wc["beta"])
    plt.xlabel("Term")
    plt.ylabel("Coefficient")
    plt.title("Win Model Coefficients (Logit)")
    plt.tight_layout()
    winbar_path = os.path.join(OUTPUT_DIR, "win_model_coeff_bar.png")
    plt.savefig(winbar_path)
    print(f"[Saved] {winbar_path}")

    plt.figure(figsize=(7, 5))
    ac = att_coef[att_coef["term"] != "const"].copy()
    plt.bar(ac["term"], ac["gamma"])
    plt.xlabel("Term")
    plt.ylabel("Coefficient")
    plt.title("Attendance Model Coefficients (OLS, log-linear)")
    plt.tight_layout()
    attbar_path = os.path.join(OUTPUT_DIR, "attendance_model_coeff_bar.png")
    plt.savefig(attbar_path)
    print(f"[Saved] {attbar_path}")

    # compact report
    report = {
        "target_season": TARGET_SEASON,
        "cutoff_date": str(pd.to_datetime(cutoff).date()) if pd.notna(cutoff) else None,
        "baseline": {
            "roster_topN": ROSTER_TOPN,
            "S_base": float(S_base),
            "Star_base": float(Star_base),
            "weights": {"a": float(a), "b": float(b), "c": float(c), "d": float(d)},
            "config": cfg,
            "attendance_scale": ATTENDANCE_SCALE,
        },
        "win_model": {"beta": {k: float(v) for k, v in win_model.beta.items()}, "auc_in_sample": float(win_model.auc)},
        "attendance_model": {"gamma": {k: float(v) for k, v in att_model.gamma.items()}, "r2": float(att_model.r2)},
        "outputs": {
            "ranking_csv": os.path.basename(ranking_path),
            "scatter_png": os.path.basename(scatter_path),
            "win_roc_png": os.path.basename(roc_path),
            "attendance_fit_png": os.path.basename(fit_path),
        }
    }
    with open(os.path.join(OUTPUT_DIR, "run_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n[Saved] {os.path.join(OUTPUT_DIR, 'run_report.json')}")

    print("\n[Info] Displaying figures now (also saved). Close figures to finish.")
    plt.show()


if __name__ == "__main__":
    main()
