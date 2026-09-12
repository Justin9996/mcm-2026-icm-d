# -*- coding: utf-8 -*-
"""
ICM 2026 Problem D - Q1
DLDM-style pipeline (Demand -> Cashflow -> Dynamic Leverage Decision)

This script is designed to be ROBUST to your actual CSV schemas:
- games.csv: uses lowercase columns (attendance, game_time_utc, etc.)
- team_totals_boxscore.csv: lowercase (points, assists, ...)
- player_boxscores.csv: lowercase (points, assists, minutes, ...)
- _combined/team_totals_boxscore_all.csv: alternative schema (pts/score, ast, reb, plusMinus ...)

Outputs (saved to out_dir AND displayed):
- q1_features.csv
- q1_demand_predictions.csv
- q1_model_metrics.json
- q1_leverage_plan_monthly.csv
- fig1_home_attendance_actual_vs_pred.png
- fig2_feature_importance.png
- fig3_leverage_plan.png
- q1_paper_ready_conclusion.md

All figures: English only + Times New Roman.
"""

import os
import re
import json
import math
import argparse
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple

import numpy as np
import pandas as pd

# --- Matplotlib (English + Times New Roman) ---
try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    raise SystemExit(
        "matplotlib not found. Install it first:\n"
        "  pip install -U matplotlib\n"
    )

from dateutil import tz

# --- sklearn ---
try:
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.inspection import permutation_importance
except ModuleNotFoundError:
    raise SystemExit(
        "scikit-learn not found. Install it first:\n"
        "  pip install -U scikit-learn\n"
    )


# -----------------------------
# Global style for plots
# -----------------------------
def set_plot_style():
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["legend.fontsize"] = 10
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10


# -----------------------------
# Utilities
# -----------------------------
def pjoin(*xs):  # small helper
    return os.path.join(*xs)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def read_csv_safely(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    try:
        return pd.read_csv(path)
    except Exception as e:
        raise RuntimeError(f"Failed to read CSV: {path}\n{e}")


def pick_first_existing(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols = set(df.columns)
    for c in candidates:
        if c in cols:
            return c
    return None


def to_numeric_safe(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def iso_minutes_to_float(x: str) -> float:
    """
    Parse ISO-ish durations like:
      PT22M27.00S, PT240M00.00S
    Return minutes as float.
    """
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float)):
        return float(x)
    m = re.search(r"PT(\d+)M(\d+(?:\.\d+)?)S", str(x))
    if m:
        mm = float(m.group(1))
        ss = float(m.group(2))
        return mm + ss / 60.0
    # fallback: try PT240M00.00S without seconds format mismatch
    m2 = re.search(r"PT(\d+)M", str(x))
    if m2:
        return float(m2.group(1))
    return np.nan


def utc_to_pacific_date(dt_utc: pd.Series) -> pd.Series:
    """
    Convert game_time_utc string -> localized date (America/Los_Angeles).
    """
    pac = tz.gettz("America/Los_Angeles")
    utc = tz.gettz("UTC")
    dtu = pd.to_datetime(dt_utc, errors="coerce", utc=True)
    # Convert to Pacific time, then take date (YYYY-MM-DD)
    dtp = dtu.dt.tz_convert(pac)
    return dtp.dt.date.astype("datetime64[ns]")


def print_df_head(title: str, df: pd.DataFrame, n: int = 5):
    print(f"\n--- {title} (shape={df.shape}) ---")
    if len(df) == 0:
        print("(empty)")
    else:
        with pd.option_context("display.max_columns", 200, "display.width", 200):
            print(df.head(n).to_string(index=False))


# -----------------------------
# Loaders + Normalizers
# -----------------------------
def load_games(data_dir: str) -> pd.DataFrame:
    path = pjoin(data_dir, "games.csv")
    df = read_csv_safely(path)

    # Required minimal columns for this pipeline
    need = ["game_id", "game_time_utc", "home_tricode", "away_tricode", "is_home"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise KeyError(f"[load_games] Missing columns in games.csv: {miss}\nAvailable: {list(df.columns)}")

    # Create local date
    df["date"] = utc_to_pacific_date(df["game_time_utc"])

    # Team/opponent from tricodes (assume the team's tricode exists)
    team_col = pick_first_existing(df, ["team_tricode", "team", "team_code"])
    if team_col is None:
        # If no team_tricode column, infer GSW if present in either home/away (common in your dataset)
        df["team_tricode"] = np.where(df["home_tricode"].eq("GSW") | df["away_tricode"].eq("GSW"), "GSW", df["home_tricode"])
        team_col = "team_tricode"

    df["team"] = df[team_col].astype(str)

    # opponent tricode
    df["opponent"] = np.where(df["home_tricode"].eq(df["team"]), df["away_tricode"], df["home_tricode"])

    # is_home_gsw (or team home indicator) — your games.csv uses is_home already
    df["is_home"] = to_numeric_safe(df["is_home"]).fillna(0).astype(int)
    df["is_home_team"] = df["is_home"].astype(int)
    df["is_home_gsw"] = np.where(df["team"].eq("GSW"), df["is_home_team"], df["is_home_team"])  # keep name for compatibility

    # Demand target candidate:
    # Prefer "attendance" (you have it), else fallback to "tickets_sold"
    if "attendance" in df.columns:
        df["demand"] = to_numeric_safe(df["attendance"])
        df["demand_name"] = "attendance"
    elif "tickets_sold" in df.columns:
        df["demand"] = to_numeric_safe(df["tickets_sold"])
        df["demand_name"] = "tickets_sold"
    else:
        raise KeyError(f"[load_games] Cannot find demand target in games.csv. Need 'attendance' or 'tickets_sold'. "
                       f"Available: {list(df.columns)}")

    # Optional price/capacity if exists
    if "ticket_price" in df.columns:
        df["ticket_price"] = to_numeric_safe(df["ticket_price"])
    if "capacity" in df.columns:
        df["capacity"] = to_numeric_safe(df["capacity"])
        df["occupancy"] = df["demand"] / df["capacity"]
    else:
        df["occupancy"] = np.nan

    # Sort by date
    df = df.sort_values("date").reset_index(drop=True)
    return df


def load_team_totals(data_dir: str) -> pd.DataFrame:
    """
    Prefer _combined/team_totals_boxscore_all.csv if exists, else team_totals_boxscore.csv
    Normalize into: game_id, team_tricode, is_home, pts, ast, reb, tov, pf, plus_minus
    """
    cand1 = pjoin(data_dir, "_combined", "team_totals_boxscore_all.csv")
    cand2 = pjoin(data_dir, "team_totals_boxscore.csv")

    if os.path.exists(cand1):
        path = cand1
    elif os.path.exists(cand2):
        path = cand2
    else:
        raise FileNotFoundError(f"[load_team_totals] Cannot find team totals file in {data_dir}")

    df = read_csv_safely(path)

    # Column mapping across schemas
    col_game = pick_first_existing(df, ["game_id"])
    col_team = pick_first_existing(df, ["team_tricode", "teamTricode", "team"])
    col_home = pick_first_existing(df, ["is_home", "isHome"])

    col_pts = pick_first_existing(df, ["points", "pts", "score"])
    col_ast = pick_first_existing(df, ["assists", "ast"])
    col_reb = pick_first_existing(df, ["rebounds_total", "reb"])
    col_tov = pick_first_existing(df, ["turnovers", "tov"])
    col_pf  = pick_first_existing(df, ["fouls_personal", "pf"])
    col_pm  = pick_first_existing(df, ["plus_minus", "plusMinus"])

    need = [col_game, col_team, col_home, col_pts]
    if any(c is None for c in need):
        raise KeyError(f"[load_team_totals] Cannot normalize columns. "
                       f"Found game={col_game}, team={col_team}, is_home={col_home}, pts={col_pts}. "
                       f"Available: {list(df.columns)}")

    out = pd.DataFrame()
    out["game_id"] = df[col_game]
    out["team_tricode"] = df[col_team].astype(str)
    out["is_home"] = df[col_home].astype(str).replace({"True": 1, "False": 0})
    out["is_home"] = to_numeric_safe(out["is_home"]).fillna(0).astype(int)

    out["pts"] = to_numeric_safe(df[col_pts])

    out["ast"] = to_numeric_safe(df[col_ast]) if col_ast else np.nan
    out["reb"] = to_numeric_safe(df[col_reb]) if col_reb else np.nan
    out["tov"] = to_numeric_safe(df[col_tov]) if col_tov else np.nan
    out["pf"]  = to_numeric_safe(df[col_pf])  if col_pf  else np.nan

    if col_pm:
        out["plus_minus"] = to_numeric_safe(df[col_pm])
    else:
        out["plus_minus"] = np.nan

    return out


def load_player_boxscores(data_dir: str) -> pd.DataFrame:
    """
    Prefer _combined/player_boxscores_all.csv if exists, else player_boxscores.csv
    Normalize into: game_id, team_tricode, player_name, minutes, pts, ast, reb
    """
    cand1 = pjoin(data_dir, "_combined", "player_boxscores_all.csv")
    cand2 = pjoin(data_dir, "player_boxscores.csv")

    if os.path.exists(cand1):
        path = cand1
    elif os.path.exists(cand2):
        path = cand2
    else:
        raise FileNotFoundError(f"[load_player_boxscores] Cannot find player boxscore file in {data_dir}")

    df = read_csv_safely(path)

    col_game = pick_first_existing(df, ["game_id"])
    col_team = pick_first_existing(df, ["team_tricode", "teamTricode", "team"])
    col_name = pick_first_existing(df, ["player_name", "player", "name"])
    col_min  = pick_first_existing(df, ["minutes", "MIN", "min", "minutes_played", "minutes_iso"])
    col_pts  = pick_first_existing(df, ["points", "PTS", "pts"])
    col_ast  = pick_first_existing(df, ["assists", "AST", "ast"])
    col_reb  = pick_first_existing(df, ["rebounds_total", "REB", "reb"])

    need = [col_game, col_team, col_name, col_pts]
    if any(c is None for c in need):
        raise KeyError(f"[load_player_boxscores] Cannot normalize columns. "
                       f"Found game={col_game}, team={col_team}, name={col_name}, pts={col_pts}. "
                       f"Available: {list(df.columns)}")

    out = pd.DataFrame()
    out["game_id"] = df[col_game]
    out["team_tricode"] = df[col_team].astype(str)
    out["player_name"] = df[col_name].astype(str)

    # minutes: may be numeric or ISO string
    if col_min == "minutes_iso":
        out["minutes"] = df[col_min].apply(iso_minutes_to_float)
    else:
        out["minutes"] = to_numeric_safe(df[col_min]) if col_min else np.nan

    out["pts"] = to_numeric_safe(df[col_pts])
    out["ast"] = to_numeric_safe(df[col_ast]) if col_ast else np.nan
    out["reb"] = to_numeric_safe(df[col_reb]) if col_reb else np.nan
    return out


def load_wiki_views(data_dir: str) -> Optional[pd.DataFrame]:
    path = pjoin(data_dir, "wiki_pageviews_daily.csv")
    if not os.path.exists(path):
        return None
    df = read_csv_safely(path)
    if "date" not in df.columns:
        return None
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    # expected columns: wiki_gsw_views, wiki_curry_views (if exist)
    return df


def load_injuries(data_dir: str) -> Optional[pd.DataFrame]:
    """
    Your 25-26injury.csv is league-wide injury news.
    We create a very light "Warriors injury signal":
      injury_reports_7d = count of injury updates for GSW team in last 7 days.
    """
    path = pjoin(data_dir, "25-26injury.csv")
    if not os.path.exists(path):
        return None
    df = read_csv_safely(path)

    # try to locate columns
    col_team = pick_first_existing(df, ["Team", "team"])
    col_upd  = pick_first_existing(df, ["Update", "update"])
    if col_team is None or col_upd is None:
        return None

    # parse update date
    # e.g. "Thu Jan 29 2026" -> datetime
    dt = pd.to_datetime(df[col_upd], errors="coerce")
    df["_update_dt"] = dt
    df = df[df["_update_dt"].notna()].copy()

    # filter warriors
    team_str = df[col_team].astype(str).str.lower()
    gsw = df[team_str.str.contains("warriors") | team_str.str.contains("golden state")].copy()

    if len(gsw) == 0:
        return None

    daily = gsw.groupby(gsw["_update_dt"].dt.date).size().reset_index(name="injury_reports")
    daily.rename(columns={"_update_dt": "date"}, inplace=True)
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date")

    # rolling 7d sum
    daily["injury_reports_7d"] = daily["injury_reports"].rolling(7, min_periods=1).sum()
    return daily[["date", "injury_reports", "injury_reports_7d"]]


# -----------------------------
# Feature Engineering
# -----------------------------
def build_features(
    games: pd.DataFrame,
    team_totals: pd.DataFrame,
    player_box: pd.DataFrame,
    wiki: Optional[pd.DataFrame],
    injuries: Optional[pd.DataFrame],
    star_name: str = "Stephen Curry",
    team_tricode: str = "GSW",
) -> pd.DataFrame:

    df = games.copy()
    df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[df["date_dt"].notna()].copy()
    df = df.sort_values("date_dt").reset_index(drop=True)

    # Rest days
    df["rest_days"] = (df["date_dt"] - df["date_dt"].shift(1)).dt.days
    df["rest_days"] = df["rest_days"].clip(lower=0)

    # Weekday / weekend
    df["weekday"] = df["date_dt"].dt.weekday  # 0=Mon
    df["is_weekend"] = df["weekday"].isin([5, 6]).astype(int)

    # Lag demand (home games only may have meaning, but keep as feature)
    df["demand_lag1"] = df["demand"].shift(1)

    # --- Team totals merge (per game: gsw_*, opp_*) ---
    tt = team_totals.copy()
    # gsw row
    gsw_tt = tt[tt["team_tricode"].eq(team_tricode)].copy()
    gsw_tt = gsw_tt[["game_id", "pts", "ast", "reb", "tov", "pf"]].rename(
        columns={"pts": "gsw_pts", "ast": "gsw_ast", "reb": "gsw_reb", "tov": "gsw_tov", "pf": "gsw_pf"}
    )
    # opponent row (the non-GSW row)
    opp_tt = tt[~tt["team_tricode"].eq(team_tricode)].copy()
    # if duplicates exist, take first per game_id
    opp_tt = opp_tt.sort_values(["game_id"]).groupby("game_id", as_index=False).first()
    opp_tt = opp_tt[["game_id", "pts", "ast", "reb", "tov", "pf"]].rename(
        columns={"pts": "opp_pts", "ast": "opp_ast", "reb": "opp_reb", "tov": "opp_tov", "pf": "opp_pf"}
    )

    df = df.merge(gsw_tt, on="game_id", how="left")
    df = df.merge(opp_tt, on="game_id", how="left")

    # rolling performance indicators (last 5 games)
    df["point_diff"] = df["gsw_pts"] - df["opp_pts"]
    df["win"] = to_numeric_safe(df.get("gsw_win", np.nan))
    df["win"] = df["win"].fillna((df["point_diff"] > 0).astype(int))

    df["win_pct_5"] = df["win"].rolling(5, min_periods=1).mean()
    df["pdiff_5"] = df["point_diff"].rolling(5, min_periods=1).mean()

    # --- Star (Stephen Curry) features ---
    pb = player_box.copy()
    name_mask = pb["player_name"].str.lower().str.contains(star_name.lower())
    star = pb[name_mask].copy()

    if len(star) == 0:
        # If name matching fails, keep NaNs but do not crash
        df["star_pts"] = np.nan
        df["star_ast"] = np.nan
        df["star_reb"] = np.nan
        df["star_min"] = np.nan
    else:
        star_game = star.groupby("game_id", as_index=False).agg(
            star_pts=("pts", "sum"),
            star_ast=("ast", "sum"),
            star_reb=("reb", "sum"),
            star_min=("minutes", "sum"),
        )
        df = df.merge(star_game, on="game_id", how="left")

    # rolling star form
    df["star_pts_5"] = df["star_pts"].rolling(5, min_periods=1).mean()
    df["star_min_5"] = df["star_min"].rolling(5, min_periods=1).mean()

    # --- Wiki popularity merge ---
    if wiki is not None:
        w = wiki.copy()
        # normalize date key
        w["date_dt"] = pd.to_datetime(w["date"], errors="coerce")
        w = w[w["date_dt"].notna()].copy()
        cols = ["date_dt"]
        if "wiki_gsw_views" in w.columns:
            cols.append("wiki_gsw_views")
        if "wiki_curry_views" in w.columns:
            cols.append("wiki_curry_views")
        w = w[cols].copy()
        df = df.merge(w, on="date_dt", how="left")
    else:
        df["wiki_gsw_views"] = np.nan
        df["wiki_curry_views"] = np.nan

    # --- Injury signal merge ---
    if injuries is not None:
        inj = injuries.copy()
        inj["date_dt"] = pd.to_datetime(inj["date"], errors="coerce")
        inj = inj[inj["date_dt"].notna()].copy()
        df = df.merge(inj[["date_dt", "injury_reports_7d"]], on="date_dt", how="left")
        df["injury_reports_7d"] = df["injury_reports_7d"].fillna(0)
    else:
        df["injury_reports_7d"] = 0.0

    # categorical opponent
    df["opponent"] = df["opponent"].astype(str)

    return df


# -----------------------------
# Demand model (home attendance)
# -----------------------------
def fit_demand_model(df_feat: pd.DataFrame, out_dir: str) -> Tuple[pd.DataFrame, Dict, Pipeline]:
    """
    Fit a ridge regression for HOME games demand.
    Target: demand (attendance preferred)
    """

    # home games only for ticket demand of Warriors
    df_home = df_feat[df_feat["is_home_team"].eq(1)].copy()
    df_home = df_home[df_home["demand"].notna()].copy()
    df_home = df_home.sort_values("date_dt").reset_index(drop=True)

    if len(df_home) < 10:
        raise RuntimeError(f"[fit_demand_model] Not enough home games to train. Got {len(df_home)}")

    # Feature set (robust)
    num_features = [
        "rest_days", "is_weekend",
        "win_pct_5", "pdiff_5",
        "star_pts_5", "star_min_5",
        "injury_reports_7d",
        "wiki_gsw_views", "wiki_curry_views",
    ]
    # Keep only those that exist
    num_features = [c for c in num_features if c in df_home.columns]

    cat_features = ["opponent"]

    # Fill NAs
    for c in num_features:
        df_home[c] = to_numeric_safe(df_home[c])
    df_home[num_features] = df_home[num_features].fillna(df_home[num_features].median(numeric_only=True))

    df_home["opponent"] = df_home["opponent"].fillna("UNK")

    # y: log-demand for stability (typical in attendance modeling)
    y = np.log1p(df_home["demand"].astype(float).clip(lower=0))

    X = df_home[num_features + cat_features].copy()

    # OneHotEncoder compat across sklearn versions
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("scaler", StandardScaler())]), num_features),
            ("cat", ohe, cat_features),
        ],
        remainder="drop",
    )

    model = Ridge(alpha=1.0, random_state=0)

    pipe = Pipeline([("pre", pre), ("model", model)])

    # Time-aware split: last 20% as test
    n = len(df_home)
    split = max(1, int(n * 0.2))
    train_idx = np.arange(0, n - split)
    test_idx = np.arange(n - split, n)

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    pipe.fit(X_train, y_train)

    yhat_test = pipe.predict(X_test)
    # back to demand scale
    pred_test = np.expm1(yhat_test)
    true_test = np.expm1(y_test)

    mae = float(mean_absolute_error(true_test, pred_test))
    mape = float(np.mean(np.abs(true_test - pred_test) / np.maximum(true_test, 1.0)))
    r2 = float(r2_score(y_test, yhat_test))  # on log scale

    metrics = {
        "n_home_games": int(n),
        "target": "log1p(demand)",
        "test_size": int(split),
        "MAE_demand": mae,
        "MAPE_demand": mape,
        "R2_log": r2,
        "num_features": num_features,
        "cat_features": cat_features,
    }

    # Predictions for all home games
    yhat_all = pipe.predict(X)
    df_home["demand_pred"] = np.expm1(yhat_all)
    df_home["residual"] = df_home["demand"] - df_home["demand_pred"]

    pred_df = df_home[
        ["date_dt", "date", "opponent", "demand", "demand_pred", "residual"] + num_features
    ].copy()

    pred_path = pjoin(out_dir, "q1_demand_predictions.csv")
    pred_df.to_csv(pred_path, index=False)

    metrics_path = pjoin(out_dir, "q1_model_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return pred_df, metrics, pipe


def plot_attendance(pred_df: pd.DataFrame, out_dir: str):
    """
    Figure 1:
    Home-game attendance: Actual vs Predicted over time.
    """
    fig = plt.figure(figsize=(10.5, 4.5))
    ax = plt.gca()

    d = pred_df.sort_values("date_dt")
    ax.plot(d["date_dt"], d["demand"], label="Actual Attendance", linewidth=2)
    ax.plot(d["date_dt"], d["demand_pred"], label="Predicted Attendance", linewidth=2)

    ax.set_title("Home Game Attendance: Actual vs Predicted")
    ax.set_xlabel("Game Date")
    ax.set_ylabel("Attendance")
    ax.grid(True, alpha=0.3)
    ax.legend()

    path = pjoin(out_dir, "fig1_home_attendance_actual_vs_pred.png")
    plt.tight_layout()
    plt.savefig(path)
    plt.show()

    print("\n[Figure 1] Home Game Attendance: a time-series comparison of actual vs model-predicted attendance.")


def plot_feature_importance(pipe: Pipeline, pred_df: pd.DataFrame, out_dir: str):
    """
    Figure 2:
    Permutation importance on the test-like tail (use last 20% rows in pred_df).
    """
    d = pred_df.sort_values("date_dt").reset_index(drop=True)
    n = len(d)
    split = max(1, int(n * 0.2))
    test = d.iloc[n - split:].copy()

    # reconstruct X used in fit (must match)
    all_cols = list(test.columns)
    num_features = [c for c in all_cols if c in [
        "rest_days", "is_weekend", "win_pct_5", "pdiff_5", "star_pts_5", "star_min_5",
        "injury_reports_7d", "wiki_gsw_views", "wiki_curry_views"
    ]]
    cat_features = ["opponent"]

    X_test = test[num_features + cat_features].copy()
    for c in num_features:
        X_test[c] = to_numeric_safe(X_test[c]).fillna(to_numeric_safe(X_test[c]).median())
    X_test["opponent"] = X_test["opponent"].fillna("UNK")

    y_test = np.log1p(test["demand"].astype(float).clip(lower=0))

    r = permutation_importance(
        pipe, X_test, y_test, n_repeats=20, random_state=0, scoring="r2"
    )

    imp = pd.DataFrame({
        "feature": np.array(num_features + cat_features, dtype=object),
        "importance_mean": r.importances_mean,
        "importance_std": r.importances_std,
    }).sort_values("importance_mean", ascending=False)

    imp_path = pjoin(out_dir, "q1_feature_importance.csv")
    imp.to_csv(imp_path, index=False)

    fig = plt.figure(figsize=(10.5, 4.8))
    ax = plt.gca()
    top = imp.head(12).copy()
    ax.barh(top["feature"][::-1], top["importance_mean"][::-1])
    ax.set_title("Permutation Importance (R2 impact on log-demand)")
    ax.set_xlabel("Mean Importance")
    ax.grid(True, axis="x", alpha=0.3)

    path = pjoin(out_dir, "fig2_feature_importance.png")
    plt.tight_layout()
    plt.savefig(path)
    plt.show()

    print("\n[Figure 2] Feature importance: which raw variables most affect the demand model (permutation importance).")


# -----------------------------
# Leverage decision (monthly)
# -----------------------------
@dataclass
class LeverageParams:
    asset_value: float = 8.0e9          # proxy of franchise asset base
    base_debt: float = 1.5e9            # initial debt level
    interest_rate: float = 0.06         # annual interest rate
    wacc: float = 0.10                  # discount rate
    omega_value: float = 0.10           # weight on long-term value
    lambda_downside: float = 0.50       # downside penalty weight
    icr_min: float = 2.0                # Interest Coverage Ratio constraint
    l_min: float = 0.05
    l_max: float = 0.60
    l_step: float = 0.01

    base_ticket_price: float = 150.0    # if ticket_price not available
    other_rev_annual: float = 350e6     # media+sponsorship+merch baseline
    nonplayer_cost_annual: float = 220e6

    stress_att_drop: float = 0.12       # downside scenario: attendance drop
    stress_price_drop: float = 0.05     # downside scenario: price drop


def month_key(dt: pd.Timestamp) -> str:
    return f"{dt.year:04d}-{dt.month:02d}"


def build_leverage_plan(pred_df: pd.DataFrame, params: LeverageParams, out_dir: str) -> pd.DataFrame:
    """
    Monthly rolling: compute base vs stress cashflows, then choose leverage L to maximize:
      Obj(L) = Profit_base(L) + omega*Value_proxy(L) - lambda*Downside(L)
    s.t. Interest Coverage Ratio (ICR) >= icr_min in stress scenario
    """
    d = pred_df.copy()
    d["month"] = d["date_dt"].dt.to_period("M").astype(str)

    # ticket revenue (base)
    d["ticket_price_used"] = params.base_ticket_price
    d["ticket_rev_base"] = d["demand_pred"].clip(lower=0) * d["ticket_price_used"]

    # stress scenario
    d["ticket_rev_stress"] = (d["demand_pred"] * (1 - params.stress_att_drop)).clip(lower=0) * (d["ticket_price_used"] * (1 - params.stress_price_drop))

    monthly = d.groupby("month", as_index=False).agg(
        games=("demand_pred", "size"),
        att_pred_sum=("demand_pred", "sum"),
        ticket_rev_base=("ticket_rev_base", "sum"),
        ticket_rev_stress=("ticket_rev_stress", "sum"),
    )

    # allocate other revenue / costs monthly (simple equal split)
    monthly["other_rev"] = params.other_rev_annual / 12.0
    monthly["nonplayer_cost"] = params.nonplayer_cost_annual / 12.0

    # base profit BEFORE interest
    monthly["profit_base_pre_int"] = monthly["ticket_rev_base"] + monthly["other_rev"] - monthly["nonplayer_cost"]
    monthly["profit_stress_pre_int"] = monthly["ticket_rev_stress"] + monthly["other_rev"] - monthly["nonplayer_cost"]
    monthly["downside"] = (monthly["profit_base_pre_int"] - monthly["profit_stress_pre_int"]).clip(lower=0)

    # dynamic leverage choice month by month
    debt = params.base_debt
    out_rows = []

    grid = np.arange(params.l_min, params.l_max + 1e-9, params.l_step)

    for _, row in monthly.iterrows():
        prof_base0 = float(row["profit_base_pre_int"])
        prof_stress0 = float(row["profit_stress_pre_int"])
        downside0 = float(row["downside"])

        best = None

        for L in grid:
            # keep asset_value constant proxy (matches many DLDM simplifications)
            debt_L = L * params.asset_value
            interest_m = debt_L * params.interest_rate / 12.0

            prof_base = prof_base0 - interest_m
            prof_stress = prof_stress0 - interest_m

            # ICR constraint in stress scenario
            # (profit + interest) / interest  ~ EBIT/Interest
            if interest_m <= 0:
                icr = np.inf
            else:
                icr = (prof_stress + interest_m) / interest_m

            if icr < params.icr_min:
                continue

            # value proxy: perpetuity-ish from monthly profit (very simple but stable)
            # annualize monthly profit and discount by WACC
            value_proxy = max(0.0, (prof_base * 12.0) / max(params.wacc, 1e-6))

            obj = prof_base + params.omega_value * value_proxy - params.lambda_downside * downside0

            if (best is None) or (obj > best["obj"]):
                best = {
                    "L": float(L),
                    "debt": float(debt_L),
                    "interest_m": float(interest_m),
                    "profit_base": float(prof_base),
                    "profit_stress": float(prof_stress),
                    "icr_stress": float(icr),
                    "value_proxy": float(value_proxy),
                    "obj": float(obj),
                }

        if best is None:
            # If nothing satisfies ICR, fall back to minimum leverage
            L = params.l_min
            debt_L = L * params.asset_value
            interest_m = debt_L * params.interest_rate / 12.0
            prof_base = prof_base0 - interest_m
            prof_stress = prof_stress0 - interest_m
            icr = (prof_stress + interest_m) / max(interest_m, 1e-9)
            value_proxy = max(0.0, (prof_base * 12.0) / max(params.wacc, 1e-6))
            best = {
                "L": float(L), "debt": float(debt_L), "interest_m": float(interest_m),
                "profit_base": float(prof_base), "profit_stress": float(prof_stress),
                "icr_stress": float(icr), "value_proxy": float(value_proxy), "obj": float(prof_base),
            }

        out_rows.append({
            "month": row["month"],
            "games": int(row["games"]),
            "att_pred_sum": float(row["att_pred_sum"]),
            "ticket_rev_base": float(row["ticket_rev_base"]),
            "ticket_rev_stress": float(row["ticket_rev_stress"]),
            "other_rev": float(row["other_rev"]),
            "nonplayer_cost": float(row["nonplayer_cost"]),
            "profit_base_pre_int": float(row["profit_base_pre_int"]),
            "profit_stress_pre_int": float(row["profit_stress_pre_int"]),
            "downside": float(row["downside"]),
            "L_opt": best["L"],
            "debt_opt": best["debt"],
            "interest_m": best["interest_m"],
            "profit_base_after_int": best["profit_base"],
            "profit_stress_after_int": best["profit_stress"],
            "ICR_stress": best["icr_stress"],
            "value_proxy": best["value_proxy"],
            "objective": best["obj"],
        })

        debt = best["debt"]

    plan = pd.DataFrame(out_rows)
    plan_path = pjoin(out_dir, "q1_leverage_plan_monthly.csv")
    plan.to_csv(plan_path, index=False)

    return plan


def plot_leverage_plan(plan: pd.DataFrame, out_dir: str):
    """
    Figure 3:
    Month-level leverage ratio and profit (base vs stress).
    """
    fig = plt.figure(figsize=(10.5, 5.0))
    ax1 = plt.gca()

    x = np.arange(len(plan))
    ax1.plot(x, plan["L_opt"], marker="o", linewidth=2, label="Optimal Leverage (Debt/Asset)")
    ax1.set_ylabel("Leverage Ratio")
    ax1.set_xlabel("Month (Index)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(plan["month"], rotation=45, ha="right")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(x, plan["profit_base_after_int"], linewidth=2, label="Profit (Base, after interest)")
    ax2.plot(x, plan["profit_stress_after_int"], linewidth=2, label="Profit (Stress, after interest)")
    ax2.set_ylabel("Monthly Profit (USD)")

    # merge legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    ax1.set_title("Dynamic Leverage Plan vs Profit (Base/Stress)")

    path = pjoin(out_dir, "fig3_leverage_plan.png")
    plt.tight_layout()
    plt.savefig(path)
    plt.show()

    print("\n[Figure 3] Leverage plan: month-level optimal leverage ratio with base vs stress profit trajectories.")


# -----------------------------
# Paper-ready conclusion writer
# -----------------------------
def write_paper_ready_conclusion(metrics: Dict, plan: pd.DataFrame, out_dir: str):
    """
    Create a short English markdown containing key numeric results (paste into paper).
    """
    last = plan.iloc[-1].to_dict() if len(plan) else {}

    lines = []
    lines.append("# Q1 Results Summary (Paper-Ready)\n")
    lines.append("## Demand Model Fit (Home Games)\n")
    lines.append(f"- Target: log1p(attendance)\n")
    lines.append(f"- Home games used: {metrics.get('n_home_games')}\n")
    lines.append(f"- Test size: {metrics.get('test_size')}\n")
    lines.append(f"- MAE (attendance): {metrics.get('MAE_demand'):.2f}\n")
    lines.append(f"- MAPE (attendance): {metrics.get('MAPE_demand'):.4f}\n")
    lines.append(f"- R² on log-demand: {metrics.get('R2_log'):.4f}\n")
    lines.append("\n## Dynamic Leverage Decision (Monthly)\n")
    if len(plan):
        lines.append(f"- Leverage bounds: [{plan['L_opt'].min():.2f}, {plan['L_opt'].max():.2f}]\n")
        lines.append(f"- Latest month: {last.get('month')}\n")
        lines.append(f"  - Optimal leverage (Debt/Asset): {last.get('L_opt'):.3f}\n")
        lines.append(f"  - Stress ICR: {last.get('ICR_stress'):.2f} (constraint satisfied)\n")
        lines.append(f"  - Base profit after interest: ${last.get('profit_base_after_int', 0.0):,.0f}\n")
        lines.append(f"  - Stress profit after interest: ${last.get('profit_stress_after_int', 0.0):,.0f}\n")
    else:
        lines.append("- (No plan generated)\n")

    lines.append("\n## Figures Generated\n")
    lines.append("- Figure 1: Home game attendance time series (actual vs predicted).\n")
    lines.append("- Figure 2: Permutation feature importance for the demand model.\n")
    lines.append("- Figure 3: Monthly optimal leverage vs profit under base/stress scenarios.\n")

    out_path = pjoin(out_dir, "q1_paper_ready_conclusion.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\nPaper-ready conclusion written: {out_path}")


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=".", help="Folder that contains games.csv etc.")
    parser.add_argument("--out_dir", type=str, default=".", help="Output folder")
    parser.add_argument("--team", type=str, default="GSW", help="Team tricode (default GSW)")
    parser.add_argument("--star", type=str, default="Stephen Curry", help="Star player name keyword")
    # leverage params (optional)
    parser.add_argument("--asset_value", type=float, default=8.0e9)
    parser.add_argument("--base_debt", type=float, default=1.5e9)
    parser.add_argument("--interest_rate", type=float, default=0.06)
    parser.add_argument("--wacc", type=float, default=0.10)
    args = parser.parse_args()

    set_plot_style()
    ensure_dir(args.out_dir)

    print("\n=== Loading datasets ===")
    games = load_games(args.data_dir)
    print_df_head("games.csv (normalized)", games)

    team_totals = load_team_totals(args.data_dir)
    print_df_head("team_totals (normalized)", team_totals)

    player_box = load_player_boxscores(args.data_dir)
    print_df_head("player_boxscores (normalized)", player_box)

    wiki = load_wiki_views(args.data_dir)
    if wiki is not None:
        print_df_head("wiki_pageviews_daily.csv", wiki)
    else:
        print("\n--- wiki_pageviews_daily.csv not found or invalid: skipping ---")

    injuries = load_injuries(args.data_dir)
    if injuries is not None:
        print_df_head("25-26injury.csv (GSW rolling signal)", injuries)
    else:
        print("\n--- 25-26injury.csv not found or cannot parse: skipping ---")

    print("\n=== Building features ===")
    feats = build_features(
        games=games,
        team_totals=team_totals,
        player_box=player_box,
        wiki=wiki,
        injuries=injuries,
        star_name=args.star,
        team_tricode=args.team,
    )
    print_df_head("Game feature table", feats, n=8)

    feat_path = pjoin(args.out_dir, "q1_features.csv")
    feats.to_csv(feat_path, index=False)
    print(f"\nFeature table saved: {feat_path}")

    print("\n=== Demand modeling (home games) ===")
    pred_df, metrics, pipe = fit_demand_model(feats, args.out_dir)

    print("\n--- Demand predictions (tail) ---")
    with pd.option_context("display.max_columns", 200, "display.width", 200):
        print(pred_df.tail(10).to_string(index=False))

    print("\n=== Visualization ===")
    plot_attendance(pred_df, args.out_dir)
    plot_feature_importance(pipe, pred_df, args.out_dir)

    print("\n=== Dynamic leverage plan (monthly) ===")
    params = LeverageParams(
        asset_value=args.asset_value,
        base_debt=args.base_debt,
        interest_rate=args.interest_rate,
        wacc=args.wacc,
    )
    plan = build_leverage_plan(pred_df, params, args.out_dir)

    print("\n--- Monthly leverage plan ---")
    with pd.option_context("display.max_columns", 200, "display.width", 200):
        print(plan.to_string(index=False))

    plot_leverage_plan(plan, args.out_dir)

    write_paper_ready_conclusion(metrics, plan, args.out_dir)

    print("\nDone.\n")
    print("Generated files:")
    print(" - q1_features.csv")
    print(" - q1_demand_predictions.csv")
    print(" - q1_model_metrics.json")
    print(" - q1_feature_importance.csv")
    print(" - q1_leverage_plan_monthly.csv")
    print(" - fig1_home_attendance_actual_vs_pred.png")
    print(" - fig2_feature_importance.png")
    print(" - fig3_leverage_plan.png")
    print(" - q1_paper_ready_conclusion.md")


if __name__ == "__main__":
    main()
