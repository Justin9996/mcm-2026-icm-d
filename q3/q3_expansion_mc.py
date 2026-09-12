# q3_expansion_mc.py
# ------------------------------------------------------------
# ICM Problem D - Q3 (Expansion): Scenario Design + Monte Carlo (MC)
# Compare Policy-0 vs Policy-1 under the SAME random shocks (Common Random Numbers)
#
# Run:
#   python q3_expansion_mc.py --n 5000 --travel L2 --market M2 --scenario all
#
# Outputs (saved in current directory by default):
#   q3_summary_all_scenarios.csv
#   q3_sim_detail_S1.csv / ... / q3_sim_detail_S4.csv
#   q3_summary_S1.csv / ... / q3_summary_S4.csv
#   q3_fig01_profit_box_S1.png / ...
#   q3_fig02_wins_hist_S1.png / ...
#   q3_fig03_breach_bar_S1.png / ...
#   q3_fig04_profit_cdf_S1.png / ...
#   q3_fig05_location_heatmap_breach.png
#
# Notes:
# 1) This script is designed to run even if you don't provide any extra data files.
#    - If candidate_ranking_all.csv exists, it will use real candidate names & columns.
#    - Otherwise it generates a small synthetic candidate pool (still consistent with the model logic).
# 2) All plot labels are English-only (no Chinese in figures).
# 3) Fix minus-sign / font issues:
#    - plt.rcParams['axes.unicode_minus'] = False
#    - Use Times New Roman if available; otherwise fallback to a serif font.
# ------------------------------------------------------------

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Utility
# -----------------------------
def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def setup_matplotlib_font():
    """
    Fix two common visualization issues on Windows / LaTeX workflows:
    1) Chinese characters accidentally appearing in figures -> we use English-only labels.
    2) Minus sign rendered as a square box with some fonts -> set unicode_minus False.
    """
    plt.rcParams["axes.unicode_minus"] = False  # fixes U+2212 rendering issues for some fonts
    # Prefer Times New Roman, but gracefully fallback if not installed.
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 260


def safe_read_csv(path: Path) -> pd.DataFrame | None:
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception as e:
        print(f"[WARN] Failed to read {path}: {e}")
    return None


# -----------------------------
# Candidate Pool (from Q2 outputs if available)
# -----------------------------
def load_or_make_candidates(data_dir: Path) -> pd.DataFrame:
    """
    Try to load a candidate ranking file produced by Q2 (VADM).
    If unavailable, create a synthetic pool (still coherent for policy comparison).

    Expected columns (any subset is OK; we auto-detect):
      - player_name (or name)
      - dW (or dW_new / delta_wins)
      - risk
      - channel (fa / trade / draft)
      - star (optional proxy for popularity)
      - salary_m (optional)
    """
    candidates = None
    for fname in [
        "candidate_ranking_all.csv",
        "candidate_ranking_enhanced.csv",
        "candidates.csv",
        "candidate_pool.csv",
    ]:
        candidates = safe_read_csv(data_dir / fname)
        if candidates is not None:
            print(f"[INFO] Loaded candidate pool from: {fname}  (rows={len(candidates)})")
            break

    if candidates is None:
        # Fallback: synthetic pool (still model-consistent)
        print("[INFO] No candidate csv found. Using a synthetic candidate pool.")
        candidates = pd.DataFrame({
            "player_name": [
                "Shaedon Sharpe", "Tony Bradley", "Trenton Flowers", "Dennis Smith Jr.",
                "Player A", "Player B", "Player C", "Player D"
            ],
            "channel": ["fa", "trade", "trade", "fa", "fa", "trade", "fa", "trade"],
            # Provide a visible spread; keep a clear top candidate (consistent with Q2 narrative)
            "dW": [2.42, 1.20, 0.95, 0.80, 0.60, 0.55, 0.35, 0.20],
            "risk": [0.20, 0.35, 0.28, 0.22, 0.30, 0.40, 0.15, 0.33],
            # Popularity proxy for attendance uplift (optional in Q2)
            "star": [0.70, 0.30, 0.25, 0.35, 0.20, 0.15, 0.10, 0.08],
            # Contract proxy (million USD / season)
            "salary_m": [15.0, 9.0, 7.0, 4.0, 3.0, 6.0, 2.0, 5.0]
        })

    # Normalize columns
    colmap = {c.lower().strip(): c for c in candidates.columns}
    def pick_col(*names):
        for n in names:
            if n in colmap:
                return colmap[n]
        return None

    name_col = pick_col("player_name", "name", "player")
    if name_col is None:
        candidates["player_name"] = ["Candidate_"+str(i) for i in range(len(candidates))]
        name_col = "player_name"

    dw_col = pick_col("dw_new", "dw", "delta_wins", "delta_w")
    if dw_col is None:
        candidates["dW"] = 0.0
        dw_col = "dW"

    risk_col = pick_col("risk", "injury_risk", "absence_risk")
    if risk_col is None:
        candidates["risk"] = 0.25
        risk_col = "risk"

    ch_col = pick_col("channel", "source", "acquisition")
    if ch_col is None:
        candidates["channel"] = "fa"
        ch_col = "channel"

    star_col = pick_col("star", "star_index", "popularity", "wiki_z")
    if star_col is None:
        candidates["star"] = 0.0
        star_col = "star"

    sal_col = pick_col("salary_m", "salary", "cap_hit_m", "aav_m")
    if sal_col is None:
        candidates["salary_m"] = 0.0
        sal_col = "salary_m"

    # Keep a clean canonical schema
    out = pd.DataFrame({
        "player_name": candidates[name_col].astype(str),
        "channel": candidates[ch_col].astype(str).str.lower().str.strip(),
        "dW": pd.to_numeric(candidates[dw_col], errors="coerce").fillna(0.0),
        "risk": pd.to_numeric(candidates[risk_col], errors="coerce").fillna(0.25),
        "star": pd.to_numeric(candidates[star_col], errors="coerce").fillna(0.0),
        "salary_m": pd.to_numeric(candidates[sal_col], errors="coerce").fillna(0.0),
    })

    # Clip into reasonable ranges
    out["risk"] = out["risk"].clip(0.0, 1.0)
    return out


def select_candidate(cands: pd.DataFrame, lam: float, star_mult: float, cost_mult: float) -> pd.Series:
    """
    Policy selects candidate with the highest Value score.
    Attachment logic (Q2->Q3 consistent): Value ≈ ΔW + (star effect) - λ*Risk - cost_penalty
    """
    value = (
        cands["dW"]
        + star_mult * cands["star"]
        - lam * cands["risk"]
        - cost_mult * cands["salary_m"]
    )
    idx = int(np.argmax(value.values))
    row = cands.iloc[idx].copy()
    row["Value"] = float(value.iloc[idx])
    return row


# -----------------------------
# Game-level baseline panel (synthetic by default)
# -----------------------------
def make_synthetic_future_games(n_games: int, seed: int) -> pd.DataFrame:
    """
    Create a synthetic "future games" panel with the minimal fields required by Q3 logic:
      - Q (schedule pressure index, e.g., rest/back-to-back/long travel proxy)
      - opp_strength (opponent strength proxy)
      - opp_pop (opponent popularity proxy)
      - weekend (0/1)
      - home (0/1)
      - star_base (team star index baseline)
    """
    rng = np.random.default_rng(seed)
    home = rng.integers(0, 2, size=n_games)
    weekend = rng.integers(0, 2, size=n_games)
    Q = rng.beta(2.0, 6.0, size=n_games)  # mostly small schedule pressure
    opp_strength = rng.normal(0.0, 1.0, size=n_games)
    opp_pop = rng.normal(0.0, 1.0, size=n_games)
    star_base = np.full(n_games, 0.50)  # baseline star index of the team

    df = pd.DataFrame({
        "game_id": np.arange(1, n_games + 1),
        "home": home,
        "weekend": weekend,
        "Q": Q,
        "opp_strength": opp_strength,
        "opp_pop": opp_pop,
        "star_base": star_base
    })
    return df


# -----------------------------
# Scenario & Location mapping (from the attachment)
# -----------------------------
def sample_deltaQ_by_travel_level(rng, travel_level: str) -> float:
    travel_level = travel_level.upper()
    if travel_level == "L1":
        return float(rng.uniform(0.00, 0.05))
    if travel_level == "L2":
        return float(rng.uniform(0.05, 0.15))
    if travel_level == "L3":
        return float(rng.uniform(0.15, 0.30))
    raise ValueError("travel_level must be one of L1/L2/L3")


def sample_deltaDemand_by_market_level(rng, market_level: str) -> float:
    market_level = market_level.upper()
    if market_level == "M1":
        return float(rng.normal(0.00, 0.03))
    if market_level == "M2":
        return float(rng.normal(-0.03, 0.04))
    if market_level == "M3":
        return float(rng.normal(-0.07, 0.05))
    raise ValueError("market_level must be one of M1/M2/M3")


def sample_shocks(rng, scenario: str, travel_level: str, market_level: str, use_common_factor: bool) -> dict:
    """
    Four shocks in the EXP pack:
      ΔQ, ΔOpp, ΔDemand, ΔRevShare
    Scenario S1..S4 as in the attachment.
    Optionally add a common factor Z to induce simple correlation between ΔRevShare and ΔDemand.
    """
    scenario = scenario.upper()

    if scenario == "S1":
        dQ = float(rng.uniform(0.00, 0.08))
        dOpp = float(rng.normal(0.00, 0.03))
        dDem = float(rng.normal(0.00, 0.03))
        dRev = float(rng.normal(0.00, 0.02))

    elif scenario == "S2":
        dQ = sample_deltaQ_by_travel_level(rng, travel_level)
        dOpp = float(rng.normal(0.00, 0.03))
        dDem = float(rng.normal(0.00, 0.03))
        dRev = float(rng.normal(0.00, 0.02))

    elif scenario == "S3":
        dDem = sample_deltaDemand_by_market_level(rng, market_level)
        dQ = float(rng.uniform(0.00, 0.08))
        dOpp = float(rng.normal(0.00, 0.03))
        dRev = float(rng.normal(0.00, 0.02))

    elif scenario == "S4":
        dRev = float(rng.normal(0.00, 0.06))
        dQ = float(rng.uniform(0.00, 0.08))
        dOpp = float(rng.normal(0.00, 0.03))
        dDem = float(rng.normal(0.00, 0.03))
    else:
        raise ValueError("scenario must be one of S1/S2/S3/S4")

    if use_common_factor:
        Z = float(rng.normal(0.0, 1.0))
        # As in the attachment suggestion:
        dRev += 0.02 * Z
        dDem -= 0.02 * Z

    return {"dQ": dQ, "dOpp": dOpp, "dDem": dDem, "dRev": dRev}


# -----------------------------
# Core simulation model
# -----------------------------
def calibrate_b0_for_target_wins(games: pd.DataFrame, bS: float, bQ: float, bOpp: float,
                                 S_base: float, target_wins: float) -> float:
    """
    Choose b0 so that baseline expected wins approximately match a target (e.g., 21.47 wins in window).
    Simple binary search on b0.
    """
    Q = games["Q"].values
    opp = games["opp_strength"].values
    logit_no_b0 = bS * S_base + bQ * Q + bOpp * opp

    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p = sigmoid(mid + logit_no_b0)
        wins = p.sum()
        if wins < target_wins:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_deltaS_for_deltaW(games: pd.DataFrame, b0: float, bS: float, bQ: float, bOpp: float,
                            S_base: float, deltaW_target: float) -> float:
    """
    Convert candidate's ΔW into an equivalent shift in team strength S (deltaS),
    so we can propagate wins under different shocks in a coherent way.
    """
    Q = games["Q"].values
    opp = games["opp_strength"].values
    base_logits = b0 + bS * S_base + bQ * Q + bOpp * opp
    p_base = sigmoid(base_logits)
    W_base = p_base.sum()

    # Binary search deltaS
    lo, hi = -3.0, 3.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p_new = sigmoid(base_logits + bS * mid)
        dW = p_new.sum() - W_base
        if dW < deltaW_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def simulate_one_policy(
    games: pd.DataFrame,
    shocks: dict,
    policy: dict,
    candidate: dict,
    # win model parameters
    b0: float, bS: float, bQ: float, bOpp: float, S_base: float,
    # attendance model parameters (log-linear)
    g0: float, gP: float, gStar: float, gHome: float, gWeekend: float, gOppPop: float,
    # finance parameters
    arena_capacity: float,
    ticket_price: float,
    media_rev_m: float,
    sponsor_rev_m: float,
    base_op_cost_m: float,
    travel_cost_per_Q_m: float,
    # DLDM/ICR parameters
    V_m: float,  # valuation in million USD
    leverage_L: float,
    interest_rate: float,
    kappa: float,
    buffer_m: float,
):
    """
    Given one shock draw and one policy+candidate, compute:
      wins, attendance, operating profit, ICR, breach indicator
    """
    # 1) Apply shocks to game features (structure unchanged)
    Qp = games["Q"].values + shocks["dQ"]
    oppp = games["opp_strength"].values + shocks["dOpp"]

    # Candidate affects team strength and star index
    S_eff = S_base + candidate["deltaS"]
    star_eff = games["star_base"].values + policy["star_mult"] * candidate["star"]

    # 2) Win probabilities & expected wins
    logits = b0 + bS * S_eff + bQ * Qp + bOpp * oppp
    p = sigmoid(logits)
    wins = float(p.sum())

    # 3) Attendance (home games only) via log-linear model:
    home = games["home"].values
    weekend = games["weekend"].values
    opp_pop = games["opp_pop"].values

    # Demand shock acts on intercept in log space (attachment convention)
    logA = (
        g0
        + gP * p
        + gStar * star_eff
        + gHome * home
        + gWeekend * weekend
        + gOppPop * opp_pop
        + shocks["dDem"]
    )
    A = np.exp(logA)
    # capacity constraint (cannot exceed arena capacity)
    A = np.minimum(A, arena_capacity)
    # total home attendance
    total_attendance = float((A * home).sum())

    # 4) Finance:
    # Revenue components (million USD)
    ticket_rev_m = (ticket_price * total_attendance) / 1e6
    media_rev_adj_m = media_rev_m * (1.0 + shocks["dRev"])
    total_rev_m = ticket_rev_m + media_rev_adj_m + sponsor_rev_m

    # Costs (million USD)
    travel_cost_m = travel_cost_per_Q_m * float(np.maximum(shocks["dQ"], 0.0)) * len(games)
    op_cost_m = base_op_cost_m + travel_cost_m

    # Interest and ICR (DLDM discipline)
    debt_m = leverage_L * V_m
    interest_m = interest_rate * debt_m

    # EBIT (before interest). Profit after interest.
    ebit_m = total_rev_m - op_cost_m
    profit_m = ebit_m - interest_m

    # ICR = (EBIT + Buffer)/Interest
    icr = float((ebit_m + buffer_m) / (interest_m + 1e-9))
    breach = int(icr < kappa)

    return {
        "wins": wins,
        "attendance": total_attendance,
        "ticket_rev_m": ticket_rev_m,
        "total_rev_m": total_rev_m,
        "op_cost_m": op_cost_m,
        "interest_m": interest_m,
        "profit_m": profit_m,
        "icr": icr,
        "breach": breach,
    }


def summarize_runs(df: pd.DataFrame, prefix: str) -> dict:
    """
    Produce the metrics required by the attachment:
      E[Profit], P(Profit<0), Profit quantiles,
      E[Wins], Wins quantiles,
      P(ICRbreach), ICR tail quantiles
    """
    out = {}
    prof = df[f"{prefix}_profit_m"].values
    wins = df[f"{prefix}_wins"].values
    icr = df[f"{prefix}_icr"].values
    breach = df[f"{prefix}_breach"].values

    out["E_profit_m"] = float(np.mean(prof))
    out["P_profit_neg"] = float(np.mean(prof < 0))
    out["Profit_P5_m"] = float(np.quantile(prof, 0.05))
    out["Profit_P50_m"] = float(np.quantile(prof, 0.50))
    out["Profit_P95_m"] = float(np.quantile(prof, 0.95))

    out["E_wins"] = float(np.mean(wins))
    out["Wins_P5"] = float(np.quantile(wins, 0.05))
    out["Wins_P50"] = float(np.quantile(wins, 0.50))
    out["Wins_P95"] = float(np.quantile(wins, 0.95))

    out["P_breach"] = float(np.mean(breach))
    out["ICR_P5"] = float(np.quantile(icr, 0.05))
    out["ICR_P50"] = float(np.quantile(icr, 0.50))
    out["ICR_P95"] = float(np.quantile(icr, 0.95))
    return out


# -----------------------------
# Plotting helpers (save + show)
# -----------------------------
def plot_profit_box(df: pd.DataFrame, scenario: str, out_dir: Path):
    fig = plt.figure(figsize=(7.6, 5.2))
    ax = fig.add_subplot(111)
    ax.boxplot([df["p0_profit_m"], df["p1_profit_m"]], labels=["Policy-0", "Policy-1"], showmeans=True)
    ax.set_title(f"Profit Distribution (Scenario {scenario})")
    ax.set_xlabel("Policy")
    ax.set_ylabel("Profit (million USD)")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.8)
    fig.tight_layout()
    path = out_dir / f"q3_fig01_profit_box_{scenario}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_wins_hist(df: pd.DataFrame, scenario: str, out_dir: Path):
    fig = plt.figure(figsize=(7.6, 5.2))
    ax = fig.add_subplot(111)
    ax.hist(df["p0_wins"], bins=30, alpha=0.6, label="Policy-0")
    ax.hist(df["p1_wins"], bins=30, alpha=0.6, label="Policy-1")
    ax.set_title(f"Wins Distribution (Scenario {scenario})")
    ax.set_xlabel("Expected Wins (window)")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(True, axis="y", linestyle=":", linewidth=0.8)
    fig.tight_layout()
    path = out_dir / f"q3_fig02_wins_hist_{scenario}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_breach_bar(df: pd.DataFrame, scenario: str, out_dir: Path):
    p0 = df["p0_breach"].mean()
    p1 = df["p1_breach"].mean()
    fig = plt.figure(figsize=(6.6, 4.8))
    ax = fig.add_subplot(111)
    ax.bar(["Policy-0", "Policy-1"], [p0, p1])
    ax.set_title(f"ICR Breach Probability (Scenario {scenario})")
    ax.set_xlabel("Policy")
    ax.set_ylabel("P(ICR breach)")
    for i, v in enumerate([p0, p1]):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, min(1.0, max(p0, p1) + 0.10))
    ax.grid(True, axis="y", linestyle=":", linewidth=0.8)
    fig.tight_layout()
    path = out_dir / f"q3_fig03_breach_bar_{scenario}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_profit_cdf(df: pd.DataFrame, scenario: str, out_dir: Path):
    # ECDF for clearer tail comparison
    def ecdf(x):
        xs = np.sort(x)
        ys = np.arange(1, len(xs)+1) / len(xs)
        return xs, ys

    x0, y0 = ecdf(df["p0_profit_m"].values)
    x1, y1 = ecdf(df["p1_profit_m"].values)

    fig = plt.figure(figsize=(7.6, 5.2))
    ax = fig.add_subplot(111)
    ax.plot(x0, y0, label="Policy-0")
    ax.plot(x1, y1, label="Policy-1")
    ax.set_title(f"Profit ECDF (Scenario {scenario})")
    ax.set_xlabel("Profit (million USD)")
    ax.set_ylabel("CDF")
    ax.legend()
    ax.grid(True, linestyle=":", linewidth=0.8)
    fig.tight_layout()
    path = out_dir / f"q3_fig04_profit_cdf_{scenario}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_location_heatmap_breach(
    games: pd.DataFrame,
    base_rng_seed: int,
    N_loc: int,
    out_dir: Path,
    # fixed scenario logic for location grid:
    # ΔQ from TravelShock (L1/L2/L3) and ΔDemand from MarketShock (M1/M2/M3),
    # ΔOpp, ΔRevShare from mild baseline distributions.
    policies: dict,
    candidates: dict,
    model_params: dict,
    finance_params: dict,
):
    Ls = ["L1", "L2", "L3"]
    Ms = ["M1", "M2", "M3"]

    heat = np.zeros((len(Ls), len(Ms)), dtype=float)
    heat_delta = np.zeros_like(heat)

    for i, L in enumerate(Ls):
        for j, M in enumerate(Ms):
            rng = np.random.default_rng(base_rng_seed + 1000 + 17*i + 97*j)
            breach0 = []
            breach1 = []
            for _ in range(N_loc):
                # location-combined shock draw (consistent with attachment mapping)
                dQ = sample_deltaQ_by_travel_level(rng, L)
                dDem = sample_deltaDemand_by_market_level(rng, M)
                dOpp = float(rng.normal(0.00, 0.03))
                dRev = float(rng.normal(0.00, 0.02))
                shocks = {"dQ": dQ, "dDem": dDem, "dOpp": dOpp, "dRev": dRev}

                r0 = simulate_one_policy(games, shocks, policies["p0"], candidates["p0"], **model_params, **finance_params, **policies["p0"]["icr"])
                r1 = simulate_one_policy(games, shocks, policies["p1"], candidates["p1"], **model_params, **finance_params, **policies["p1"]["icr"])
                breach0.append(r0["breach"])
                breach1.append(r1["breach"])

            p0 = float(np.mean(breach0))
            p1 = float(np.mean(breach1))
            heat[i, j] = p1  # show Policy-1 absolute breach prob
            heat_delta[i, j] = p1 - p0  # improvement (negative is better)

    # Plot two heatmaps: absolute and delta
    fig = plt.figure(figsize=(12.0, 5.0))
    ax1 = fig.add_subplot(1, 2, 1)
    im1 = ax1.imshow(heat, aspect="auto")
    ax1.set_title("P(ICR breach) of Policy-1")
    ax1.set_xticks(range(len(Ms))); ax1.set_xticklabels(Ms)
    ax1.set_yticks(range(len(Ls))); ax1.set_yticklabels(Ls)
    ax1.set_xlabel("MarketShock"); ax1.set_ylabel("TravelShock")
    for i in range(len(Ls)):
        for j in range(len(Ms)):
            ax1.text(j, i, f"{heat[i,j]:.3f}", ha="center", va="center", fontsize=10)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    ax2 = fig.add_subplot(1, 2, 2)
    im2 = ax2.imshow(heat_delta, aspect="auto")
    ax2.set_title("ΔP(breach) = Policy-1 - Policy-0")
    ax2.set_xticks(range(len(Ms))); ax2.set_xticklabels(Ms)
    ax2.set_yticks(range(len(Ls))); ax2.set_yticklabels(Ls)
    ax2.set_xlabel("MarketShock"); ax2.set_ylabel("TravelShock")
    for i in range(len(Ls)):
        for j in range(len(Ms)):
            ax2.text(j, i, f"{heat_delta[i,j]:+.3f}", ha="center", va="center", fontsize=10)
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    path = out_dir / "q3_fig05_location_heatmap_breach.png"
    fig.savefig(path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=".", help="Directory to search for optional candidate csv files.")
    parser.add_argument("--out_dir", type=str, default=".", help="Output directory (default current directory).")
    parser.add_argument("--n", type=int, default=5000, help="MC simulations per scenario (suggest 2000~10000).")
    parser.add_argument("--scenario", type=str, default="all", help="S1/S2/S3/S4/all")
    parser.add_argument("--travel", type=str, default="L2", help="TravelShock level: L1/L2/L3")
    parser.add_argument("--market", type=str, default="M2", help="MarketShock level: M1/M2/M3")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--use_common_factor", action="store_true", help="Enable correlated shocks via a common factor Z.")
    parser.add_argument("--n_games", type=int, default=33, help="Window games count (default 33 as in Q2 window).")
    parser.add_argument("--target_wins", type=float, default=21.47, help="Baseline expected wins for the window (used for calibration).")
    parser.add_argument("--kappa_base", type=float, default=1.50, help="ICR threshold kappa for Policy-0.")
    parser.add_argument("--icr_shift", type=float, default=0.25, help="Policy-1 ICR threshold shift (kappa+shift).")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    setup_matplotlib_font()

    # 1) Load candidates
    cands = load_or_make_candidates(data_dir)

    # 2) Define policies (as in the attachment: stronger risk penalty, stronger star priority, more conservative ICR)
    lam_base = 1.0  # baseline risk penalty (you can tune; Q2 often used a lambda-like weight)
    policy0 = {
        "lam": lam_base,
        "star_mult": 1.00,
        "cost_mult": 0.02,  # cost penalty (per million USD); keep small unless salary data is strong
        "icr": {
            "kappa": float(args.kappa_base),
            "buffer_m": 0.0,          # optional liquidity buffer (million USD)
            "leverage_L": 0.22,       # leverage level used in financing (dimensionless)
            "interest_rate": 0.07,    # annual rate
        }
    }
    policy1 = {
        "lam": lam_base * 1.25,
        "star_mult": 1.15,
        "cost_mult": 0.02,
        "icr": {
            "kappa": float(args.kappa_base + args.icr_shift),
            "buffer_m": 0.0,
            "leverage_L": 0.18,       # more conservative leverage (policy adjustment)
            "interest_rate": 0.07,
        }
    }

    # Candidate selection under each policy
    cand0 = select_candidate(cands, policy0["lam"], policy0["star_mult"], policy0["cost_mult"])
    cand1 = select_candidate(cands, policy1["lam"], policy1["star_mult"], policy1["cost_mult"])

    print("\n[Policy-0] selected candidate:")
    print(cand0[["player_name", "channel", "dW", "risk", "star", "salary_m", "Value"]].to_string(index=False))
    print("\n[Policy-1] selected candidate:")
    print(cand1[["player_name", "channel", "dW", "risk", "star", "salary_m", "Value"]].to_string(index=False))

    # 3) Make a future game panel (synthetic baseline; replace here if you have your own future-games panel)
    games = make_synthetic_future_games(args.n_games, seed=args.seed)
    print("\n[Table] future_games_panel (head):")
    print(games.head(10).to_string(index=False))

    # 4) Win model params (logistic)
    #    We calibrate b0 so baseline expected wins match args.target_wins.
    bS, bQ, bOpp = 1.10, -1.40, -0.70
    S_base = 0.0  # baseline team strength (absorbed by b0 calibration)
    b0 = calibrate_b0_for_target_wins(games, bS, bQ, bOpp, S_base, args.target_wins)

    # Convert ΔW into deltaS so wins propagate under shocks in a coherent way
    deltaS0 = solve_deltaS_for_deltaW(games, b0, bS, bQ, bOpp, S_base, float(cand0["dW"]))
    deltaS1 = solve_deltaS_for_deltaW(games, b0, bS, bQ, bOpp, S_base, float(cand1["dW"]))
    cand0 = cand0.to_dict(); cand1 = cand1.to_dict()
    cand0["deltaS"] = float(deltaS0)
    cand1["deltaS"] = float(deltaS1)

    # 5) Attendance model params (log-linear, English labels only)
    #    log(A) = g0 + gP*p + gStar*Star + gHome*Home + gWeekend*Weekend + gOppPop*OppPop + ΔDemand
    g0, gP, gStar, gHome, gWeekend, gOppPop = 9.50, 0.65, 0.35, 0.20, 0.08, 0.05

    # 6) Finance params (million USD scale)
    #    You can replace these with your Q1/Q2 anchored numbers if you already have them.
    finance_params = dict(
        arena_capacity=18064.0,
        ticket_price=160.0,
        media_rev_m=250.0,
        sponsor_rev_m=120.0,
        base_op_cost_m=320.0,
        travel_cost_per_Q_m=0.25,  # per-unit-Q travel/cost scaling (million USD)
        V_m=11000.0,               # team valuation (million USD)
    )

    model_params = dict(
        b0=b0, bS=bS, bQ=bQ, bOpp=bOpp, S_base=S_base,
        g0=g0, gP=gP, gStar=gStar, gHome=gHome, gWeekend=gWeekend, gOppPop=gOppPop
    )

    policies = {"p0": policy0, "p1": policy1}
    candidates = {"p0": cand0, "p1": cand1}

    # Determine which scenarios to run
    scen_list = ["S1", "S2", "S3", "S4"] if args.scenario.lower() == "all" else [args.scenario.upper()]

    # 7) MC loop (CRN: same shocks for both policies in each replication)
    summary_rows = []
    for scen in scen_list:
        rng = np.random.default_rng(args.seed + hash(scen) % 100000)

        rows = []
        for k in range(args.n):
            shocks = sample_shocks(rng, scen, args.travel, args.market, args.use_common_factor)

            r0 = simulate_one_policy(
                games, shocks, policy0, cand0,
                **model_params,
                **finance_params,
                **policy0["icr"]
            )
            r1 = simulate_one_policy(
                games, shocks, policy1, cand1,
                **model_params,
                **finance_params,
                **policy1["icr"]
            )

            rows.append({
                "scenario": scen,
                "sim_id": k,
                "dQ": shocks["dQ"],
                "dOpp": shocks["dOpp"],
                "dDem": shocks["dDem"],
                "dRev": shocks["dRev"],

                "p0_wins": r0["wins"],
                "p0_attendance": r0["attendance"],
                "p0_profit_m": r0["profit_m"],
                "p0_icr": r0["icr"],
                "p0_breach": r0["breach"],

                "p1_wins": r1["wins"],
                "p1_attendance": r1["attendance"],
                "p1_profit_m": r1["profit_m"],
                "p1_icr": r1["icr"],
                "p1_breach": r1["breach"],
            })

        df = pd.DataFrame(rows)

        # Save detail
        detail_path = out_dir / f"q3_sim_detail_{scen}.csv"
        df.to_csv(detail_path, index=False)
        print(f"\n[Saved] {detail_path}")

        # Summaries
        s0 = summarize_runs(df, "p0")
        s1 = summarize_runs(df, "p1")

        summary = {
            "scenario": scen,
            "policy0_candidate": cand0["player_name"],
            "policy1_candidate": cand1["player_name"],
            **{f"p0_{k}": v for k, v in s0.items()},
            **{f"p1_{k}": v for k, v in s1.items()},
            "Delta_E_profit_m": s1["E_profit_m"] - s0["E_profit_m"],
            "Delta_P_breach": s1["P_breach"] - s0["P_breach"],
            "Delta_E_wins": s1["E_wins"] - s0["E_wins"],
        }
        summary_rows.append(summary)

        # Save per-scenario summary
        summ_path = out_dir / f"q3_summary_{scen}.csv"
        pd.DataFrame([summary]).to_csv(summ_path, index=False)
        print(f"[Saved] {summ_path}")

        # Display core summary to console
        print("\n[Summary] (key metrics)")
        print(pd.DataFrame([{
            "scenario": scen,
            "E_profit_m_p0": s0["E_profit_m"],
            "E_profit_m_p1": s1["E_profit_m"],
            "P_breach_p0": s0["P_breach"],
            "P_breach_p1": s1["P_breach"],
            "E_wins_p0": s0["E_wins"],
            "E_wins_p1": s1["E_wins"],
        }]).to_string(index=False))

        # 8) Plots (save + show)
        plot_profit_box(df, scen, out_dir)
        plot_wins_hist(df, scen, out_dir)
        plot_breach_bar(df, scen, out_dir)
        plot_profit_cdf(df, scen, out_dir)

    # Save combined summary across scenarios
    all_summary = pd.DataFrame(summary_rows)
    all_path = out_dir / "q3_summary_all_scenarios.csv"
    all_summary.to_csv(all_path, index=False)
    print(f"\n[Saved] {all_path}")

    print("\n[Table] q3_summary_all_scenarios:")
    print(all_summary.to_string(index=False))

    # 9) Location heatmap deliverable (L1/L2/L3 x M1/M2/M3)
    #    This matches the attachment requirement: visualize how location intensifies tail risk.
    plot_location_heatmap_breach(
        games=games,
        base_rng_seed=args.seed,
        N_loc=max(800, args.n // 5),  # smaller MC for grid
        out_dir=out_dir,
        policies={"p0": {"star_mult": policy0["star_mult"], "icr": policy0["icr"]},
                  "p1": {"star_mult": policy1["star_mult"], "icr": policy1["icr"]}},
        candidates={"p0": cand0, "p1": cand1},
        model_params=model_params,
        finance_params=finance_params
    )

    print("\n[DONE] Q3 expansion MC finished.")


if __name__ == "__main__":
    main()
