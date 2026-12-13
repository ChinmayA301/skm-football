"""SKM-AQ (v6 Phase 2) — value above the situational expectation.

Competence (v4) compares a player's action value with what positional peers
get from the *same action type*. That baseline ignores where and under what
circumstances the action happened: a centre-back's pass from his own box and a
playmaker's pass into the box share one baseline, so competence partly
measures who gets the easy situations.

SKM-AQ replaces the bucket mean with a learned situational expectation:

    AQ(action) = ΔP − E[ΔP | X]

where X is the **pre-action context** — what the player was faced with, not
what they did with it:

* ``situation`` (default): location, distance/angle to goal, game clock,
  score difference, pressure (StatsBomb flag plus 360 defender counts where
  available) and the player's position group. AQ then credits both the choice
  of action and its execution.
* ``decision``: situation + action type. AQ credits execution and the choice
  of target, not the choice of action type.
* ``execution``: decision + intended end location. AQ credits execution only
  (did the pass/shot achieve what such an attempt usually does?).

E[ΔP | X] is fit **out of fold by game** (GroupKFold), so no action's
expectation is learned from the action itself or its own match. Player AQ is
the mean action AQ shrunk by sample size, ``mean × n / (n + K)``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from skm.config import ACTIONS_SCORED_PARQUET, DATA_PROCESSED

logger = logging.getLogger(__name__)

PLAYER_AQ_PARQUET = DATA_PROCESSED / "player_aq.parquet"
FEATURE_SETS = ("situation", "decision", "execution")
PLAYER_SHRINKAGE_K = 400  # same scale as competence; see tune notes in docs/RESULTS.md
POSITION_CODES = {"GK": 0, "CB": 1, "FB": 2, "DM": 3, "CM": 4, "AM": 5, "W": 6, "ST": 7}

SITUATION = ["start_x", "start_y", "goal_dist", "goal_angle", "period_id", "minute", "score_diff",
             "under_pressure", "nearest_def_m", "n_def_5m", "n_def_ahead", "pos_code"]


def _goals_for(actions: pd.DataFrame) -> pd.Series:
    """Team id credited with a goal on each action (NaN when none)."""
    from socceraction.spadl import config as spadl

    shot_ids = {spadl.actiontypes.index(t) for t in ("shot", "shot_freekick", "shot_penalty")}
    success, owngoal = spadl.results.index("success"), spadl.results.index("owngoal")
    goal = actions["type_id"].isin(shot_ids) & (actions["result_id"] == success)
    own = actions["result_id"] == owngoal
    credited = pd.Series(np.nan, index=actions.index)
    credited[goal] = actions.loc[goal, "team_id"]
    credited[own] = -actions.loc[own, "team_id"]  # marker: opponent of this team
    return credited


def score_diff_before(actions: pd.DataFrame, games: pd.DataFrame) -> pd.Series:
    """Acting team's goal difference before each action (regulation + ET)."""
    a = actions.sort_values(["game_id", "period_id", "time_seconds", "action_id"])
    home = a["game_id"].map(games.set_index("game_id")["home_team_id"])
    credited = _goals_for(a)
    home_goal = ((credited == home) | ((credited < 0) & (-credited != home))).astype(int)
    away_goal = (credited.notna() & ~home_goal.astype(bool)).astype(int)
    home_before = home_goal.groupby(a["game_id"]).cumsum() - home_goal
    away_before = away_goal.groupby(a["game_id"]).cumsum() - away_goal
    diff = np.where(a["team_id"] == home, home_before - away_before, away_before - home_before)
    return pd.Series(diff, index=a.index).reindex(actions.index)


def context_features(
    actions: pd.DataFrame,
    games: pd.DataFrame,
    feature_set: str = "situation",
    extra: Sequence[str] = (),
) -> pd.DataFrame:
    """Pre-action context X, with every team attacking left→right.

    ``extra`` names additional pre-action columns on ``actions`` to include
    as they are (e.g. ``opp_elo``, the opponent's pre-match Elo).
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}")
    home = actions["game_id"].map(games.set_index("game_id")["home_team_id"])
    away = (actions["team_id"] != home).to_numpy()
    X = pd.DataFrame(index=actions.index)
    sx, sy = actions["start_x"].to_numpy(float), actions["start_y"].to_numpy(float)
    ex, ey = actions["end_x"].to_numpy(float), actions["end_y"].to_numpy(float)
    X["start_x"], X["start_y"] = np.where(away, 105 - sx, sx), np.where(away, 68 - sy, sy)
    dx, dy = 105 - X["start_x"], (34 - X["start_y"]).abs()
    X["goal_dist"] = np.hypot(dx, dy)
    X["goal_angle"] = np.arctan2(7.32 * dx, dx**2 + dy**2 - (7.32 / 2) ** 2)
    X["period_id"] = actions["period_id"]
    X["minute"] = actions["time_seconds"] / 60 + np.where(actions["period_id"] >= 2, 45, 0)
    X["score_diff"] = score_diff_before(actions, games).clip(-3, 3)
    for c in ("under_pressure", "nearest_def_m", "n_def_5m", "n_def_ahead"):
        X[c] = actions[c].astype(float) if c in actions else np.nan
    pos = actions["position_group"] if "position_group" in actions else pd.Series(index=actions.index, dtype=object)
    X["pos_code"] = pos.map(POSITION_CODES).astype(float)
    for c in extra:
        X[c] = actions[c].astype(float)
    if feature_set in ("decision", "execution"):
        X["type_id"] = actions["type_id"]
    if feature_set == "execution":
        X["end_x"], X["end_y"] = np.where(away, 105 - ex, ex), np.where(away, 68 - ey, ey)
    return X


BLOCK_COLS = ("opp_def_height", "possession_share", "final_third_share", "opp_def_height_season")
DEFENSIVE_TYPES = ("tackle", "interception", "clearance", "foul")


def block_features(actions: pd.DataFrame, games: pd.DataFrame, window_s: float = 600.0) -> pd.DataFrame:
    """Event-only proxies for how deep the opponent is defending, before each action.

    Without freeze frames a low block is invisible to the expectation model,
    so attackers of dominant teams get a high location-based expectation for
    actions taken against a packed box. These proxies use only actions
    *before* the current one in the same game (window ``window_s`` seconds of
    game clock), plus a season-level prior from the opponent's other games:

    - ``opp_def_height``: mean distance from their own goal-line (metres) of
      the opponent's tackles, interceptions, clearances and fouls in the
      window. Low = deep block.
    - ``possession_share``: the acting team's share of all actions in the window.
    - ``final_third_share``: share of the acting team's actions in the window
      that start in the attacking third.
    - ``opp_def_height_season``: the opponent's mean defensive-action height
      over its *other* games in the same competition-season (leave-one-game-out).

    Inputs are in the SPADL home-attacks-right frame; output rows align with
    ``actions.index``. Window values are NaN when the window is empty.
    """
    from socceraction.spadl import config as spadl

    g = games.set_index("game_id")
    a = actions[["game_id", "team_id", "period_id", "time_seconds", "type_id", "start_x"]].copy()
    a["_pos"] = np.arange(len(a))
    sort_cols = ["game_id", "action_id"] if "action_id" in actions else ["game_id", "period_id", "time_seconds"]
    a[sort_cols] = actions[sort_cols]
    a = a.sort_values(sort_cols, kind="stable")
    home_id = a["game_id"].map(g["home_team_id"]).to_numpy()
    away_id = a["game_id"].map(g["away_team_id"]).to_numpy()
    is_home = a["team_id"].to_numpy() == home_id
    x = np.where(is_home, a["start_x"].to_numpy(float), 105.0 - a["start_x"].to_numpy(float))
    def_ids = [spadl.actiontypes.index(t) for t in DEFENSIVE_TYPES]
    is_def = a["type_id"].isin(def_ids).to_numpy()

    # Monotone game clock, offset per game so windows never cross games.
    t = ((a["period_id"].to_numpy() - 1) * 2700.0 + a["time_seconds"].to_numpy(float))
    gid = pd.factorize(a["game_id"])[0]
    t = pd.Series(t).groupby(gid).cummax().to_numpy() + gid * 1e6
    start = np.searchsorted(t, t - window_s, side="left")
    idx = np.arange(len(a))

    def window_sum(v):
        c = np.concatenate([[0.0], np.cumsum(v, dtype=float)])
        return c[idx] - c[start]  # actions in [start, i), i.e. strictly before i

    n_all = window_sum(np.ones(len(a)))
    n_home = window_sum(is_home)
    home_def_n, home_def_x = window_sum(is_def & is_home), window_sum(np.where(is_def & is_home, x, 0))
    away_def_n, away_def_x = window_sum(is_def & ~is_home), window_sum(np.where(is_def & ~is_home, x, 0))
    home_ft_n, away_ft_n = window_sum(is_home & (x > 70)), window_sum(~is_home & (x > 70))
    with np.errstate(invalid="ignore", divide="ignore"):
        opp_h = np.where(is_home, away_def_x / away_def_n, home_def_x / home_def_n)
        share = np.where(is_home, n_home / n_all, (n_all - n_home) / n_all)
        own_n = np.where(is_home, n_home, n_all - n_home)
        ft = np.where(is_home, home_ft_n, away_ft_n) / own_n

    # Season prior: opponent's defensive height in its other games.
    d = pd.DataFrame({"game_id": a["game_id"].to_numpy(), "team_id": a["team_id"].to_numpy(), "x": x})[is_def]
    d["cs"] = d["game_id"].map(g["comp"].astype(str) + "_" + g["season"].astype(str)) if "comp" in g else "all"
    per_game = d.groupby(["cs", "team_id", "game_id"])["x"].agg(["sum", "count"])
    season = per_game.groupby(level=["cs", "team_id"]).transform("sum")
    loo = ((season["sum"] - per_game["sum"]) / (season["count"] - per_game["count"])).rename("v")
    loo = loo.reset_index(level="cs", drop=True)
    opp_id = np.where(is_home, away_id, home_id)
    key = pd.MultiIndex.from_arrays([opp_id, a["game_id"].to_numpy()], names=["team_id", "game_id"])
    season_h = loo.reindex(key).to_numpy()

    out = pd.DataFrame({"opp_def_height": opp_h, "possession_share": share, "final_third_share": ft,
                        "opp_def_height_season": season_h}, index=a["_pos"].to_numpy())
    out = out.sort_index()
    out.index = actions.index
    return out


def expected_value(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_folds: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """Out-of-fold E[y | X], folds grouped by game."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold

    cat = [X.columns.get_loc("type_id")] if "type_id" in X else None
    pred = np.empty(len(X))
    for train, test in GroupKFold(n_splits=n_folds).split(X, y, groups):
        m = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=200,
            l2_regularization=1.0, categorical_features=cat, random_state=seed,
        )
        m.fit(X.iloc[train], y.iloc[train])
        pred[test] = m.predict(X.iloc[test])
    return pred


def action_quality(
    actions: pd.DataFrame,
    games: pd.DataFrame,
    value_col: str = "delta_p",
    feature_set: str = "situation",
    n_folds: int = 5,
    extra: Sequence[str] = (),
) -> pd.DataFrame:
    """Add ``aq_expected`` and ``aq`` (= value − expected) to the actions."""
    X = context_features(actions, games, feature_set, extra)
    y = actions[value_col].astype(float)
    out = actions.copy()
    out["aq_expected"] = expected_value(X, y, actions["game_id"], n_folds=n_folds)
    out["aq"] = y - out["aq_expected"]
    return out


def player_aq(
    actions: pd.DataFrame,
    shrinkage_k: float = PLAYER_SHRINKAGE_K,
    min_actions: int = 1,
    value_col: str = "aq",
) -> pd.DataFrame:
    """Per-player AQ: mean action AQ, shrunk by sample size, plus totals."""
    g = actions.groupby("player_id")[value_col]
    out = pd.DataFrame({"n_actions": g.size(), "aq_total": g.sum(), "aq_mean_raw": g.mean()})
    out["aq_per100"] = out["aq_mean_raw"] * out["n_actions"] / (out["n_actions"] + shrinkage_k) * 100
    out = out[out["n_actions"] >= min_actions]
    return out.sort_values("aq_per100", ascending=False).reset_index()


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="SKM-AQ: value above the situational expectation")
    p.add_argument("--actions", default=str(ACTIONS_SCORED_PARQUET))
    p.add_argument("--games", default=str(DATA_PROCESSED / "games.parquet"))
    p.add_argument("--value-col", default="delta_p")
    p.add_argument("--feature-set", default="situation", choices=FEATURE_SETS)
    p.add_argument("--min-actions", type=int, default=400)
    p.add_argument("--output", default=str(PLAYER_AQ_PARQUET))
    args = p.parse_args(argv)
    actions, games = pd.read_parquet(args.actions), pd.read_parquet(args.games)
    scored = action_quality(actions, games, args.value_col, args.feature_set)
    players = player_aq(scored, min_actions=args.min_actions)
    names = DATA_PROCESSED / "player_names.parquet"
    if names.exists():
        players = players.merge(pd.read_parquet(names), on="player_id", how="left")
    players.to_parquet(args.output, index=False)
    logger.info("Wrote %s players to %s", len(players), args.output)
    print(players.head(20).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
