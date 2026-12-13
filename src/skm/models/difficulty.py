"""Difficulty multiplier D from completion probability.

SPADL keeps every action in a single frame where the home team attacks
towards x = 105 and the away team towards x = 0. The completion model uses
raw start/end coordinates as features, so actions are first converted to a
per-team left-to-right frame (see `to_left_to_right`); otherwise a pass into
the final third would share feature values with a pass into the team's own
third. Only `dist` is direction-invariant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from skm.config import D_CLIP

ON_BALL_TYPES = {
    "pass",
    "cross",
    "dribble",
    "shot",
    "shot_penalty",
    "shot_freekick",
    "keeper_save",
}


SPADL_FIELD_LENGTH = 105.0
SPADL_FIELD_WIDTH = 68.0
_X_COLS = ("start_x", "end_x")
_Y_COLS = ("start_y", "end_y")


def _home_team_ids(games: pd.DataFrame) -> pd.Series:
    """home_team_id keyed by game_id, whether games is indexed by it or not."""
    if "game_id" in games.columns:
        games = games.set_index("game_id")
    return games["home_team_id"]


def to_left_to_right(actions: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Mirror away-team actions so every team attacks left to right.

    Vectorised equivalent of applying `socceraction.spadl.play_left_to_right`
    game by game: rows where team_id != the game's home_team_id get
    x -> 105 - x and y -> 68 - y. The returned frame keeps `actions`' index.
    """
    home = actions["game_id"].map(_home_team_ids(games))
    if home.isna().any():
        missing = sorted(actions.loc[home.isna(), "game_id"].unique().tolist())
        raise ValueError(f"games has no home_team_id for game_id(s) {missing[:5]}")
    away = (actions["team_id"] != home).to_numpy()
    out = actions.copy()
    for col in _X_COLS:
        out.loc[away, col] = SPADL_FIELD_LENGTH - out.loc[away, col]
    for col in _Y_COLS:
        out.loc[away, col] = SPADL_FIELD_WIDTH - out.loc[away, col]
    return out


def _action_features(actions: pd.DataFrame) -> pd.DataFrame:
    """Build features for completion / success probability."""
    df = actions.copy()
    df["dist"] = np.sqrt(
        (df["end_x"] - df["start_x"]) ** 2 + (df["end_y"] - df["start_y"]) ** 2
    ).fillna(0)
    df["success"] = (df["result_name"] == "success").astype(int)
    df["under_pressure"] = df.get("under_pressure", False).fillna(False).astype(int)
    return df


def fit_difficulty_model(actions: pd.DataFrame, games: pd.DataFrame) -> tuple:
    """Train logistic model; return (model, scaler, feature_cols).

    `games` supplies home_team_id per game_id, used to put every action in
    the acting team's left-to-right frame before fitting.
    """
    import socceraction.spadl as spadl

    named = spadl.add_names(to_left_to_right(actions, games))
    train = named[named["type_name"].isin(ON_BALL_TYPES)].copy()
    train = train[train["type_name"].isin(["pass", "cross", "dribble"])]

    if len(train) < 500:
        train = named[named["type_name"].isin(ON_BALL_TYPES)].copy()

    train = _action_features(train)
    feature_cols = ["start_x", "start_y", "end_x", "end_y", "dist", "under_pressure"]
    X = train[feature_cols].fillna(0)
    y = train["success"]

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = LogisticRegression(max_iter=500, class_weight="balanced")
    model.fit(Xs, y)
    return model, scaler, feature_cols


def compute_difficulty(
    actions: pd.DataFrame,
    games: pd.DataFrame,
    model=None,
    scaler=None,
    feature_cols=None,
) -> pd.Series:
    """D_i = 1 / P(success), clipped to D_CLIP; index-aligned with `actions`."""
    if model is None:
        model, scaler, feature_cols = fit_difficulty_model(actions, games)

    import socceraction.spadl as spadl

    named = spadl.add_names(to_left_to_right(actions, games))
    df = _action_features(named)
    X = df[feature_cols].fillna(0)
    Xs = scaler.transform(X)

    p_success = model.predict_proba(Xs)[:, 1]
    p_success = np.clip(p_success, 0.05, 0.95)
    d = 1.0 / p_success
    d = np.clip(d, D_CLIP[0], D_CLIP[1])
    return pd.Series(d, index=actions.index)
