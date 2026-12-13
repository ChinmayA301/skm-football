"""SKM v4 — position-relative competence.

The founding SKM thesis was to measure **position-specific success and
competence**, not to reward attacking intent. v1–v3 drifted from that: the
value backbone is VAEP ΔP (an attacking/scoring-probability signal), and the
later layers (D/C/R multipliers, position priors, position z-scoring) only
scale or re-rank that offense-skewed quantity. So a ball-winning midfielder
whose actions carry low ΔP stays buried no matter how you normalise.

v4 changes the *baseline*, not the scaling. Each action is scored by how it
compares to what a **positional peer** does with the **same action type** —
so competence, not raw attacking value, is the unit:

    z(action) = (value − mean_value[position, action_type])
                / std_value[position, action_type]

A defensive midfielder's interception is judged against other defensive
midfielders' interceptions; a striker's shot against other strikers' shots.
Doing your position's job better than peers scores well even when the
absolute ΔP is small; a league-average striker's shots score ~0 because
they are exactly what a striker is expected to produce.

Per-action z-scores are shrunk toward 0 by sample size (a player needs
enough of an action type before their deviation counts), then aggregated to
a per-player competence rating that is position-fair by construction, and
shrunk once more by the player's total action count (``PLAYER_SHRINKAGE_K``)
so a small sample can't top the table on a few standout actions.

`value_col` defaults to `skm` but can be `delta_p` or any per-action value.
Requires a `position_group` column on the actions (see
`skm.models.weights.map_position_group` / `attach_player_positions`).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from skm.config import ACTIONS_SCORED_PARQUET, DATA_PROCESSED

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PLAYER_COMPETENCE_PARQUET = DATA_PROCESSED / "player_competence.parquet"

SHRINKAGE_K = 20  # a player needs ~K actions of a type before full weight
# Player-level shrinkage: competence × n / (n + K) over all of a player's
# actions, so a thin sample can't top the table. K chosen on held-out data:
# split games in half, score one half, predict the other half's raw
# competence. K=400 beat no player-level shrinkage on 4/4 random splits
# (+0.007..+0.035 Spearman) and beat raising SHRINKAGE_K instead.
PLAYER_SHRINKAGE_K = 400
MIN_BUCKET = 30  # (position, action_type) buckets smaller than this are pooled


def _action_type_names(actions: pd.DataFrame) -> pd.Series:
    if "type_name" in actions:
        return actions["type_name"]
    from socceraction.spadl import config as spadl_config

    # Only the action type is needed; this avoids add_names' requirement for
    # result and body-part columns.
    return actions["type_id"].map(dict(enumerate(spadl_config.actiontypes)))


def competence_scores(
    actions: pd.DataFrame,
    value_col: str = "skm",
    min_actions: int = 400,
    shrinkage_k: int = SHRINKAGE_K,
    include_substitutes: bool = True,
    player_shrinkage_k: float = PLAYER_SHRINKAGE_K,
    rank_based: bool = False,
) -> pd.DataFrame:
    """
    Per-player position-relative competence.

    Returns one row per player: competence (shrunk mean action z-score),
    n_actions, pos, and the raw per-action z sum for reference.

    Lineups give a position only for starters, so actions from substitute
    appearances arrive with no ``position_group``. With
    ``include_substitutes`` (default) they take the player's modal position
    across their own actions (the rule v3 uses) and count toward both the
    score and the ``min_actions`` threshold. Starts are still judged against
    the position actually started in. Players who never started have no
    observed position and stay excluded.
    """
    from skm.models.phase6 import primary_positions

    df = actions.copy()
    df["type_name"] = _action_type_names(actions).to_numpy()
    primary = primary_positions(df)
    if include_substitutes:
        df["position_group"] = df["position_group"].fillna(df["player_id"].map(primary))
    df = df[df["player_id"].notna() & df["position_group"].notna()].copy()
    df["val"] = df[value_col].fillna(0.0)
    if rank_based:
        # Score each action by its percentile among peer actions (same position,
        # same type) before z-scoring. Per-action values are heavy-tailed, so a
        # few extreme actions dominated a player's mean; ranks keep the ordering
        # and drop the tail noise. Split-half reliability (score half a player's
        # games, correlate with the other half): 0.27 raw -> 0.44 rank-based,
        # higher on 4/4 random splits. Off by default: it also redefines the
        # metric (top 40: 15 CB / 6 attackers vs 6 / 15; rho(VAEP) 0.40 -> 0.12,
        # rho(progressive) 0.25 -> 0.45, rho(G+A) 0.03 -> -0.15).
        df["val"] = df.groupby(["position_group", "type_name"])["val"].rank(pct=True)

    # Baseline per (position, action_type): mean & std over ALL players.
    grp = df.groupby(["position_group", "type_name"])["val"]
    stats = grp.agg(["mean", "std", "size"]).rename(
        columns={"mean": "b_mean", "std": "b_std", "size": "b_n"}
    )
    # Pool tiny buckets to the position-level baseline to avoid noise.
    pos_stats = df.groupby("position_group")["val"].agg(["mean", "std"]).rename(
        columns={"mean": "p_mean", "std": "p_std"}
    )
    stats = stats.join(pos_stats, on="position_group")
    small = stats["b_n"] < MIN_BUCKET
    stats.loc[small, "b_mean"] = stats.loc[small, "p_mean"]
    stats.loc[small, "b_std"] = stats.loc[small, "p_std"]

    df = df.join(stats[["b_mean", "b_std"]], on=["position_group", "type_name"])
    std = df["b_std"].replace(0, np.nan)
    df["z"] = ((df["val"] - df["b_mean"]) / std).fillna(0.0)
    # clip extreme single-action z to keep the aggregate robust
    df["z"] = df["z"].clip(-5, 5)

    # Aggregate per (player, action_type): mean z, shrunk by count.
    pt = df.groupby(["player_id", "type_name"]).agg(
        z_mean=("z", "mean"), n=("z", "size"), pos=("position_group", "first")
    )
    pt["z_shrunk"] = pt["z_mean"] * (pt["n"] / (pt["n"] + shrinkage_k))

    # Player competence: volume-weighted mean of per-type shrunk z, weighted by
    # how much the player actually does each type (so it reflects their real job).
    def _agg(g):
        w = g["n"]
        return pd.Series(
            {
                "competence": float(np.average(g["z_shrunk"], weights=w)),
                "n_actions": int(w.sum()),
                "pos": primary.get(g.name, g["pos"].iloc[0]),
            }
        )

    board = pt.groupby("player_id").apply(_agg, include_groups=False).reset_index()
    board["competence_raw"] = board["competence"]
    board["competence"] = board["competence_raw"] * (
        board["n_actions"] / (board["n_actions"] + player_shrinkage_k)
    )
    board = board[board["n_actions"] >= min_actions].copy()
    board["competence_rank"] = board["competence"].rank(ascending=False)
    return board.sort_values("competence", ascending=False)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="SKM v4 position-relative competence")
    parser.add_argument("--actions-input", default=str(ACTIONS_SCORED_PARQUET))
    parser.add_argument("--output", default=str(PLAYER_COMPETENCE_PARQUET))
    parser.add_argument("--value-col", default="skm")
    parser.add_argument("--min-actions", type=int, default=400)
    parser.add_argument("--player-shrinkage-k", type=float, default=PLAYER_SHRINKAGE_K,
                        help="Shrink competence by n/(n+K) over a player's actions (0 = off)")
    parser.add_argument("--rank-based", action="store_true",
                        help="Score actions by within-peer percentile (more reliable; reweights toward consistency)")
    parser.add_argument("--starters-only", action="store_true",
                        help="Drop actions from substitute appearances (no lineup position)")
    args = parser.parse_args(argv)

    actions = pd.read_parquet(args.actions_input)
    board = competence_scores(
        actions,
        value_col=args.value_col,
        min_actions=args.min_actions,
        include_substitutes=not args.starters_only,
        player_shrinkage_k=args.player_shrinkage_k,
        rank_based=args.rank_based,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    board.to_parquet(args.output, index=False)
    logger.info("Wrote competence for %s players → %s", len(board), args.output)
    print("\nTop 15 by competence:")
    print(board.head(15).to_string(index=False))
    print("\nPer-position representation in top 40:")
    print(board.head(40)["pos"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
