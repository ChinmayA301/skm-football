"""Phase 2 evaluation: split-half reliability of competence vs SKM-AQ.

Games are split in half at random (4 seeds). Each metric is computed on both
halves, and the player scores are correlated (Spearman), using players with
≥100 actions in each half. Two numbers are reported:

* pooled: across all players
* within-position: per primary position, weighted by player count. Pooled
  reliability can be bought by measuring *role*: a metric that ranks every
  centre-back above every winger is perfectly "reliable" and says nothing
  about skill.

    python scripts/aq_reliability.py            # fits SKM-AQ (slow, ~minutes)
    python scripts/aq_reliability.py --aq-cache aq.parquet
"""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from skm.config import ACTIONS_SCORED_PARQUET, DATA_PROCESSED
from skm.models.action_quality import action_quality
from skm.models.competence import competence_scores
from skm.models.phase6 import primary_positions


def reliability(acts: pd.DataFrame, score, prim: pd.Series, seeds: int = 4, min_n: int = 100):
    games = np.sort(acts["game_id"].unique())
    rng = np.random.default_rng(1)
    pooled, within = [], []
    for _ in range(seeds):
        half = set(rng.permutation(games)[: len(games) // 2])
        a, b = acts[acts.game_id.isin(half)], acts[~acts.game_id.isin(half)]
        na, nb = a.player_id.value_counts(), b.player_id.value_counts()
        sa, sb = score(a), score(b)
        j = [p for p in na.index.intersection(nb.index)
             if na[p] >= min_n and nb[p] >= min_n and p in sa.index and p in sb.index]
        pooled.append(spearmanr(sa[j], sb[j])[0])
        df = pd.DataFrame({"a": sa[j].to_numpy(), "b": sb[j].to_numpy(), "pos": prim.reindex(j).to_numpy()})
        groups = [g for _, g in df.groupby("pos") if len(g) >= 8]
        within.append(sum(spearmanr(g.a, g.b)[0] * len(g) for g in groups) / sum(len(g) for g in groups))
    return float(np.mean(pooled)), float(np.mean(within)), np.round(within, 2)


def main(argv=None) -> int:
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--aq-cache", help="Parquet of (game_id, action_id, aq_situation); written if missing")
    args = p.parse_args(argv)

    acts = pd.read_parquet(ACTIONS_SCORED_PARQUET)
    games = pd.read_parquet(DATA_PROCESSED / "games.parquet")
    cache = Path(args.aq_cache) if args.aq_cache else None
    if cache and cache.exists():
        acts = acts.merge(pd.read_parquet(cache)[["game_id", "action_id", "aq_situation"]], on=["game_id", "action_id"])
    else:
        acts["aq_situation"] = action_quality(acts, games, "delta_p", "situation")["aq"].to_numpy()
        if cache:
            acts[["game_id", "action_id", "aq_situation"]].to_parquet(cache, index=False)

    prim = pd.Series(primary_positions(acts))
    pos = acts["position_group"].fillna(acts["player_id"].map(prim))
    acts["dp_pct"] = acts.groupby([pos, acts.type_id]).delta_p.rank(pct=True)
    acts["aq_pct"] = acts.groupby([pos, acts.type_id]).aq_situation.rank(pct=True)
    acts["dp_pct_type"] = acts.groupby(acts.type_id).delta_p.rank(pct=True)

    def competence(d):
        return competence_scores(d, value_col="skm", min_actions=1, player_shrinkage_k=0).set_index("player_id").competence

    scorers = {
        "competence (z, default)": competence,
        "competence (rank-based)": lambda d: d.groupby("player_id").dp_pct.mean(),
        "SKM-AQ situation, raw": lambda d: d.groupby("player_id").aq_situation.mean(),
        "SKM-AQ situation, rank": lambda d: d.groupby("player_id").aq_pct.mean(),
        "rank by type only": lambda d: d.groupby("player_id").dp_pct_type.mean(),
    }
    print(f"{'metric':26s} {'pooled':>7s} {'within-pos':>10s}")
    for name, f in scorers.items():
        pooled, within, per_split = reliability(acts, f, prim)
        print(f"{name:26s} {pooled:7.3f} {within:10.3f}  {per_split}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
