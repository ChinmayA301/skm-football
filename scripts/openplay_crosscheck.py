"""Cross-provider check: OpenPlay-trained VAEP vs StatsBomb-trained VAEP.

Both providers cover WC 2022 and Euro 2024. This script

1. converts the OpenPlay events for those tournaments to SPADL,
2. trains VAEP on the OpenPlay SPADL (same settings as the StatsBomb model),
3. matches matches by team pair and players by their on-pitch footprint
   (OpenPlay carries no player names), and
4. compares team-game and player-tournament VAEP between the two providers.

If the two disagree badly, cross-league conclusions drawn from OpenPlay
(docs/ELITE_ATTACKER_STUDY.md) would be provider artefacts. Results go to
docs/OPENPLAY_AUDIT.md.

    python scripts/openplay_crosscheck.py --openplay-dir data/raw/openplay
"""

from __future__ import annotations

import argparse
import logging
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from skm.config import DATA_PROCESSED
from skm.data import openplay
from skm.models.vaep_delta import rate_all_actions, train_vaep

TOURNAMENTS = {"wc_2022": "FIFA World Cup", "euro_2024": "UEFA Euro"}
FOOTPRINT = ["n", "x", "y", "t0", "t1"]


def fold(s) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()


def openplay_team_names(dest: Path, games: pd.DataFrame) -> dict:
    fx = pd.read_csv(dest / "openplay__openplay_fixture.csv.gz")
    pn = pd.read_csv(dest / "canonical__party_name.csv.gz").drop_duplicates("party_id")
    party = dict(zip(pn["party_id"], pn["name"].map(fold)))
    fx = fx[fx["provider_match_id"].isin(games["game_id"])]
    tm = dict(zip(fx["provider_home_team_id"], fx["canonical_home_party_id"]))
    tm |= dict(zip(fx["provider_away_team_id"], fx["canonical_away_party_id"]))
    return {int(k): party.get(v) for k, v in tm.items() if pd.notna(k)}


def statsbomb_team_names(games: pd.DataFrame) -> dict:
    ev = pd.read_parquet(DATA_PROCESSED / "events.parquet", columns=["match_id", "home_team", "away_team"])
    ev = ev.drop_duplicates("match_id").set_index("match_id")
    out = {}
    for g in games.itertuples():
        if g.game_id in ev.index:
            out[int(g.home_team_id)] = fold(ev.at[g.game_id, "home_team"])
            out[int(g.away_team_id)] = fold(ev.at[g.game_id, "away_team"])
    return out


def left_to_right(actions: pd.DataFrame, home: pd.Series) -> pd.DataFrame:
    """Every team attacking left→right (SPADL flips away teams)."""
    a = actions.copy()
    away = a["team_id"].to_numpy() != a["game_id"].map(home).to_numpy()
    a.loc[away, "start_x"] = 105 - a.loc[away, "start_x"]
    a.loc[away, "start_y"] = 68 - a.loc[away, "start_y"]
    return a


def footprints(a: pd.DataFrame) -> pd.DataFrame:
    t = a["time_seconds"] + (a["period_id"] - 1) * 2700
    return (
        a.assign(t=t)
        .groupby(["game_id", "team_id", "player_id"])
        .agg(n=("t", "size"), x=("start_x", "mean"), y=("start_y", "mean"), t0=("t", "min"), t1=("t", "max"))
        .reset_index()
    )


def match_players(op_fp: pd.DataFrame, sb_fp: pd.DataFrame, pairs: list) -> pd.DataFrame:
    """Hungarian assignment per team-game on standardised footprints, then a
    majority vote across games. Returns op_player → sb_player with purity."""
    scale = pd.concat([op_fp[FOOTPRINT], sb_fp[FOOTPRINT]]).std()
    votes = []
    for op_g, op_t, sb_g, sb_t in pairs:
        o = op_fp[(op_fp.game_id == op_g) & (op_fp.team_id == op_t)]
        s = sb_fp[(sb_fp.game_id == sb_g) & (sb_fp.team_id == sb_t)]
        if o.empty or s.empty:
            continue
        ov, sv = (o[FOOTPRINT] / scale).to_numpy(), (s[FOOTPRINT] / scale).to_numpy()
        cost = np.sqrt(((ov[:, None, :] - sv[None, :, :]) ** 2).sum(-1))
        r, c = linear_sum_assignment(cost)
        votes += [(o.player_id.iloc[i], s.player_id.iloc[j], cost[i, j]) for i, j in zip(r, c)]
    v = pd.DataFrame(votes, columns=["op_player", "sb_player", "cost"])
    counts = v.groupby(["op_player", "sb_player"]).size().rename("votes").reset_index()
    total = counts.groupby("op_player")["votes"].transform("sum")
    best = counts.loc[counts.groupby("op_player")["votes"].idxmax()].copy()
    best["games"] = total[best.index].to_numpy()
    best["purity"] = best["votes"] / best["games"]
    return best


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    warnings.filterwarnings("ignore", category=FutureWarning)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--openplay-dir", default=str(openplay.OPENPLAY_DIR))
    p.add_argument("--min-actions", type=int, default=150)
    p.add_argument(
        "--retrain-statsbomb", action="store_true",
        help="Retrain the StatsBomb VAEP on the same tournament games instead of using the pipeline's model",
    )
    args = p.parse_args(argv)
    dest = Path(args.openplay_dir)

    # OpenPlay side
    op_actions, op_games = openplay.load_and_convert(list(TOURNAMENTS), dest)
    op_actions["action_id"] = op_actions.groupby("game_id").cumcount()
    op_games_i = op_games.set_index("game_id")
    model = train_vaep(op_games_i, op_actions)
    op_rated = rate_all_actions(op_games_i, op_actions, model)

    # StatsBomb side (already rated by the main pipeline)
    sb_games = pd.read_parquet(DATA_PROCESSED / "games.parquet")
    sb_games = sb_games[sb_games["competition"].isin(TOURNAMENTS.values())]
    sb_rated = pd.read_parquet(DATA_PROCESSED / "actions_scored.parquet")
    sb_rated = sb_rated[sb_rated["game_id"].isin(sb_games["game_id"])]
    if args.retrain_statsbomb:
        # Same games, same learner: what is left is the provider, not the training set.
        spadl_cols = ["game_id", "original_event_id", "period_id", "time_seconds", "team_id", "player_id",
                      "start_x", "start_y", "end_x", "end_y", "type_id", "result_id", "bodypart_id", "action_id"]
        sb_games_i = sb_games.set_index("game_id")
        sb_spadl = sb_rated[spadl_cols].sort_values(["game_id", "action_id"])
        sb_rated = rate_all_actions(sb_games_i, sb_spadl, train_vaep(sb_games_i, sb_spadl))

    op_names, sb_names = openplay_team_names(dest, op_games), statsbomb_team_names(sb_games)
    op_pair = {g.game_id: frozenset([op_names.get(g.home_team_id), op_names.get(g.away_team_id)]) for g in op_games.itertuples()}
    sb_by_pair = {frozenset([sb_names[g.home_team_id], sb_names[g.away_team_id]]): g for g in sb_games.itertuples()}
    sb_team_id = {v: k for k, v in sb_names.items()}

    pairs, team_rows = [], []
    for og in op_games.itertuples():
        sg = sb_by_pair.get(op_pair[og.game_id])
        if sg is None:
            continue
        for ot in (og.home_team_id, og.away_team_id):
            st = sb_team_id[op_names[ot]]
            pairs.append((og.game_id, ot, sg.game_id, st))
            o = op_rated[(op_rated.game_id == og.game_id) & (op_rated.team_id == ot)]
            s = sb_rated[(sb_rated.game_id == sg.game_id) & (sb_rated.team_id == st)]
            team_rows.append(
                dict(team=op_names[ot], op_vaep=o.delta_p.sum(), sb_vaep=s.delta_p.sum(),
                     op_off=o.offensive_value.sum(), sb_off=s.offensive_value.sum(),
                     op_def=o.defensive_value.sum(), sb_def=s.defensive_value.sum())
            )
    teams = pd.DataFrame(team_rows)
    print(f"\nMatched {len(pairs) // 2} of {len(op_games)} OpenPlay matches to StatsBomb")
    for k in ("vaep", "off", "def"):
        print(f"  team-game {k:4s}: Pearson {np.corrcoef(teams['op_' + k], teams['sb_' + k])[0, 1]:.3f}  "
              f"Spearman {spearmanr(teams['op_' + k], teams['sb_' + k])[0]:.3f}  "
              f"totals {teams['op_' + k].sum():.1f} vs {teams['sb_' + k].sum():.1f}")

    # Player matching and player-level agreement
    op_fp = footprints(left_to_right(op_rated.dropna(subset=["player_id"]), op_games_i["home_team_id"]))
    sb_fp = footprints(left_to_right(sb_rated, sb_games.set_index("game_id")["home_team_id"]))
    m = match_players(op_fp, sb_fp, pairs)
    good = m[(m.games >= 2) & (m.purity >= 0.75)]
    print(f"\nPlayer matching: {len(m)} OpenPlay players, {len(good)} matched in ≥2 games with ≥75% vote purity "
          f"(median purity {m[m.games >= 2].purity.median():.2f})")

    op_tot = op_rated.groupby("player_id").agg(op_n=("delta_p", "size"), op_vaep=("delta_p", "sum"))
    sb_tot = sb_rated.groupby("player_id").agg(sb_n=("delta_p", "size"), sb_vaep=("delta_p", "sum"))
    pl = good.merge(op_tot, left_on="op_player", right_index=True).merge(sb_tot, left_on="sb_player", right_index=True)
    pl = pl[(pl.op_n >= args.min_actions) & (pl.sb_n >= args.min_actions)]
    pl["op_rate"], pl["sb_rate"] = pl.op_vaep / pl.op_n * 100, pl.sb_vaep / pl.sb_n * 100
    names = pd.read_parquet(DATA_PROCESSED / "player_names.parquet").set_index("player_id")["player_name"]
    pl["player"] = pl.sb_player.map(names)
    print(f"  players with ≥{args.min_actions} actions in both: {len(pl)}")
    print(f"  tournament VAEP total: Spearman {spearmanr(pl.op_vaep, pl.sb_vaep)[0]:.3f}")
    print(f"  VAEP per 100 actions:  Spearman {spearmanr(pl.op_rate, pl.sb_rate)[0]:.3f}")
    top_op, top_sb = set(pl.nlargest(25, "op_vaep").sb_player), set(pl.nlargest(25, "sb_vaep").sb_player)
    print(f"  top-25 overlap (total): {len(top_op & top_sb)}/25")
    print("\n  biggest disagreements (rank difference, total VAEP):")
    pl["d"] = pl.op_vaep.rank() - pl.sb_vaep.rank()
    for r in pd.concat([pl.nlargest(4, "d"), pl.nsmallest(4, "d")]).itertuples():
        print(f"    {r.player:28s} OpenPlay {r.op_vaep:5.2f}  StatsBomb {r.sb_vaep:5.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
