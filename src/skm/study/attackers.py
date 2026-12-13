"""The Elite Attacker study (docs/ELITE_ATTACKER_STUDY.md), SKM-Lite tier.

Stages (each caches its output under ``data/study/attackers``, gitignored):

1. ``build``   — OpenPlay events → SPADL per competition-season, with match
   Elo, per-match player position and minutes attached.
2. ``value``   — cross-fitted (by season) VAEP, xG/xA, xT, difficulty D and
   SKM-AQ for every action.
3. ``players`` — player-season tables (league and UCL separately) with M0–M5,
   opportunity environment, cohort and eligibility.

Analysis lives in ``scripts/run_attacker_study.py``. OpenPlay carries no
player names; everything is keyed by provider ids and reported at cohort
level (see docs/OPENPLAY_AUDIT.md for why).
"""

from __future__ import annotations

import logging
import unicodedata
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from skm.config import PROJECT_ROOT
from skm.data import openplay as op

logger = logging.getLogger(__name__)

STUDY_DIR = PROJECT_ROOT / "data" / "study" / "attackers"
LEAGUES = {"eng": "Premier League", "esp": "La Liga", "ger": "Bundesliga", "ita": "Serie A", "fra": "Ligue 1"}
COMPS = list(LEAGUES) + ["ucl"]
SEASONS = ("2324", "2425", "2526")
SUPERCLUBS = {101: "Real Madrid", 16: "Barcelona", 10292: "Bayern Munich", 10274: "Paris SG"}
PL_ELITE_N = 6

# Opta/WhoScored formation positions → SKM position groups (same mapping
# spirit as skm.models.weights: wide midfielders count as wingers).
ROLE_MAP = {
    "GK": "GK", "DC": "CB", "DL": "FB", "DR": "FB", "DMC": "DM", "DML": "DM", "DMR": "DM",
    "MC": "CM", "ML": "W", "MR": "W", "AMC": "AM", "AML": "W", "AMR": "W",
    "FW": "ST", "FWL": "W", "FWR": "W",
}
ATTACKING_ROLES = {"ST", "W", "AM"}
MIN_MINUTES = 900


def fold(s) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()


# --------------------------------------------------------------------------- build


def player_positions(player_stats: pd.DataFrame) -> pd.DataFrame:
    """Per (match, player): SKM position group and minutes.

    Substitutes are listed as "Sub"; they get the player's most common
    starting position in that competition-season, else stay unknown.
    """
    ps = player_stats.copy()
    ps["role"] = ps["position"].map(ROLE_MAP)
    modal = ps.dropna(subset=["role"]).groupby("provider_player_id")["role"].agg(lambda s: s.mode().iloc[0])
    ps["role"] = ps["role"].fillna(ps["provider_player_id"].map(modal))
    return ps[["provider_match_id", "provider_player_id", "provider_team_id", "role", "minutes",
               "goals", "assists", "started"]]


def _lineups(formations: pd.DataFrame) -> pd.DataFrame:
    """Per (match, team, player): starter flag and Opta slot in the first formation."""
    first = formations.sort_values("start_minute").drop_duplicates(["provider_match_id", "provider_team_id"])
    rows = []
    for r in first.itertuples(index=False):
        ids = [int(x) for x in str(r.player_ids).strip("[]").split(",") if x.strip()]
        slots = [int(x) for x in str(r.formation_slots).strip("[]").split(",") if x.strip()]
        for pid, slot in zip(ids, slots):
            rows.append((r.provider_match_id, r.provider_team_id, pid, slot))
    lu = pd.DataFrame(rows, columns=["provider_match_id", "provider_team_id", "provider_player_id", "slot"])
    lu["starter"] = lu["slot"].between(1, 11)
    return lu


def event_minutes(events: pd.DataFrame, lineups: pd.DataFrame) -> pd.DataFrame:
    """Minutes per (match, player) from the event stream.

    on = 0 for starters (formation slots 1–11), else the SubstitutionOn
    minute; off = the SubstitutionOff minute, else the match's last event
    minute. Red cards are not modelled. Used where OpenPlay's player-stat
    table has no row for a match.
    """
    ev = events.dropna(subset=["provider_player_id"])
    end = events.groupby("provider_match_id")["minute"].max()
    sub_on = ev[ev["event_type"] == "SubstitutionOn"].groupby(["provider_match_id", "provider_player_id"])["minute"].min()
    sub_off = ev[ev["event_type"] == "SubstitutionOff"].groupby(["provider_match_id", "provider_player_id"])["minute"].min()
    players = ev.groupby(["provider_match_id", "provider_player_id"])["provider_team_id"].first().reset_index()
    starters = set(zip(lineups.loc[lineups["starter"], "provider_match_id"], lineups.loc[lineups["starter"], "provider_player_id"]))
    key = list(zip(players["provider_match_id"], players["provider_player_id"]))
    on = [0.0 if k in starters else sub_on.get(k, np.nan) for k in key]
    off = [sub_off.get(k, end[k[0]]) for k in key]
    players["minutes_ev"] = np.clip(np.array(off, float) - np.array(on, float), 0, None)
    # A player with actions but neither a starting slot nor a sub-on event: count from first action.
    first = ev.groupby(["provider_match_id", "provider_player_id"])["minute"].min()
    miss = players["minutes_ev"].isna()
    players.loc[miss, "minutes_ev"] = [end[k[0]] - first[k] for k, m in zip(key, miss) if m]
    return players


def build_comp_season(cs: str, src: Path = op.OPENPLAY_DIR, out: Path = STUDY_DIR) -> Path:
    """Convert one competition-season and cache actions + player-match rows."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"actions_{cs}.parquet"
    if path.exists():
        return path
    comp = cs.split("_")[0]
    fixtures = pd.read_csv(src / "openplay__openplay_fixture.csv.gz")
    shots = pd.read_csv(src / "openplay__openplay_shot.csv.gz", low_memory=False)
    events = pd.read_csv(src / op.event_file(cs), low_memory=False)
    match_ids = events["provider_match_id"].unique()
    formations = pd.read_csv(src / "openplay__openplay_formation.csv.gz")
    formations = formations[formations["provider_match_id"].isin(match_ids)]
    stats = pd.read_csv(src / "openplay__openplay_player_stat.csv.gz")
    stats = stats[stats["provider_match_id"].isin(match_ids)]
    lineups = _lineups(formations)
    # Keepers: listed at GK in player stats, or in Opta formation slot 1.
    keepers = op.goalkeepers(stats) | set(
        zip(lineups.loc[lineups["slot"] == 1, "provider_match_id"].astype(int),
            lineups.loc[lineups["slot"] == 1, "provider_player_id"].astype(int))
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actions = op.convert(events, shots, fixtures, formations, keepers)
    home = op.home_teams(fixtures, events.dropna(subset=["provider_team_id"]), formations)
    actions["action_id"] = actions.groupby("game_id").cumcount()
    actions["comp"], actions["season"] = comp, cs.split("_")[1]

    # Shot links for xA: the event row of a shot names the assisting player.
    shot_ev = events[events["event_type"].isin(op.SHOT_TYPES)]
    link = dict(zip(shot_ev["event_id"].astype(str), shot_ev["related_player_id"]))
    actions["assist_player_id"] = actions["original_event_id"].map(link)

    pos = player_positions(stats)
    # Every player who appears in the events gets a row; stat minutes where
    # available, event-derived minutes otherwise.
    mins = event_minutes(events, lineups)
    pos = mins.merge(pos, on=["provider_match_id", "provider_player_id"], how="left", suffixes=("_ev", ""))
    pos["provider_team_id"] = pos["provider_team_id"].fillna(pos["provider_team_id_ev"])
    pos["minutes_src"] = np.where(pos["minutes"].notna(), "stat", "events")
    pos["minutes"] = pos["minutes"].fillna(pos["minutes_ev"])
    pos = pos.drop(columns=["provider_team_id_ev"])
    actions = actions.merge(
        pos[["provider_match_id", "provider_player_id", "role"]].rename(
            columns={"provider_match_id": "game_id", "provider_player_id": "player_id", "role": "position_group"}),
        on=["game_id", "player_id"], how="left",
    )
    games = pd.DataFrame({"game_id": sorted(actions["game_id"].unique())})
    games["home_team_id"] = games["game_id"].map(home)
    teams = actions.groupby("game_id")["team_id"].unique()
    games["away_team_id"] = [next((int(t) for t in teams[g] if int(t) != h), -1)
                             for g, h in zip(games["game_id"], games["home_team_id"])]
    games["comp"], games["season"] = comp, cs.split("_")[1]

    float_cols = ["start_x", "start_y", "end_x", "end_y", "time_seconds"]
    actions[float_cols] = actions[float_cols].astype("float32")
    actions.to_parquet(path, index=False)
    games.to_parquet(out / f"games_{cs}.parquet", index=False)
    pos.assign(comp=comp, season=cs.split("_")[1]).to_parquet(out / f"players_{cs}.parquet", index=False)
    logger.info("%s: %s actions, %s games", cs, len(actions), len(games))
    return path


def match_elo(src: Path = op.OPENPLAY_DIR) -> pd.DataFrame:
    """Per OpenPlay match: home/away pre-match Elo and canonical party ids."""
    fx = pd.read_csv(src / "openplay__openplay_fixture.csv.gz")
    el = pd.read_csv(src / "elo_prematch.csv.gz", usecols=["canonical_match_id", "kickoff_on", "home_elo", "away_elo"])
    fx = fx.merge(el, on="canonical_match_id", how="left")
    return fx[["provider_match_id", "provider_home_team_id", "provider_away_team_id",
               "canonical_home_party_id", "canonical_away_party_id", "kickoff_on", "home_elo", "away_elo"]]


def team_match_elo(games: pd.DataFrame, elo: pd.DataFrame) -> pd.DataFrame:
    """One row per (game, team): pre-match Elo, with gaps filled.

    The Elo source only rates matches where both clubs have a rating, so some
    clubs (mostly promoted sides, e.g. Lecce, Monza, Le Havre, St Pauli, Luton)
    and their opponents have no value. Gaps are filled in two steps and flagged
    ``elo_imputed``:

    1. a rated team's mean Elo that season (covers its matches against unrated
       clubs and the UCL games missing from the fixture file);
    2. a team never rated that season gets the lowest season-mean Elo among the
       rated teams of the same competition-season.
    """
    e = elo.drop_duplicates("provider_match_id").set_index("provider_match_id")
    rows = []
    for side, other in (("home", "away"), ("away", "home")):
        r = games[["game_id", "comp", "season", f"{side}_team_id"]].rename(columns={f"{side}_team_id": "team_id"})
        r["elo"] = r["game_id"].map(e[f"{side}_elo"])
        r["party_id"] = r["game_id"].map(e[f"canonical_{side}_party_id"])
        r["kickoff"] = r["game_id"].map(e["kickoff_on"])
        rows.append(r)
    t = pd.concat(rows, ignore_index=True)
    t["elo_imputed"] = t["elo"].isna()
    team_mean = t.groupby(["team_id", "season"])["elo"].transform("mean")
    rated = t.dropna(subset=["elo"]).groupby(["comp", "season", "team_id"])["elo"].mean()
    floor = rated.groupby(["comp", "season"]).min()
    t["elo"] = t["elo"].fillna(team_mean)
    t["elo"] = t["elo"].fillna(pd.Series(list(zip(t["comp"], t["season"])), index=t.index).map(floor))
    return t


def team_table(games: pd.DataFrame, elo: pd.DataFrame, src: Path = op.OPENPLAY_DIR) -> pd.DataFrame:
    """Per (team, season): party id, name, league, pre-season Elo, cohort.

    Pre-season Elo is the team's pre-match Elo before its **first league
    match** of the season, so the cohort can't leak the season's outcome.
    Clubs the Elo source never rates get the league-season floor (see
    ``team_match_elo``); they can't be top-6 PL or a superclub, so this only
    places them in cohort C or D.
    """
    pn = pd.read_csv(src / "canonical__party_name.csv.gz").drop_duplicates("party_id")
    names = dict(zip(pn["party_id"], pn["name"]))
    t = team_match_elo(games, elo)
    league = t[t["comp"].isin(LEAGUES)].sort_values("kickoff")
    party = league.dropna(subset=["party_id"]).groupby(["team_id", "season"])["party_id"].agg(lambda s: s.mode().iloc[0])
    first = league.groupby(["team_id", "season"]).agg(
        comp=("comp", "first"), preseason_elo=("elo", "first"), elo_imputed=("elo_imputed", "all")).reset_index()
    first["party_id"] = first.set_index(["team_id", "season"]).index.map(party)
    first["team"] = first["party_id"].map(names)
    first["league"] = first["comp"].map(LEAGUES)

    def cohort(df: pd.DataFrame) -> pd.Series:
        out = pd.Series("D", index=df.index)
        pl = df["comp"] == "eng"
        top = df[pl].groupby("season")["preseason_elo"].rank(ascending=False, method="first") <= PL_ELITE_N
        out[pl] = "C"
        out[top[top].index] = "A"
        out[df["party_id"].isin(SUPERCLUBS)] = "B"
        return out

    first["cohort"] = cohort(first)
    return first


def load_stage(prefix: str, out: Path = STUDY_DIR, cols: List[str] | None = None) -> pd.DataFrame:
    parts = [pd.read_parquet(p, columns=cols) for p in sorted(out.glob(f"{prefix}_*.parquet"))]
    df = pd.concat(parts, ignore_index=True)
    for c in ("comp", "season"):
        if c in df:
            df[c] = df[c].astype(str)
    return df


def comp_seasons() -> List[str]:
    return [f"{c}_{s}" for s in SEASONS for c in COMPS]


def _build_one(cs: str) -> str:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return str(build_comp_season(cs))


def build_all(processes: int = 4) -> Dict[str, str]:
    from multiprocessing import Pool

    todo = [cs for cs in comp_seasons() if not (STUDY_DIR / f"actions_{cs}.parquet").exists()]
    with Pool(processes) as pool:
        done = pool.map(_build_one, todo, chunksize=1)
    return dict(zip(todo, done))


# --------------------------------------------------------------------------- value

VAEP_TRAIN_GAMES_PER_SEASON = 200  # × 2 other seasons = 400 training games per model; 568 features → ~1 GB per season
SEED = 0


def left_to_right(actions: pd.DataFrame, home: pd.Series) -> pd.DataFrame:
    """Vectorised spadl.play_left_to_right; ``home`` maps game_id → home team."""
    a = actions.copy()
    away = (a["team_id"].to_numpy() != a["game_id"].map(home).to_numpy())
    for c, w in (("start_x", 105.0), ("end_x", 105.0), ("start_y", 68.0), ("end_y", 68.0)):
        a.loc[away, c] = w - a.loc[away, c]
    return a


def _vaep_game_features(game_actions: pd.DataFrame, home_team_id: int, labels: bool):
    import socceraction.spadl as spadl
    from socceraction.vaep import features as fs
    from socceraction.vaep import labels as lab
    from socceraction.vaep.base import xfns_default

    from skm.config import VAEP_NB_PREV_ACTIONS

    named = spadl.add_names(game_actions.sort_values("action_id").reset_index(drop=True))
    states = fs.play_left_to_right(fs.gamestates(named, VAEP_NB_PREV_ACTIONS), home_team_id)
    cols = fs.feature_column_names(xfns_default, VAEP_NB_PREV_ACTIONS)
    X = pd.concat([fn(states) for fn in xfns_default], axis=1)[cols].to_numpy(np.float32)
    Y = pd.concat([lab.scores(named), lab.concedes(named)], axis=1).to_numpy() if labels else None
    return named, X, Y


def _features_chunk(args):
    actions, homes = args
    Xs, Ys = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for gid, g in actions.groupby("game_id"):
            _, X, Y = _vaep_game_features(g, homes[gid], True)
            Xs.append(X)
            Ys.append(Y)
    return np.vstack(Xs), np.vstack(Ys)


def _rate_chunk(args):
    from socceraction.vaep import formula

    actions, homes, models = args
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for gid, g in actions.groupby("game_id"):
            named, X, _ = _vaep_game_features(g, homes[gid], False)
            m_s, m_c = models
            ps = pd.Series(m_s.predict_proba(X)[:, 1], index=named.index)
            pc = pd.Series(m_c.predict_proba(X)[:, 1], index=named.index)
            v = formula.value(named, ps, pc)
            out.append(pd.DataFrame({
                "game_id": gid, "action_id": named["action_id"].to_numpy(),
                "vaep": v["vaep_value"].to_numpy(np.float32),
                "vaep_off": v["offensive_value"].to_numpy(np.float32),
                "vaep_def": v["defensive_value"].to_numpy(np.float32),
            }))
    return pd.concat(out, ignore_index=True)


def _chunks(actions: pd.DataFrame, game_ids, n: int):
    ids = list(game_ids)
    for i in range(n):
        part = set(ids[i::n])
        if part:
            yield actions[actions["game_id"].isin(part)]


def fit_vaep_crossfit(actions: pd.DataFrame, games: pd.DataFrame, processes: int = 4) -> pd.DataFrame:
    """VAEP for every action, cross-fitted by season.

    The model that rates season s is trained on a seeded sample of
    ``VAEP_TRAIN_GAMES_PER_SEASON`` games from each *other* season, so no
    action is rated by a model that saw its own season. Learner:
    HistGradientBoosting (the repo's sklearn GBM is too slow at this size).
    """
    from multiprocessing import get_context

    from sklearn.ensemble import HistGradientBoostingClassifier

    homes = dict(zip(games["game_id"], games["home_team_id"]))
    rng = np.random.default_rng(SEED)
    sample = {s: rng.choice(g["game_id"].to_numpy(), min(VAEP_TRAIN_GAMES_PER_SEASON, len(g)), replace=False)
              for s, g in games.groupby("season")}
    # Spawned (not forked) workers: they inherit none of the parent's memory.
    ctx = get_context("spawn")
    train = {}
    with ctx.Pool(processes) as pool:
        for s, ids in sample.items():
            parts = pool.map(_features_chunk, [(c, homes) for c in _chunks(actions, ids, processes * 4)])
            train[s] = (np.vstack([p[0] for p in parts]), np.vstack([p[1] for p in parts]))
            logger.info("VAEP training features for %s: %s rows", s, len(train[s][0]))
    models_by_season = {}
    for s in sample:
        X = np.ascontiguousarray(np.vstack([train[o][0] for o in train if o != s]), dtype=np.float32)
        Y = np.vstack([train[o][1] for o in train if o != s])
        models = []
        for k in range(2):
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31,
                                               early_stopping=True, validation_fraction=0.1, random_state=SEED)
            m.fit(X, Y[:, k])
            models.append(m)
        del X, Y
        models_by_season[s] = tuple(models)
        logger.info("VAEP model for %s trained", s)
    del train
    rated = []
    with ctx.Pool(processes) as pool:
        for s, g in games.groupby("season"):
            season_actions = actions[actions["game_id"].isin(set(g["game_id"]))]
            parts = pool.map(_rate_chunk, [(c, homes, models_by_season[s]) for c in
                                           _chunks(season_actions, g["game_id"], processes * 8)])
            rated.append(pd.concat(parts, ignore_index=True))
            logger.info("VAEP rated %s", s)
    return pd.concat(rated, ignore_index=True)


def shot_features(ltr: pd.DataFrame) -> pd.DataFrame:
    import socceraction.spadl.config as sc

    dx, dy = 105 - ltr["start_x"], (34 - ltr["start_y"]).abs()
    return pd.DataFrame({
        "dist": np.hypot(dx, dy),
        "angle": np.arctan2(7.32 * dx, dx**2 + dy**2 - (7.32 / 2) ** 2),
        "x": ltr["start_x"], "y_abs": dy,
        "head": (ltr["bodypart_id"] == sc.bodyparts.index("head")).astype(float),
        "freekick": (ltr["type_id"] == sc.actiontypes.index("shot_freekick")).astype(float),
    }, index=ltr.index)


def fit_xg_crossfit(ltr: pd.DataFrame) -> pd.Series:
    """Non-penalty xG for every shot, cross-fitted by season (penalties: NaN)."""
    import socceraction.spadl.config as sc
    from sklearn.ensemble import HistGradientBoostingClassifier

    shot_types = [sc.actiontypes.index(t) for t in ("shot", "shot_freekick")]
    shots = ltr[ltr["type_id"].isin(shot_types)]
    X = shot_features(shots)
    y = (shots["result_id"] == sc.results.index("success")).astype(int)
    xg = pd.Series(np.nan, index=ltr.index)
    for s in shots["season"].unique():
        tr, te = shots["season"] != s, shots["season"] == s
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                           min_samples_leaf=100, random_state=SEED)
        m.fit(X[tr], y[tr])
        xg[shots.index[te]] = m.predict_proba(X[te])[:, 1]
    return xg


def fit_xt(ltr: pd.DataFrame) -> pd.Series:
    """xT value per action (12×8 grid), fit on 2023/24 and applied to all seasons."""
    import socceraction.xthreat as xthreat

    model = xthreat.ExpectedThreat(l=12, w=8)
    model.fit(ltr[ltr["season"] == SEASONS[0]])
    return pd.Series(model.rate(ltr), index=ltr.index)


def fit_difficulty(ltr: pd.DataFrame) -> pd.Series:
    """Event-only difficulty D = 1/P(success) on left-to-right coordinates (SKM-Lite: no pressure)."""
    from skm.models.difficulty import compute_difficulty, fit_difficulty_model

    ltr = ltr.assign(under_pressure=False)  # SKM-Lite: OpenPlay has no pressure events
    sample = ltr.sample(min(len(ltr), 1_000_000), random_state=SEED)
    model, scaler, cols = fit_difficulty_model(sample)
    return compute_difficulty(ltr, model, scaler, cols)


def value_stage(out: Path = STUDY_DIR, processes: int = 4) -> Path:
    """Stage 2: VAEP, xG, xT, D and SKM-AQ for every action."""
    from skm.models.action_quality import action_quality

    path = out / "values.parquet"
    if path.exists():
        return path
    actions = load_stage("actions", out)
    games = load_stage("games", out)
    players = load_stage("players", out)

    # Fill missing positions with the player's modal role across the study.
    modal = players.dropna(subset=["role"]).groupby("provider_player_id")["role"].agg(lambda s: s.mode().iloc[0])
    actions["position_group"] = actions["position_group"].fillna(actions["player_id"].map(modal))

    home = games.set_index("game_id")["home_team_id"]
    is_home = actions["team_id"].to_numpy() == actions["game_id"].map(home).to_numpy()
    te = team_match_elo(games, match_elo())
    h = te.merge(games[["game_id", "home_team_id"]], on="game_id")
    h_side = (h["team_id"] == h["home_team_id"])
    hm, aw = h[h_side].set_index("game_id"), h[~h_side].set_index("game_id")
    h_elo, a_elo = actions["game_id"].map(hm["elo"]), actions["game_id"].map(aw["elo"])
    h_imp, a_imp = actions["game_id"].map(hm["elo_imputed"]), actions["game_id"].map(aw["elo_imputed"])
    actions["team_elo"] = np.where(is_home, h_elo, a_elo).astype("float32")
    actions["opp_elo"] = np.where(is_home, a_elo, h_elo).astype("float32")
    actions["opp_elo_imputed"] = np.where(is_home, a_imp, h_imp).astype(bool)

    vaep_path = out / "vaep.parquet"
    if vaep_path.exists():
        vaep = pd.read_parquet(vaep_path)
    else:
        logger.info("VAEP (%s actions, %s games)", len(actions), len(games))
        vaep = fit_vaep_crossfit(actions, games, processes)
        vaep.to_parquet(vaep_path, index=False)
    actions = actions.merge(vaep, on=["game_id", "action_id"], how="left")
    # A few converted actions carry no end point; treat them as ending where they start.
    for c in ("x", "y"):
        actions[f"end_{c}"] = actions[f"end_{c}"].fillna(actions[f"start_{c}"])

    ltr = left_to_right(actions, home)
    actions["xg"] = fit_xg_crossfit(ltr).astype("float32")
    actions["xt"] = fit_xt(ltr).astype("float32")
    actions["D"] = fit_difficulty(ltr).astype("float32")
    del ltr
    logger.info("SKM-AQ")
    aq = action_quality(actions.rename(columns={"vaep": "delta_p"}), games, "delta_p", "situation",
                        extra=("opp_elo",))
    actions["aq_expected"] = aq["aq_expected"].astype("float32").to_numpy()
    actions["aq"] = aq["aq"].astype("float32").to_numpy()
    keep = ["game_id", "action_id", "comp", "season", "team_id", "player_id", "assist_player_id",
            "position_group", "type_id", "result_id", "period_id", "time_seconds", "team_elo", "opp_elo",
            "opp_elo_imputed", "vaep", "vaep_off", "vaep_def", "xg", "xt", "D", "aq_expected", "aq"]
    actions[keep].to_parquet(path, index=False)
    logger.info("Wrote %s", path)
    return path


def lowblock_stage(out: Path = STUDY_DIR) -> Path:
    """Stage 2b: SKM-AQ with event-only low-block proxies in the expectation.

    Kept beside the stage-2 AQ (not replacing it) so the registered results
    stay reproducible. Writes ``aq_lowblock.parquet`` keyed by game and action.
    """
    from skm.models.action_quality import BLOCK_COLS, action_quality, block_features

    path = out / "aq_lowblock.parquet"
    if path.exists():
        return path
    v = pd.read_parquet(out / "values.parquet", columns=[
        "game_id", "action_id", "team_id", "player_id", "position_group", "type_id", "result_id",
        "period_id", "time_seconds", "opp_elo", "vaep"])
    xy = load_stage("actions", out, cols=["game_id", "action_id", "start_x", "start_y", "end_x", "end_y"])
    v = v.merge(xy, on=["game_id", "action_id"], how="left")
    for c in ("x", "y"):
        v[f"end_{c}"] = v[f"end_{c}"].fillna(v[f"start_{c}"])
    games = load_stage("games", out)
    logger.info("Low-block proxies")
    v = v.join(block_features(v, games).astype("float32"))
    logger.info("SKM-AQ with low-block proxies")
    base = ("opp_elo",)
    res = {}
    for name, extra in (("base", base), ("lb", base + tuple(BLOCK_COLS))):
        aq = action_quality(v.rename(columns={"vaep": "delta_p"}), games, "delta_p", "situation", extra=extra)
        y = v["vaep"].to_numpy(float)
        r2 = 1 - np.var(y - aq["aq_expected"].to_numpy()) / np.var(y)
        logger.info("expectation model %s: out-of-fold R2 = %.4f", name, r2)
        res[name] = aq
    v["aq_lb_expected"] = res["lb"]["aq_expected"].astype("float32").to_numpy()
    v["aq_lb"] = res["lb"]["aq"].astype("float32").to_numpy()
    keep = ["game_id", "action_id", *BLOCK_COLS, "aq_lb_expected", "aq_lb"]
    v[keep].to_parquet(path, index=False)
    logger.info("Wrote %s", path)
    return path


# --------------------------------------------------------------------------- players

UCL_MIN_MINUTES = 270  # declared here, not in the pre-registration: ≥3 full UCL matches for H5


def _competence(values: pd.DataFrame, rank_based: bool) -> pd.Series:
    from skm.models.competence import competence_scores

    c = competence_scores(values.rename(columns={"vaep": "skm"}), value_col="skm", min_actions=1,
                          rank_based=rank_based)
    return c.set_index("player_id")["competence"]


def eb_shrinkage_k(sums: pd.Series, counts: pd.Series, var_action: float, min_n: int = 100) -> float:
    """Empirical-Bayes prior strength k = within-player variance / between-player variance.

    ``sums``/``counts`` are per player-season sums and counts of a centred
    per-action score. Between-player variance is the variance of the means
    minus their average sampling variance (players with ≥ ``min_n`` actions).
    """
    ok = counts >= min_n
    means = sums[ok] / counts[ok]
    tau2 = means.var() - (var_action / counts[ok]).mean()
    return float(var_action / tau2) if tau2 > 0 else float("inf")


def ranked_scores(v: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    """Rank-based SKM-AQ and VAEP per (player, season, scope).

    Each action is scored by its percentile among all study actions of the
    same type by players in the same position (pooled over competitions and
    seasons, so domestic and UCL share one scale), centred at 0. A
    player-season's score is the mean centred percentile shrunk to 0 with an
    empirical-Bayes prior: sum / (n + k), k estimated from league seasons.
    Added after the first run: season-level raw AQ was too noisy (see
    docs/ELITE_ATTACKER_RESULTS.md §3, §6).
    """
    out = {}
    pos = v["position_group"].fillna("UNK")
    sources = [("aq", "aq_rank"), ("vaep", "vaep_rank")] + ([("aq_lb", "aq_lb_rank")] if "aq_lb" in v else [])
    for src, name in sources:
        r = v.groupby([pos, v["type_id"]])[src].rank(pct=True) - 0.5
        g = r.groupby([v[k] for k in keys])
        sums, n = g.sum(), g.size()
        league = sums.index.get_level_values("scope") == "league"
        k = eb_shrinkage_k(sums[league], n[league], float(r.var()))
        logger.info("%s: empirical-Bayes k = %.0f actions", name, k)
        out[name] = sums / (n + k)
        out[f"{name}_raw"] = sums / n
    return pd.DataFrame(out)


def player_seasons(values: pd.DataFrame, players: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    """One row per (player, season, scope) where scope is 'league' or 'ucl'."""
    import socceraction.spadl.config as sc

    v = values.copy()
    v["scope"] = np.where(v["comp"] == "ucl", "ucl", "league")
    p = players.copy()
    p["scope"] = np.where(p["comp"] == "ucl", "ucl", "league")
    p["player_id"] = p["provider_player_id"]

    shot = v["type_id"].isin([sc.actiontypes.index(t) for t in ("shot", "shot_freekick")])
    goal = v["type_id"].isin([sc.actiontypes.index(t) for t in ("shot", "shot_freekick", "shot_penalty")]) & (
        v["result_id"] == sc.results.index("success"))
    v["np_goal"] = (shot & goal).astype(float)
    v["np_xg"] = v["xg"].where(shot, 0.0).fillna(0.0)
    on_ball = v["type_id"].isin([sc.actiontypes.index(t) for t in ("pass", "cross", "dribble", "take_on")])

    keys = ["player_id", "season", "scope"]
    agg = v.groupby(keys).agg(
        n_actions=("vaep", "size"), vaep=("vaep", "sum"), vaep_off=("vaep_off", "sum"), xt=("xt", "sum"),
        aq=("aq", "sum"), aq_mean=("aq", "mean"), opp=("aq_expected", "sum"), opp_mean=("aq_expected", "mean"),
        np_goals=("np_goal", "sum"), np_xg=("np_xg", "sum"), opp_elo=("opp_elo", "mean"),
    )
    agg["opp_elo_rated"] = v[~v["opp_elo_imputed"]].groupby(keys)["opp_elo"].mean()
    if "aq_lb" in v:
        agg["aq_lb_mean"] = v.groupby(keys)["aq_lb"].mean()
        agg["opp_def_height"] = v.groupby(keys)["opp_def_height"].mean()
    agg = agg.join(ranked_scores(v, keys))
    agg["D_mean"] = v[on_ball].groupby(keys)["D"].mean()
    # Assists and xA: credited to the passer named on the shot.
    a = v[goal & v["assist_player_id"].notna()].assign(player_id=lambda d: d["assist_player_id"].astype(int))
    agg["assists"] = a.groupby(keys).size()
    xa = v[shot & v["assist_player_id"].notna()].assign(player_id=lambda d: d["assist_player_id"].astype(int))
    agg["xa"] = xa.groupby(keys)["np_xg"].sum()
    agg[["assists", "xa"]] = agg[["assists", "xa"]].fillna(0.0)

    mins = p.groupby(keys)["minutes"].sum()
    att_mins = p[p["role"].isin(ATTACKING_ROLES)].groupby(keys)["minutes"].sum()
    role = p.groupby(keys + ["role"])["minutes"].sum().reset_index().sort_values("minutes")
    role = role.drop_duplicates(keys, keep="last").set_index(keys)["role"]
    team = p.groupby(keys + ["provider_team_id"])["minutes"].sum().reset_index().sort_values("minutes")
    team = team.drop_duplicates(keys, keep="last").set_index(keys)["provider_team_id"]
    out = agg.join(pd.DataFrame({"minutes": mins, "att_minutes": att_mins, "role": role, "team_id": team}), how="left")
    out["att_minutes"] = out["att_minutes"].fillna(0.0)

    per90 = out["minutes"].clip(lower=1) / 90
    out["M0_npga90"] = (out["np_goals"] + out["assists"]) / per90
    out["M1_xgxa90"] = (out["np_xg"] + out["xa"]) / per90
    out["M2_xt90"] = out["xt"] / per90
    out["M3_vaep90"] = out["vaep"] / per90
    out["M5_aq90"] = out["aq"] / per90
    out["opp90"] = out["opp"] / per90

    # M4: competence (v4, VAEP-based in SKM-Lite), per season and scope.
    comps = []
    for (s, sc_), g in v.groupby(["season", "scope"]):
        c = pd.DataFrame({"M4_competence": _competence(g, False), "M4r_competence_rank": _competence(g, True)})
        c["season"], c["scope"] = s, sc_
        comps.append(c.reset_index())
    out = out.reset_index().merge(pd.concat(comps), on=["player_id", "season", "scope"], how="left")

    # Club and cohort come from the player's domestic team that season.
    t = teams[["team_id", "season", "team", "league", "party_id", "preseason_elo", "cohort"]]
    dom = out[out["scope"] == "league"][["player_id", "season", "team_id"]].merge(t, on=["team_id", "season"], how="left")
    out = out.merge(dom.drop(columns="team_id").rename(columns={"team": "club"}), on=["player_id", "season"], how="left")
    out["eligible"] = (out["scope"] == "league") & (out["att_minutes"] >= MIN_MINUTES) & out["role"].isin(ATTACKING_ROLES)
    return out


def players_stage(out: Path = STUDY_DIR) -> Path:
    path = out / "player_seasons.parquet"
    if path.exists():
        return path
    values = pd.read_parquet(out / "values.parquet")
    lb = out / "aq_lowblock.parquet"
    if lb.exists():
        values = values.merge(pd.read_parquet(lb), on=["game_id", "action_id"], how="left")
    players = load_stage("players", out)
    modal = players.dropna(subset=["role"]).groupby("provider_player_id")["role"].agg(lambda s: s.mode().iloc[0])
    players["role"] = players["role"].fillna(players["provider_player_id"].map(modal))
    games = load_stage("games", out)
    teams = team_table(games, match_elo())
    teams.to_parquet(out / "teams.parquet", index=False)
    ps = player_seasons(values, players, teams)
    ps.to_parquet(path, index=False)
    logger.info("Wrote %s player-season rows (%s eligible attackers)", len(ps), int(ps["eligible"].sum()))
    return path
