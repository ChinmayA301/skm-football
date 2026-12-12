"""OpenPlay event data → SPADL actions.

OpenPlay (data-v0.1.0, credited "openplay (Noah Bair)", CC BY 4.0 as
redistributed) is distributed in the PrinceGOdsplan/football-results-elo-events
release ``archive-pg-1``. It covers the top-5 leagues, Champions League and
Europa League 2014/15–2025/26 plus major international tournaments, which is
what the cross-league study (docs/ELITE_ATTACKER_STUDY.md) needs and StatsBomb
open data lacks.

**Read docs/OPENPLAY_AUDIT.md before publishing anything built on it.** The
event schema is Opta's (as republished by WhoScored), and the upstream licence
could not be verified. Files are downloaded on demand into ``data/raw/openplay``
(gitignored) and are never committed.

Conversion reuses socceraction's Opta converter. Event names are mapped from
OpenPlay's CamelCase to Opta's names; shot qualifiers (penalty, free kick,
own goal, body part) are rebuilt from the shot table. League files carry no
pass qualifiers, so crosses, corners and free kicks arrive as plain passes:
set-piece types are only distinguishable for international tournaments.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import urllib.request
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from skm.config import DATA_PROCESSED, DATA_RAW

logger = logging.getLogger(__name__)

RELEASE_URL = (
    "https://github.com/PrinceGOdsplan/football-results-elo-events/releases/download/archive-pg-1/"
)
OPENPLAY_DIR = DATA_RAW / "openplay"
OPENPLAY_ACTIONS_PARQUET = DATA_PROCESSED / "openplay_actions.parquet"
OPENPLAY_GAMES_PARQUET = DATA_PROCESSED / "openplay_games.parquet"

SUPPORT_FILES = [
    "openplay__openplay_fixture.csv.gz",
    "openplay__openplay_shot.csv.gz",
    "openplay__openplay_formation.csv.gz",
    "openplay__openplay_player_stat.csv.gz",
    "canonical__party_name.csv.gz",
    "canonical__person_name.csv.gz",
]

# OpenPlay CamelCase event names → the Opta names socceraction's converter expects.
TYPE_NAMES: Dict[str, str] = {
    "Pass": "pass",
    "OffsidePass": "offside pass",
    "TakeOn": "take on",
    "Foul": "foul",
    "Tackle": "tackle",
    "Interception": "interception",
    "BlockedPass": "blocked pass",
    "MissedShots": "miss",
    "ShotOnPost": "post",
    "SavedShot": "attempt saved",
    "Goal": "goal",
    "Save": "save",
    "Claim": "claim",
    "Punch": "punch",
    "KeeperPickup": "keeper pick-up",
    "Clearance": "clearance",
    "BallTouch": "ball touch",
    "BallRecovery": "ball recovery",
}
SHOT_TYPES = {"MissedShots", "ShotOnPost", "SavedShot", "Goal"}
PERIODS = {
    "FirstHalf": 1,
    "SecondHalf": 2,
    "FirstPeriodOfExtraTime": 3,
    "SecondPeriodOfExtraTime": 4,
}  # PenaltyShootout and pre/post-match markers are dropped, as for StatsBomb.

# Opta qualifier ids socceraction reads.
Q_PENALTY, Q_FREEKICK_SHOT, Q_OWN_GOAL = 9, 26, 28
Q_HEAD, Q_RIGHT, Q_LEFT, Q_OTHER = 15, 20, 72, 21
Q_CROSS, Q_CORNER, Q_THROW_IN, Q_GOAL_KICK = 2, 6, 107, 124
BODY_PART_Q = {"Head": Q_HEAD, "Right Foot": Q_RIGHT, "Left Foot": Q_LEFT, "Other Body Part": Q_OTHER}


def infer_pass_qualifiers(p: pd.DataFrame, is_gk: pd.Series) -> List[Dict[int, object]]:
    """Rebuild set-piece and cross qualifiers from pass geometry.

    OpenPlay drops Opta's pass qualifiers, so every corner, throw-in, goal kick
    and cross would otherwise reach SPADL as a plain pass. On WC 2022 these
    rules give 8.9 corners, 41 throw-ins, 12.9 goal kicks and 19.6 crosses per
    game against StatsBomb's 9.1 / 36.9 / 15.2 / 21.5 for the same
    tournaments. Free kicks cannot be told apart from open-play passes by
    location and stay plain passes. Coordinates are Opta's 0–100, with the
    passing team attacking towards x = 100.
    """
    into_box = (p["end_x"] >= 83) & p["end_y"].between(21, 79)
    corner = (p["x"] >= 99) & ((p["y"] <= 1) | (p["y"] >= 99))
    throw_in = ((p["y"] <= 0.5) | (p["y"] >= 99.5)) & ~corner
    goal_kick = is_gk & p["x"].between(4, 7) & p["y"].between(30, 70)
    wide = (p["x"] >= 75) & ((p["y"] <= 21) | (p["y"] >= 79))
    # A corner into the box is a crossed corner (socceraction: corner + cross).
    cross = into_box & ((wide & ~throw_in) | corner)
    out: List[Dict[int, object]] = []
    for c, t, g, x in zip(corner, throw_in, goal_kick, cross):
        d: Dict[int, object] = {}
        if c:
            d[Q_CORNER] = True
        if t:
            d[Q_THROW_IN] = True
        if g:
            d[Q_GOAL_KICK] = True
        if x:
            d[Q_CROSS] = True
        out.append(d)
    return out


def goalkeepers(player_stats: pd.DataFrame) -> set:
    """{(provider_match_id, provider_player_id)} of players listed at GK."""
    gk = player_stats[player_stats["position"] == "GK"]
    return set(zip(gk["provider_match_id"].astype(int), gk["provider_player_id"].astype(int)))


def event_file(comp_season: str) -> str:
    """'eng_2324' → release file name for that competition-season."""
    return f"openplay__openplay_event_events_{comp_season}.csv.gz"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _published_checksums(dest: Path) -> Dict[str, str]:
    sums = dest / "SHA256SUMS"
    if not sums.exists():
        urllib.request.urlretrieve(RELEASE_URL + "SHA256SUMS", sums)
    out = {}
    for line in sums.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            out[parts[1]] = parts[0]
    return out


def download(names: Iterable[str], dest: Path = OPENPLAY_DIR) -> List[Path]:
    """Fetch release files (skipping ones already present and verified).

    Every file is checked against the release's published SHA-256; a mismatch
    deletes the file and raises.
    """
    dest.mkdir(parents=True, exist_ok=True)
    sums = _published_checksums(dest)
    paths = []
    for name in names:
        if name not in sums:
            raise ValueError(f"{name} is not in the archive-pg-1 release")
        path = dest / name
        if not (path.exists() and _sha256(path) == sums[name]):
            logger.info("Downloading %s", name)
            urllib.request.urlretrieve(RELEASE_URL + name, path)
            if _sha256(path) != sums[name]:
                path.unlink()
                raise ValueError(f"Checksum mismatch for {name}")
        paths.append(path)
    return paths


def _shot_qualifiers(shots: pd.DataFrame) -> Dict[tuple, Dict[int, object]]:
    """(provider_match_id, event_id) → Opta qualifiers rebuilt from the shot table."""
    q: Dict[tuple, Dict[int, object]] = {}
    for r in shots.itertuples(index=False):
        d: Dict[int, object] = {}
        if r.play_pattern == "Penalty":
            d[Q_PENALTY] = True
        elif r.play_pattern == "Direct Freekick":
            d[Q_FREEKICK_SHOT] = True
        if str(r.is_own_goal) == "t":
            d[Q_OWN_GOAL] = True
        bp = BODY_PART_Q.get(r.body_part)
        if bp is not None:
            d[bp] = True
        q[(int(r.provider_match_id), int(r.event_id))] = d
    return q


def to_opta_events(
    events: pd.DataFrame, shots: pd.DataFrame, keepers: Optional[set] = None
) -> pd.DataFrame:
    """OpenPlay event rows → the column layout socceraction's Opta converter reads.

    ``keepers`` ({(match, player)} from :func:`goalkeepers`) is used to drop
    Opta "Save" events by outfield players: Opta records blocked shots as
    saves, which socceraction would turn into keeper saves (423 of 714 WC 2022
    saves are by outfielders). StatsBomb's converter drops blocks, so dropping
    them keeps the two providers comparable. It also enables goal-kick
    inference.
    """
    ev = events[events["period"].isin(PERIODS)].copy()
    if keepers is not None:
        key = list(zip(ev["provider_match_id"].astype(int), ev["provider_player_id"].fillna(-1).astype(int)))
        is_gk = pd.Series([k in keepers for k in key], index=ev.index)
        keep = ~((ev["event_type"] == "Save") & ~is_gk)
        ev, is_gk = ev[keep], is_gk[keep]
    else:
        is_gk = pd.Series(False, index=ev.index)
    out = pd.DataFrame(
        {
            "game_id": ev["provider_match_id"].astype(int),
            "event_id": ev["event_id"].astype(np.int64),
            "type_name": ev["event_type"].map(TYPE_NAMES).fillna(ev["event_type"].str.lower()),
            "period_id": ev["period"].map(PERIODS).astype(int),
            "minute": ev["minute"].astype(int),
            "second": ev["second"].fillna(0).astype(float),
            "team_id": ev["provider_team_id"].astype(int),
            "player_id": ev["provider_player_id"],
            "outcome": ev["outcome"].eq("Successful"),
            "start_x": ev["x"].astype(float),
            "start_y": ev["y"].astype(float),
        }
    )
    is_shot = ev["event_type"].isin(SHOT_TYPES)
    # Shots carry no end point in events; aim them at the goal mouth like
    # socceraction's own Opta loader. Other end-less events end where they start.
    gm = shots.set_index(["provider_match_id", "event_id"])["goal_mouth_y"]
    gm_y = pd.Series(
        [gm.get((m, e), np.nan) for m, e in zip(ev["provider_match_id"], ev["event_id"])],
        index=ev.index,
    )
    out["end_x"] = np.where(is_shot, 100.0, ev["end_x"].fillna(ev["x"]))
    out["end_y"] = np.where(is_shot, gm_y.fillna(50.0), ev["end_y"].fillna(ev["y"]))

    shot_q = _shot_qualifiers(shots[shots["provider_match_id"].isin(ev["provider_match_id"].unique())])
    is_pass = ev["event_type"].eq("Pass")
    pass_q = iter(infer_pass_qualifiers(ev[is_pass], is_gk[is_pass]))
    out["qualifiers"] = [
        shot_q.get((m, e), {}) if s else (next(pass_q) if p else {})
        for m, e, s, p in zip(ev["provider_match_id"], ev["event_id"], is_shot, is_pass)
    ]
    return out.sort_values(["game_id", "period_id", "minute", "second"], kind="mergesort")


def home_teams(
    fixtures: pd.DataFrame, events: pd.DataFrame, formations: Optional[pd.DataFrame] = None
) -> Dict[int, int]:
    """provider_match_id → home team id, for every match in ``events``.

    The fixture table has no home team for some matches (431 rows overall; 8 of
    the 64 WC 2022 matches have no fixture row at all). The formation table's
    ``side`` fills those (it agrees with the fixture table on all 25,100
    matches both cover). As a last resort the team of the first event is used:
    Opta coordinates put every team attacking left-to-right, so "home" only
    decides which side the converter flips and any consistent choice gives
    correct SPADL. ``build_games`` records the same choice.
    """
    f = fixtures.dropna(subset=["provider_home_team_id"])
    home = dict(zip(f["provider_match_id"].astype(int), f["provider_home_team_id"].astype(int)))
    if formations is not None:
        side = formations[formations["side"] == "home"].drop_duplicates("provider_match_id")
        for m, t in zip(side["provider_match_id"].astype(int), side["provider_team_id"].astype(int)):
            home.setdefault(m, t)
    first = events.sort_values(["provider_match_id", "event_id"]).groupby("provider_match_id")["provider_team_id"].first()
    missing = [int(m) for m in first.index if int(m) not in home]
    if missing:
        logger.warning("%s OpenPlay matches have no home team on record; using first-event team", len(missing))
    for m in missing:
        home[m] = int(first.loc[m])
    return home


def convert(
    events: pd.DataFrame,
    shots: pd.DataFrame,
    fixtures: pd.DataFrame,
    formations: Optional[pd.DataFrame] = None,
    keepers: Optional[set] = None,
) -> pd.DataFrame:
    """Convert OpenPlay events (any number of games) to SPADL actions."""
    from socceraction.spadl import opta as opta_spadl

    events = events.dropna(subset=["provider_team_id"])
    home = home_teams(fixtures, events, formations)
    opta = to_opta_events(events, shots, keepers)
    parts = []
    with warnings.catch_warnings():
        # socceraction's Opta converter triggers a pandas bfill downcast warning per game.
        warnings.simplefilter("ignore", FutureWarning)
        for gid, g in opta.groupby("game_id", sort=False):
            parts.append(opta_spadl.convert_to_actions(g.reset_index(drop=True), home[gid]))
    if not parts:
        return pd.DataFrame()
    actions = pd.concat(parts, ignore_index=True)
    actions["original_event_id"] = actions["original_event_id"].astype(str)
    return actions


def build_games(actions: pd.DataFrame, home: Dict[int, int], fixtures: pd.DataFrame) -> pd.DataFrame:
    """Games table (one row per converted match) for the VAEP pipeline.

    Home/away come from the same mapping the conversion used, so the two agree
    even for matches the fixture table lacks.
    """
    teams = actions.groupby("game_id")["team_id"].unique()
    meta = fixtures.drop_duplicates("provider_match_id").set_index("provider_match_id")
    rows = []
    for gid, ts in teams.items():
        h = home[int(gid)]
        away = [int(t) for t in ts if int(t) != h]
        rows.append(
            {
                "game_id": int(gid),
                "home_team_id": h,
                "away_team_id": away[0] if away else -1,
                "competition": meta["canonical_competition"].get(gid, None),
                "season": meta["canonical_season"].get(gid, None),
            }
        )
    return pd.DataFrame(rows)


def load_and_convert(comp_seasons: List[str], dest: Path = OPENPLAY_DIR) -> tuple:
    """Download (if needed), load and convert several competition-seasons."""
    download(SUPPORT_FILES[:4] + [event_file(cs) for cs in comp_seasons], dest)
    fixtures = pd.read_csv(dest / "openplay__openplay_fixture.csv.gz")
    shots = pd.read_csv(dest / "openplay__openplay_shot.csv.gz", low_memory=False)
    formations = pd.read_csv(
        dest / "openplay__openplay_formation.csv.gz", usecols=["provider_match_id", "provider_team_id", "side"]
    )
    keepers = goalkeepers(
        pd.read_csv(
            dest / "openplay__openplay_player_stat.csv.gz",
            usecols=["provider_match_id", "provider_player_id", "position"],
        )
    )
    frames, home = [], {}
    for cs in comp_seasons:
        ev = pd.read_csv(dest / event_file(cs), low_memory=False)
        home.update(home_teams(fixtures, ev.dropna(subset=["provider_team_id"]), formations))
        a = convert(ev, shots, fixtures, formations, keepers)
        a["comp_season"] = cs
        frames.append(a)
        logger.info("%s: %s actions from %s games", cs, len(a), a["game_id"].nunique())
    actions = pd.concat(frames, ignore_index=True)
    return actions, build_games(actions, home, fixtures)


def main(argv: Optional[list] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Download OpenPlay events and convert to SPADL")
    parser.add_argument(
        "--comp-seasons", required=True,
        help="Comma-separated release keys, e.g. eng_2324,esp_2324,ucl_2324",
    )
    parser.add_argument("--actions-output", default=str(OPENPLAY_ACTIONS_PARQUET))
    parser.add_argument("--games-output", default=str(OPENPLAY_GAMES_PARQUET))
    args = parser.parse_args(argv)
    actions, games = load_and_convert([c.strip() for c in args.comp_seasons.split(",") if c.strip()])
    Path(args.actions_output).parent.mkdir(parents=True, exist_ok=True)
    actions.to_parquet(args.actions_output, index=False)
    games.to_parquet(args.games_output, index=False)
    logger.info("Wrote %s actions, %s games", len(actions), len(games))
    return 0


if __name__ == "__main__":
    sys.exit(main())
