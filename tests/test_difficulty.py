"""Difficulty D must not depend on which way the acting team attacks.

SPADL stores away-team actions mirrored (the away team attacks towards
x = 0), so D has to be fitted and scored in a per-team left-to-right frame.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("socceraction")
import socceraction.spadl as spadl  # noqa: E402

from skm.models.difficulty import (  # noqa: E402
    compute_difficulty,
    fit_difficulty_model,
    to_left_to_right,
)

HOME, AWAY = 1, 2
PASS = spadl.config.actiontypes.index("pass")
FOOT = spadl.config.bodyparts.index("foot")
FAIL = spadl.config.results.index("fail")
SUCCESS = spadl.config.results.index("success")


def _games():
    return pd.DataFrame({"game_id": [10, 11], "home_team_id": [HOME, AWAY]}).set_index("game_id")


def _synthetic_passes(n=3000, seed=0):
    """Passes for both teams, each given in SPADL's mirrored frame.

    Completion is driven by where the pass ends *in the acting team's own
    attacking direction*: passes into the final third fail more often.
    """
    rng = np.random.default_rng(seed)
    sx, sy = rng.uniform(0, 105, n), rng.uniform(0, 68, n)
    ex, ey = rng.uniform(0, 105, n), rng.uniform(0, 68, n)
    p_success = 0.95 - 0.7 * (ex / 105.0)
    success = rng.uniform(size=n) < p_success

    game_id = rng.choice([10, 11], n)
    team_id = rng.choice([HOME, AWAY], n)
    home_of_game = np.where(game_id == 10, HOME, AWAY)
    away = team_id != home_of_game
    # Store away actions as SPADL does: mirrored.
    sx, ex = np.where(away, 105 - sx, sx), np.where(away, 105 - ex, ex)
    sy, ey = np.where(away, 68 - sy, sy), np.where(away, 68 - ey, ey)
    return pd.DataFrame(
        {
            "game_id": game_id,
            "team_id": team_id,
            "type_id": PASS,
            "result_id": np.where(success, SUCCESS, FAIL),
            "bodypart_id": FOOT,
            "start_x": sx,
            "start_y": sy,
            "end_x": ex,
            "end_y": ey,
            "under_pressure": False,
        },
        # Non-default index: D must come back aligned to it.
        index=pd.RangeIndex(1000, 1000 + n),
    )


def _one_pass(team_id, sx, sy, ex, ey, game_id=10):
    return {
        "game_id": game_id,
        "team_id": team_id,
        "type_id": PASS,
        "result_id": SUCCESS,
        "bodypart_id": FOOT,
        "start_x": sx,
        "start_y": sy,
        "end_x": ex,
        "end_y": ey,
        "under_pressure": False,
    }


def test_mirrored_away_action_has_same_difficulty_as_home_action():
    games = _games()
    model, scaler, cols = fit_difficulty_model(_synthetic_passes(), games)

    # The same pass — from own half into the final third — once by the home
    # team (attacks towards x = 105) and once by the away team, which SPADL
    # stores mirrored.
    probe = pd.DataFrame(
        [
            _one_pass(HOME, 40.0, 20.0, 95.0, 30.0),
            _one_pass(AWAY, 105 - 40.0, 68 - 20.0, 105 - 95.0, 68 - 30.0),
        ],
        index=[7, 3],
    )
    d = compute_difficulty(probe, games, model, scaler, cols)

    assert list(d.index) == [7, 3]
    assert d.loc[7] == pytest.approx(d.loc[3])
    # And it is a genuinely hard pass, not a clipped constant: a short pass
    # back into the own half is easier for both teams.
    easy = pd.DataFrame(
        [
            _one_pass(HOME, 40.0, 20.0, 20.0, 30.0),
            _one_pass(AWAY, 105 - 40.0, 68 - 20.0, 105 - 20.0, 68 - 30.0),
        ]
    )
    d_easy = compute_difficulty(easy, games, model, scaler, cols)
    assert d_easy.iloc[0] == pytest.approx(d_easy.iloc[1])
    assert d.loc[7] > d_easy.iloc[0]


def test_home_team_is_per_game():
    """Team 2 is away in game 10 but home in game 11."""
    games = _games()
    model, scaler, cols = fit_difficulty_model(_synthetic_passes(), games)
    probe = pd.DataFrame(
        [
            _one_pass(AWAY, 105 - 40.0, 68 - 20.0, 105 - 95.0, 68 - 30.0, game_id=10),
            _one_pass(AWAY, 40.0, 20.0, 95.0, 30.0, game_id=11),
        ]
    )
    d = compute_difficulty(probe, games, model, scaler, cols)
    assert d.iloc[0] == pytest.approx(d.iloc[1])


def test_to_left_to_right_matches_socceraction_per_game():
    actions = _synthetic_passes(n=200, seed=1)
    games = _games()
    ours = to_left_to_right(actions, games)
    theirs = pd.concat(
        spadl.play_left_to_right(grp, int(games.loc[gid, "home_team_id"]))
        for gid, grp in actions.groupby("game_id")
    ).loc[actions.index]

    assert ours.index.equals(actions.index)
    cols = ["start_x", "start_y", "end_x", "end_y"]
    np.testing.assert_allclose(ours[cols].to_numpy(), theirs[cols].to_numpy())
    # Input untouched.
    assert not actions[cols].equals(ours[cols])


def test_games_with_game_id_column_and_missing_game():
    actions = _synthetic_passes(n=50)
    games_col = _games().reset_index()
    pd.testing.assert_frame_equal(
        to_left_to_right(actions, games_col), to_left_to_right(actions, _games())
    )
    with pytest.raises(ValueError, match="home_team_id"):
        to_left_to_right(actions.assign(game_id=99), _games())
