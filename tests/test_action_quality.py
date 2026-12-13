import numpy as np
import pandas as pd
import pytest

pytest.importorskip("socceraction")
pytest.importorskip("sklearn")

from socceraction.spadl import config as spadl  # noqa: E402

from skm.models.action_quality import action_quality, context_features, player_aq, score_diff_before  # noqa: E402

SHOT, PASS = spadl.actiontypes.index("shot"), spadl.actiontypes.index("pass")
OK, FAIL, OWN = spadl.results.index("success"), spadl.results.index("fail"), spadl.results.index("owngoal")


def test_score_diff_counts_goals_and_own_goals_before_the_action():
    games = pd.DataFrame({"game_id": [1], "home_team_id": [10], "away_team_id": [20]})
    a = pd.DataFrame({
        "game_id": 1, "period_id": 1, "action_id": range(5),
        "time_seconds": [10, 20, 30, 40, 50],
        "team_id": [10, 20, 20, 10, 20],
        "type_id": [SHOT, PASS, PASS, PASS, PASS],
        "result_id": [OK, FAIL, OWN, OK, OK],  # home goal; away own goal (home +1)
    })
    # before each action, from the acting team's side
    assert score_diff_before(a, games).tolist() == [0, -1, -1, 2, -2]


def test_context_flips_away_team_to_attack_left_to_right():
    games = pd.DataFrame({"game_id": [1], "home_team_id": [10]})
    a = pd.DataFrame({
        "game_id": 1, "period_id": 1, "action_id": [0, 1], "time_seconds": [0, 1],
        "team_id": [10, 20], "type_id": PASS, "result_id": OK,
        "start_x": [90.0, 15.0], "start_y": [34.0, 34.0], "end_x": [95.0, 10.0], "end_y": [34.0, 34.0],
    })
    X = context_features(a, games, "execution")
    assert X["start_x"].tolist() == [90.0, 90.0]
    assert X["end_x"].tolist() == [95.0, 95.0]
    assert X["goal_dist"].iloc[0] == pytest.approx(15.0)


def test_aq_removes_situational_value_and_keeps_player_skill():
    rng = np.random.default_rng(0)
    n = 2000
    x = rng.uniform(0, 105, n)
    player = rng.integers(0, 2, n)
    # value rises with field position; player 1 adds +0.01 on top
    value = 0.001 * x + 0.01 * player + rng.normal(0, 0.002, n)
    a = pd.DataFrame({
        "game_id": np.arange(n) % 12, "period_id": 1, "action_id": np.arange(n), "time_seconds": 0.0,
        "team_id": 10, "player_id": player, "type_id": PASS, "result_id": FAIL,
        "start_x": x, "start_y": 34.0, "end_x": x, "end_y": 34.0, "delta_p": value,
    })
    games = pd.DataFrame({"game_id": range(12), "home_team_id": 10})
    p = player_aq(action_quality(a, games, n_folds=3), shrinkage_k=0).set_index("player_id")
    assert p.loc[1, "aq_mean_raw"] - p.loc[0, "aq_mean_raw"] == pytest.approx(0.01, abs=0.002)


def test_block_features_use_only_prior_actions_and_opponent_frame():
    from socceraction.spadl import config as spadl

    from skm.models.action_quality import block_features

    tackle, pas = spadl.actiontypes.index("tackle"), spadl.actiontypes.index("pass")
    games = pd.DataFrame({"game_id": [1, 2], "home_team_id": [10, 10], "away_team_id": [20, 20],
                          "comp": ["x", "x"], "season": ["s", "s"]})
    # Game 1: away tackles at raw x=95 (i.e. 10 m from its own goal), then home passes.
    a = pd.DataFrame({
        "game_id": [1, 1, 1, 2, 2],
        "action_id": [0, 1, 2, 0, 1],
        "team_id": [20, 10, 10, 20, 10],
        "period_id": [1, 1, 1, 1, 1],
        "time_seconds": [10.0, 20.0, 30.0, 10.0, 20.0],
        "type_id": [tackle, pas, pas, tackle, pas],
        "start_x": [95.0, 80.0, 30.0, 55.0, 50.0],
    })
    f = block_features(a, games)
    assert np.isnan(f.loc[0, "opp_def_height"])            # nothing before the first action
    assert f.loc[1, "opp_def_height"] == pytest.approx(10.0)  # away tackle seen in away's frame
    assert f.loc[1, "possession_share"] == pytest.approx(0.0)
    assert f.loc[2, "possession_share"] == pytest.approx(0.5)
    assert f.loc[2, "final_third_share"] == pytest.approx(1.0)  # the pass at x=80 is in the final third
    # Season prior for game 1 comes from the away team's tackle in game 2 (raw 55 → 50 m).
    assert f.loc[1, "opp_def_height_season"] == pytest.approx(50.0)
    assert f.loc[4, "opp_def_height_season"] == pytest.approx(10.0)
