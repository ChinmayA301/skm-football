from skm.data.features import (
    assign_zone,
    is_progressive,
    minute_bucket,
    scoreline_state,
)


def test_assign_zone_center():
    assert assign_zone(60.0, 40.0) == "6_4"


def test_progressive_pass_forward():
    assert is_progressive(50.0, 40.0, 65.0, 40.0, attacking_right=True) is True


def test_minute_bucket():
    assert minute_bucket(78) == "75-90"


def test_scoreline_state():
    assert scoreline_state(1, 1, team_is_home=True) == "drawing"
    assert scoreline_state(2, 1, team_is_home=False) == "trailing"


def test_add_event_links_preserves_ids_and_faced_shot_xg():
    import numpy as np
    import pandas as pd

    from skm.data.features import add_event_links

    df = pd.DataFrame(
        {
            "id": ["p1", "s1", "gk1"],
            "event_type": ["Pass", "Shot", "Goal Keeper"],
            "shot_xg": [np.nan, 0.31, np.nan],
            "pass_assisted_shot_id": ["s1", None, None],
            "shot_key_pass_id": [None, "p1", None],
            "related_events": [["s1"], ["p1", "gk1"], ["s1"]],
        }
    )
    out = add_event_links(df)
    assert out["event_id"].tolist() == ["p1", "s1", "gk1"]
    assert out.loc[0, "pass_assisted_shot_id"] == "s1"
    assert out.loc[1, "shot_key_pass_id"] == "p1"
    assert out.loc[2, "faced_shot_xg"] == 0.31  # keeper inherits the shot it faced
    assert np.isnan(out.loc[0, "faced_shot_xg"])


def test_add_event_links_reads_nested_dicts():
    import pandas as pd

    from skm.data.features import add_event_links

    df = pd.DataFrame(
        {
            "id": ["p1"],
            "event_type": ["Pass"],
            "pass": [{"assisted_shot_id": "s9"}],
        }
    )
    assert add_event_links(df).loc[0, "pass_assisted_shot_id"] == "s9"


def test_flat_events_keep_shot_outcome():
    import pandas as pd

    from skm.data.features import flatten_events

    raw = pd.DataFrame(
        {
            "id": ["s1"],
            "type": ["Shot"],
            "player": ["X"],
            "player_id": [1],
            "team": ["A"],
            "location": [[110.0, 40.0]],
            "pass_end_location": [None],
            "shot_outcome": ["Goal"],
            "shot_statsbomb_xg": [0.3],
            "minute": [10],
            "second": [5],
        }
    )
    row = pd.Series({"match_id": 1, "home_team": "A", "away_team": "B"})
    assert flatten_events(raw, row).loc[0, "outcome"] == "Goal"
