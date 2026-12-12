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
