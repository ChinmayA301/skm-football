"""OpenPlay → Opta-layout conversion (no downloads; synthetic rows)."""

import pandas as pd
import pytest

from skm.data import openplay as op


def _events(rows):
    base = dict(provider_match_id=1, period="FirstHalf", minute=0, second=0.0, provider_team_id=10,
                provider_player_id=100, outcome="Successful", x=50.0, y=50.0, end_x=None, end_y=None)
    return pd.DataFrame([{**base, **r} for r in rows])


SHOTS = pd.DataFrame(columns=["provider_match_id", "event_id", "goal_mouth_y", "play_pattern", "is_own_goal", "body_part"])


def test_home_team_fallbacks_fixture_then_formation_then_first_event():
    fixtures = pd.DataFrame({"provider_match_id": [1, 2, 3], "provider_home_team_id": [10, None, None]})
    formations = pd.DataFrame({"provider_match_id": [2, 2], "provider_team_id": [21, 22], "side": ["away", "home"]})
    events = pd.DataFrame(
        {"provider_match_id": [1, 2, 3, 3], "event_id": [1, 1, 1, 2], "provider_team_id": [11, 21, 31, 32]}
    )
    assert op.home_teams(fixtures, events, formations) == {1: 10, 2: 22, 3: 31}


def test_outfield_saves_are_dropped_keeper_saves_kept():
    ev = _events([
        dict(event_id=1, event_type="Save", provider_player_id=1),   # keeper
        dict(event_id=2, event_type="Save", provider_player_id=5),   # outfield block
        dict(event_id=3, event_type="Pass", provider_player_id=5, end_x=60.0, end_y=50.0),
    ])
    out = op.to_opta_events(ev, SHOTS, keepers={(1, 1)})
    assert out["event_id"].tolist() == [1, 3]
    assert out["type_name"].tolist() == ["save", "pass"]


def test_pass_qualifiers_from_geometry():
    p = pd.DataFrame({
        "x":     [99.6, 99.6, 40.0, 5.0, 85.0, 50.0],
        "y":     [0.3,  99.8, 0.0, 50.0, 10.0, 50.0],
        "end_x": [94.0, 97.0, 45.0, 60.0, 95.0, 60.0],
        "end_y": [50.0, 90.0, 10.0, 40.0, 50.0, 50.0],
    })
    is_gk = pd.Series([False, False, False, True, False, False])
    q = op.infer_pass_qualifiers(p, is_gk)
    assert q[0] == {op.Q_CORNER: True, op.Q_CROSS: True}  # corner into the box
    assert q[1] == {op.Q_CORNER: True}                    # short corner
    assert q[2] == {op.Q_THROW_IN: True}
    assert q[3] == {op.Q_GOAL_KICK: True}
    assert q[4] == {op.Q_CROSS: True}
    assert q[5] == {}


def test_convert_types_with_socceraction():
    pytest.importorskip("socceraction")
    from socceraction.spadl import config as spadl

    ev = _events([
        dict(event_id=1, event_type="Pass", x=99.6, y=0.3, end_x=94.0, end_y=50.0),
        dict(event_id=2, event_type="Pass", second=5.0, x=40.0, y=0.0, end_x=45.0, end_y=10.0),
        dict(event_id=3, event_type="Pass", second=9.0, x=50.0, y=50.0, end_x=60.0, end_y=50.0),
    ])
    fixtures = pd.DataFrame({"provider_match_id": [1], "provider_home_team_id": [10]})
    actions = op.convert(ev, SHOTS, fixtures, keepers=set())
    types = [spadl.actiontypes[t] for t in actions["type_id"]]
    assert types[0] == "corner_crossed"
    assert "throw_in" in types and "pass" in types
