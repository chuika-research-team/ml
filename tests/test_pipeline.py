"""Unit tests for CSV loading, matching, pre-match rolling ratings, and enrichment."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from ml.csv_loader import load_all_csv_matches
from ml.enrichment import build_hf_tm_player_bridge, compute_prematch_rolling_features
from ml.external_sources import HF_REQUIRED_FILES, ensure_hf_cache
from ml.matcher import (
    assign_season_from_csv_windows,
    link_csv_to_source,
    normalize_position_group,
    parse_summary_record,
    team_similarity,
)


def test_team_similarity_handles_aliases_and_prefixes() -> None:
    assert team_similarity("Man United", "Manchester United") == 1.0
    assert team_similarity("Nott'm Forest", "Nottingham Forest") == 1.0
    assert team_similarity("Dortmund", "Borussia Dortmund") >= 0.80
    assert team_similarity("QPR", "Queens Park Rangers") >= 0.70
    assert team_similarity("Arsenal", "Chelsea") < 0.50


def test_normalize_position_group() -> None:
    assert normalize_position_group("Goalkeeper") == "G"
    assert normalize_position_group("D") == "D"
    assert normalize_position_group("Centre-Back") == "D"
    assert normalize_position_group("Defensive Midfield") == "M"
    assert normalize_position_group("Attacking Midfield") == "M"
    assert normalize_position_group("striker") == "F"
    assert normalize_position_group("SUB") is None


def test_csv_loader_cp1252_and_unnamed_cols(tmp_path: Path) -> None:
    s_dir = tmp_path / "s2526"
    s_dir.mkdir()
    csv_file = s_dir / "D1.csv"
    csv_file.write_bytes(
        (
            "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HTHG,HTAG,HTR,B365H,B365D,B365A,Unnamed: 13\n"
            "D1,22/08/2025,FC Köln,Bayern Munich,1,3,A,0,2,A,6.5,4.5,1.45,\n"
        ).encode("cp1252")
    )
    df = load_all_csv_matches(tmp_path)
    assert len(df) == 1
    assert "Unnamed: 13" not in df.columns
    assert df.loc[0, "HomeTeam"] == "FC Köln"
    assert df.loc[0, "match_uid"] == "s2526_D1_0000"


def test_assign_season_from_csv_windows_handles_covid_july() -> None:
    csv_df = pd.DataFrame(
        [
            {"Div": "E0", "season": "s1920", "Date": pd.Timestamp("2019-08-09")},
            {"Div": "E0", "season": "s1920", "Date": pd.Timestamp("2020-07-26")},
            {"Div": "E0", "season": "s2021", "Date": pd.Timestamp("2020-09-12")},
            {"Div": "E0", "season": "s2021", "Date": pd.Timestamp("2021-05-23")},
        ]
    )
    src_df = pd.DataFrame(
        [
            {"div": "E0", "match_date": pd.Timestamp("2020-07-15")},
            {"div": "E0", "match_date": pd.Timestamp("2020-09-14")},
        ]
    )
    res = assign_season_from_csv_windows(csv_df, src_df)
    assert list(res) == ["s1920", "s2021"]


def test_parse_summary_record_bool_and_dict_subs() -> None:
    payload = {
        "competition": {
            "date": "2025-08-22T18:30Z",
            "status": {"type": {"name": "STATUS_FULL_TIME"}},
            "competitors": [
                {
                    "homeAway": "away",
                    "score": "3",
                    "team": {"id": "132", "displayName": "Bayern Munich"},
                },
                {
                    "homeAway": "home",
                    "score": "1",
                    "team": {"id": "122", "displayName": "1. FC Köln"},
                },
            ],
        },
        "gameInfo": {"attendance": 50000, "venue": {"fullName": "RheinEnergieStadion"}},
        "rosters": [
            {
                "homeAway": "away",
                "formation": "4-2-3-1",
                "team": {"id": "132", "displayName": "Bayern Munich"},
                "roster": [
                    {
                        "starter": True,
                        "jersey": "9",
                        "formationPlace": "9",
                        "athlete": {"id": "10", "displayName": "Harry Kane"},
                        "position": {"name": "Forward", "abbreviation": "F"},
                        "subbedIn": False,
                        "subbedOut": {"didSub": True, "clock": {"displayValue": "88'"}},
                        "stats": [{"name": "totalGoals", "value": 2.0}],
                    }
                ],
            },
            {
                "homeAway": "home",
                "formation": "4-4-2",
                "team": {"id": "122", "displayName": "1. FC Köln"},
                "roster": [
                    {
                        "starter": False,
                        "jersey": "7",
                        "athlete": {"id": "20", "displayName": "Luca Waldschmidt"},
                        "position": {"name": "Midfielder", "abbreviation": "M"},
                        "subbedIn": True,
                        "subbedOut": False,
                        "plays": [
                            {"substitution": True, "clock": {"displayValue": "90'+2'"}}
                        ],
                        "stats": [],
                    }
                ],
            },
        ],
    }
    match_rec, lineups = parse_summary_record("999", payload)
    assert match_rec is not None
    assert match_rec["espn_home_team"] == "1. FC Köln"
    assert match_rec["espn_away_score"] == 3
    assert match_rec["has_lineup"] is True
    assert len(lineups) == 2
    kane = next(r for r in lineups if r["espn_player_id"] == "10")
    assert kane["subbed_out"] is True
    assert kane["sub_out_min"] == 88
    assert kane["stat_totalGoals"] == 2.0
    luca = next(r for r in lineups if r["espn_player_id"] == "20")
    assert luca["subbed_in"] is True
    assert luca["sub_in_min"] == 92


def test_link_csv_to_source_and_player_bridge() -> None:
    csv_df = pd.DataFrame(
        [
            {
                "match_uid": "s2526_E0_0000",
                "season": "s2526",
                "Div": "E0",
                "Date": pd.Timestamp("2025-08-16"),
                "HomeTeam": "Man United",
                "AwayTeam": "Wolves",
                "FTHG": pd.Series([2], dtype="Int64")[0],
                "FTAG": pd.Series([1], dtype="Int64")[0],
            }
        ]
    )
    src_df = pd.DataFrame(
        [
            {
                "source_id": "777",
                "season": "s2526",
                "div": "E0",
                "match_date": pd.Timestamp("2025-08-16 14:00:00"),
                "home_team_id": "360",
                "home_team_name": "Manchester United",
                "away_team_id": "380",
                "away_team_name": "Wolverhampton Wanderers",
                "home_score": 2,
                "away_score": 1,
            }
        ]
    )
    links, audit = link_csv_to_source(csv_df, src_df, source_name="hf_apifootball")
    assert len(links) == 1
    assert links.loc[0, "source_id"] == "777"
    assert len(audit) == 2

    matches_df = pd.DataFrame(
        [
            {
                "match_uid": "s2526_E0_0000",
                "hf_fixture_id": 777,
                "tm_game_id": 888,
                "hf_home_team_id": "360",
                "hf_away_team_id": "380",
                "tm_home_club_id": "985",
                "tm_away_club_id": "543",
            }
        ]
    )
    hf_fp = pd.DataFrame(
        [
            {
                "fixture_id": 777,
                "team_id": 360,
                "player_id": 101,
                "player_name": "B. Fernandes",
                "number": 8,
                "is_starter": True,
            }
        ]
    )
    tm_gl = pd.DataFrame(
        [
            {
                "game_id": 888,
                "club_id": 985,
                "player_id": 240306,
                "player_name": "Bruno Fernandes",
                "number": 8,
                "type": "starting_lineup",
            }
        ]
    )
    bridge = build_hf_tm_player_bridge(matches_df, hf_fp, tm_gl)
    assert bridge == {101: 240306}


def test_compute_prematch_rolling_features_no_leakage() -> None:
    df = pd.DataFrame(
        [
            {
                "canonical_player_id": "tm:1",
                "date": pd.Timestamp("2025-08-10"),
                "match_uid": "m1",
                "post_rating": 7.0,
                "post_minutes": 90.0,
            },
            {
                "canonical_player_id": "tm:1",
                "date": pd.Timestamp("2025-08-17"),
                "match_uid": "m2",
                "post_rating": np.nan,
                "post_minutes": 45.0,
            },
            {
                "canonical_player_id": "tm:1",
                "date": pd.Timestamp("2025-08-24"),
                "match_uid": "m3",
                "post_rating": 8.0,
                "post_minutes": 90.0,
            },
            {
                "canonical_player_id": "tm:1",
                "date": pd.Timestamp("2025-08-31"),
                "match_uid": "m4",
                "post_rating": 6.5,
                "post_minutes": 80.0,
            },
        ]
    )
    out = compute_prematch_rolling_features(df)
    assert list(out["prematch_rated_matches"]) == [0, 1, 1, 2]
    assert bool(out["prematch_rating_avg5"].isna().iloc[0])
    assert out.loc[1, "prematch_rating_avg5"] == 7.0
    assert out.loc[2, "prematch_rating_avg5"] == 7.0
    assert out.loc[3, "prematch_rating_avg5"] == 7.5
    assert out.loc[3, "prematch_minutes_avg5"] == 75.0


def test_ensure_hf_cache_skips_existing_and_downloads_missing(tmp_path: Path) -> None:
    for fn in HF_REQUIRED_FILES:
        (tmp_path / fn).write_bytes(b"cached")

    with patch("ml.external_sources.requests.get") as mock_get:
        ensure_hf_cache(tmp_path, refresh=False)
        mock_get.assert_not_called()

    (tmp_path / HF_REQUIRED_FILES[0]).unlink()
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.iter_content.return_value = [b"fresh"]
    with patch("ml.external_sources.requests.get", return_value=resp) as mock_get:
        ensure_hf_cache(tmp_path, refresh=False)
        assert mock_get.call_count == 1
        assert (tmp_path / HF_REQUIRED_FILES[0]).read_bytes() == b"fresh"
