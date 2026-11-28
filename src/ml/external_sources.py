"""Loaders for eatpizzanot/soccer-dataset (HuggingFace), Transfermarkt, and ESPN cache."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from ml.espn_client import EspnCacheClient
from ml.matcher import assign_season_from_csv_windows, parse_summary_record

HF_BASE_URL = "https://huggingface.co/datasets/eatpizzanot/soccer-dataset/resolve/main"
HF_REQUIRED_FILES = (
    "leagues.parquet",
    "teams.parquet",
    "fixtures.parquet",
    "fixture_lineups.parquet",
    "fixture_players.parquet",
    "fixture_players_stats_flat.parquet",
    "players.parquet",
)

TM_BASE_URL = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
TM_REQUIRED_FILES = (
    "competitions.csv.gz",
    "clubs.csv.gz",
    "games.csv.gz",
    "players.csv.gz",
    "player_valuations.csv.gz",
    "game_lineups.csv.gz",
    "appearances.csv.gz",
)

HF_FD_TO_DIV: dict[str, str] = {
    "E0": "E0",
    "E1": "E1",
    "E2": "E2",
    "E3": "E3",
    "EC": "EC",
    "SP1": "SP1",
    "SP2": "SP2",
    "I1": "I1",
    "I2": "I2",
    "F1": "F1",
    "F2": "F2",
    "D1": "D1",
    "D2": "D2",
    "N1": "N1",
    "P1": "P1",
    "B1": "B1",
    "T1": "T1",
    "GRE": "G1",
    "SC0": "SC0",
    "SC1": "SC1",
    "SC2": "SC2",
    "SC3": "SC3",
}

TM_COMP_TO_DIV: dict[str, str] = {
    "GB1": "E0",
    "ES1": "SP1",
    "IT1": "I1",
    "L1": "D1",
    "FR1": "F1",
    "NL1": "N1",
    "PO1": "P1",
    "BE1": "B1",
    "TR1": "T1",
    "GR1": "G1",
    "SC1": "SC0",
}

DEFAULT_HF_DIR = Path(".cache") / "hf_soccer"
DEFAULT_TM_DIR = Path(".cache") / "transfermarkt"


def _download_missing_files(
    base_url: str,
    filenames: tuple[str, ...],
    dest_dir: Path,
    *,
    refresh: bool = False,
    headers: dict[str, str] | None = None,
) -> None:
    """Download required dataset files into dest_dir atomically unless already cached."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for fn in filenames:
        dest = dest_dir / fn
        if dest.exists() and dest.stat().st_size > 0 and not refresh:
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        with requests.get(
            f"{base_url}/{fn}", headers=headers, stream=True, timeout=120
        ) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
        tmp.replace(dest)
        print(f"  downloaded {fn} -> {dest}", flush=True)


def ensure_hf_cache(hf_dir: Path = DEFAULT_HF_DIR, *, refresh: bool = False) -> None:
    """Ensure eatpizzanot/soccer-dataset Parquet files exist locally."""
    _download_missing_files(HF_BASE_URL, HF_REQUIRED_FILES, hf_dir, refresh=refresh)


def ensure_tm_cache(tm_dir: Path = DEFAULT_TM_DIR, *, refresh: bool = False) -> None:
    """Ensure dcaribou/transfermarkt-datasets files exist locally."""
    _download_missing_files(
        TM_BASE_URL,
        TM_REQUIRED_FILES,
        tm_dir,
        refresh=refresh,
        headers={"User-Agent": "curl/8.0"},
    )


@dataclass
class HfDatasetBundle:
    """Filtered HuggingFace soccer-dataset tables relevant to the 22 target divisions."""

    matches_source: pd.DataFrame
    team_fd_aliases: dict[str, str]
    fixture_lineups: pd.DataFrame
    fixture_players: pd.DataFrame
    fixture_player_stats: pd.DataFrame
    players: pd.DataFrame


@dataclass
class TmDatasetBundle:
    """Filtered Transfermarkt tables relevant to the target divisions and players."""

    matches_source: pd.DataFrame
    game_lineups: pd.DataFrame
    appearances: pd.DataFrame
    players: pd.DataFrame
    player_valuations: pd.DataFrame


@dataclass
class EspnCacheBundle:
    """Parsed matches and lineups from the local ESPN SQLite cache."""

    matches_source: pd.DataFrame
    match_meta: pd.DataFrame
    lineups: pd.DataFrame


def load_hf_bundle(hf_dir: Path, csv_df: pd.DataFrame) -> HfDatasetBundle | None:
    """Load and pre-filter eatpizzanot/soccer-dataset Parquet files."""
    if not (hf_dir / "fixtures.parquet").exists():
        return None

    leagues = pd.read_parquet(hf_dir / "leagues.parquet")
    leagues_sub = leagues[leagues["fd_code"].isin(HF_FD_TO_DIV.keys())].copy()
    leagues_sub["div"] = leagues_sub["fd_code"].map(HF_FD_TO_DIV)
    league_id_to_div = {
        int(r["id"]): str(r["div"])
        for r in leagues_sub[["id", "div"]].to_dict("records")
    }

    teams = pd.read_parquet(hf_dir / "teams.parquet", columns=["id", "name", "fd_name"])
    team_name_map = {str(r["id"]): str(r["name"]) for r in teams.to_dict("records")}
    team_fd_aliases = {
        str(r["id"]): str(r["fd_name"])
        for r in teams.dropna(subset=["fd_name"]).to_dict("records")
    }

    fixtures = pd.read_parquet(
        hf_dir / "fixtures.parquet",
        columns=[
            "id",
            "date_utc",
            "league_id",
            "home_team_id",
            "away_team_id",
            "goals_home",
            "goals_away",
            "status_norm",
            "is_played",
        ],
    )
    fixtures = fixtures[
        fixtures["league_id"].isin(league_id_to_div.keys())
        & (fixtures["date_utc"] >= "2016-06-01")
    ].copy()
    fixtures["div"] = fixtures["league_id"].map(league_id_to_div)
    fixtures["match_date"] = pd.to_datetime(
        fixtures["date_utc"], utc=True, errors="coerce"
    ).dt.tz_localize(None)
    fixtures["season"] = assign_season_from_csv_windows(csv_df, fixtures)
    fixtures = fixtures.dropna(subset=["season"]).copy()

    fixtures["source_id"] = fixtures["id"].astype(str)
    fixtures["home_team_id"] = fixtures["home_team_id"].astype(str)
    fixtures["away_team_id"] = fixtures["away_team_id"].astype(str)
    fixtures["home_team_name"] = fixtures["home_team_id"].map(team_name_map).fillna("")
    fixtures["away_team_name"] = fixtures["away_team_id"].map(team_name_map).fillna("")
    fixtures["home_score"] = fixtures["goals_home"]
    fixtures["away_score"] = fixtures["goals_away"]

    fx_ids = set(fixtures["id"].astype(int).tolist())

    fl = pd.read_parquet(hf_dir / "fixture_lineups.parquet")
    fl = fl[fl["fixture_id"].isin(fx_ids)].copy()

    fp = pd.read_parquet(hf_dir / "fixture_players.parquet")
    fp = fp[fp["fixture_id"].isin(fx_ids)].copy()

    # Keep only fixtures that actually carry lineup rows so unmerged CSV stubs do not shadow real API-Football fixtures
    fp_ids = set(fp["fixture_id"].astype(int).tolist())
    fixtures = fixtures[fixtures["id"].isin(fp_ids)].copy()

    fps = pd.read_parquet(hf_dir / "fixture_players_stats_flat.parquet")
    fps = fps[fps["fixture_id"].isin(fp_ids)].copy()

    players = pd.read_parquet(hf_dir / "players.parquet")

    return HfDatasetBundle(
        matches_source=fixtures,
        team_fd_aliases=team_fd_aliases,
        fixture_lineups=fl,
        fixture_players=fp,
        fixture_player_stats=fps,
        players=players,
    )


def load_tm_bundle(tm_dir: Path, csv_df: pd.DataFrame) -> TmDatasetBundle | None:
    """Load and pre-filter Transfermarkt CSV.gz files."""
    if not (tm_dir / "games.csv.gz").exists():
        return None

    games = pd.read_csv(
        tm_dir / "games.csv.gz",
        usecols=[
            "game_id",
            "competition_id",
            "date",
            "home_club_id",
            "away_club_id",
            "home_club_name",
            "away_club_name",
            "home_club_goals",
            "away_club_goals",
        ],
    )
    games = games[
        games["competition_id"].isin(TM_COMP_TO_DIV.keys())
        & (games["date"] >= "2016-06-01")
    ].copy()
    games["div"] = games["competition_id"].map(TM_COMP_TO_DIV)
    games["match_date"] = pd.to_datetime(games["date"], errors="coerce")
    games["season"] = assign_season_from_csv_windows(csv_df, games)
    games = games.dropna(subset=["season"]).copy()

    clubs = pd.read_csv(tm_dir / "clubs.csv.gz", usecols=["club_id", "name"])
    club_names = {str(r["club_id"]): str(r["name"]) for r in clubs.to_dict("records")}

    games["source_id"] = games["game_id"].astype(str)
    games["home_team_id"] = games["home_club_id"].fillna(-1).astype(int).astype(str)
    games["away_team_id"] = games["away_club_id"].fillna(-1).astype(int).astype(str)
    games["home_team_name"] = (
        games["home_club_name"].fillna(games["home_team_id"].map(club_names)).fillna("")
    )
    games["away_team_name"] = (
        games["away_club_name"].fillna(games["away_team_id"].map(club_names)).fillna("")
    )
    games["home_score"] = games["home_club_goals"]
    games["away_score"] = games["away_club_goals"]

    tm_game_ids = set(games["game_id"].astype(int).tolist())

    gl = pd.read_csv(
        tm_dir / "game_lineups.csv.gz",
        usecols=[
            "game_id",
            "player_id",
            "club_id",
            "player_name",
            "type",
            "position",
            "number",
            "team_captain",
        ],
        dtype={"number": "string"},
        low_memory=False,
    )
    gl = gl[gl["game_id"].isin(tm_game_ids)].copy()
    gl_ids = set(gl["game_id"].astype(int).tolist())
    games = games[games["game_id"].isin(gl_ids)].copy()

    app = pd.read_csv(
        tm_dir / "appearances.csv.gz",
        usecols=[
            "game_id",
            "player_id",
            "player_club_id",
            "yellow_cards",
            "red_cards",
            "goals",
            "assists",
            "minutes_played",
        ],
    )
    app = app[app["game_id"].isin(tm_game_ids)].copy()

    players = pd.read_csv(
        tm_dir / "players.csv.gz",
        usecols=[
            "player_id",
            "name",
            "date_of_birth",
            "sub_position",
            "position",
            "foot",
            "height_in_cm",
            "market_value_in_eur",
            "highest_market_value_in_eur",
            "country_of_citizenship",
        ],
    )

    valuations = pd.read_csv(
        tm_dir / "player_valuations.csv.gz",
        usecols=["player_id", "date", "market_value_in_eur"],
    )
    valuations["date"] = pd.to_datetime(valuations["date"], errors="coerce")
    valuations = valuations.dropna(
        subset=["player_id", "date", "market_value_in_eur"]
    ).copy()
    valuations["player_id"] = valuations["player_id"].astype("int64")
    valuations = valuations.sort_values(["date", "player_id"]).drop_duplicates(
        subset=["player_id", "date"], keep="last"
    )

    return TmDatasetBundle(
        matches_source=games,
        game_lineups=gl,
        appearances=app,
        players=players,
        player_valuations=valuations,
    )


def load_espn_cache_bundle(
    cache_db: Path, csv_df: pd.DataFrame
) -> EspnCacheBundle | None:
    """Load any cached status-200 ESPN summaries from local SQLite."""
    if not cache_db.exists():
        return None
    client = EspnCacheClient(cache_db=cache_db, max_workers=1)
    try:
        events_df = client.read_events_index()
        summaries = client.iter_cached_summaries()
    finally:
        client.close()

    if events_df.empty or not summaries:
        return None

    parsed_matches: list[dict[str, Any]] = []
    parsed_lineups: list[dict[str, Any]] = []
    for eid, payload in summaries:
        m_rec, l_rows = parse_summary_record(eid, payload)
        if m_rec is not None:
            parsed_matches.append(m_rec)
            parsed_lineups.extend(l_rows)

    if not parsed_matches:
        return None

    em = pd.DataFrame(parsed_matches)
    em["match_date"] = pd.to_datetime(
        em["espn_date_utc"], utc=True, errors="coerce"
    ).dt.tz_localize(None)
    merged = (
        events_df.merge(em, left_on="event_id", right_on="espn_event_id", how="inner")
        .drop_duplicates(subset=["div", "season", "event_id"])
        .copy()
    )
    merged["season"] = assign_season_from_csv_windows(csv_df, merged)
    merged = merged.dropna(subset=["season"]).copy()
    merged["source_id"] = merged["espn_event_id"].astype(str)
    merged["home_team_id"] = merged["espn_home_team_id"].astype(str)
    merged["away_team_id"] = merged["espn_away_team_id"].astype(str)
    merged["home_team_name"] = merged["espn_home_team"].astype(str)
    merged["away_team_name"] = merged["espn_away_team"].astype(str)
    merged["home_score"] = merged["espn_home_score"]
    merged["away_score"] = merged["espn_away_score"]

    return EspnCacheBundle(
        matches_source=merged,
        match_meta=merged,
        lineups=pd.DataFrame(parsed_lineups),
    )
