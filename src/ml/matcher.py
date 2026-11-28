"""Generic cross-source club mapping, match linking, and ESPN summary parsing."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from unidecode import unidecode

_CLUB_STOPWORDS = {
    "fc",
    "cf",
    "sc",
    "ac",
    "as",
    "sv",
    "tsv",
    "vfl",
    "vfb",
    "fk",
    "sk",
    "afc",
    "kv",
    "krc",
    "rsc",
    "rc",
    "cd",
    "ud",
    "sd",
    "rcd",
    "ssc",
    "us",
    "og",
    "aj",
    "st",
    "saint",
    "de",
    "la",
    "del",
    "los",
    "las",
    "the",
    "club",
    "sporting",
    "athletic",
    "atletico",
    "real",
    "1",
    "04",
    "05",
    "98",
}

_KNOWN_TEAM_ALIASES = {
    "man united": "manchester united",
    "man city": "manchester city",
    "nottm forest": "nottingham forest",
    "nott m forest": "nottingham forest",
    "wolves": "wolverhampton wanderers",
    "spurs": "tottenham hotspur",
    "tottenham": "tottenham hotspur",
    "qpr": "queens park rangers",
    "mk dons": "milton keynes dons",
    "sheff utd": "sheffield united",
    "sheff wed": "sheffield wednesday",
    "west brom": "west bromwich albion",
    "ath bilbao": "athletic club",
    "ath madrid": "atletico madrid",
    "sociedad": "real sociedad",
    "betis": "real betis",
    "vallecano": "rayo vallecano",
    "espanol": "espanyol",
    "celta": "celta vigo",
    "psg": "paris saint germain",
    "paris sg": "paris saint germain",
    "st etienne": "saint etienne",
    "mgladbach": "borussia monchengladbach",
    "ein frankfurt": "eintracht frankfurt",
    "fc koln": "fc cologne",
    "koln": "cologne",
    "for sittard": "fortuna sittard",
    "az alkmaar": "az",
    "psv eindhoven": "psv",
    "inter": "internazionale",
    "milan": "ac milan",
    "verona": "hellas verona",
    "sp lisbon": "sporting cp",
    "guimaraes": "vitoria guimaraes",
    "st truiden": "sint truidense",
    "st gilloise": "union saint gilloise",
    "waaslandbeveren": "waasland beveren",
    "karagumruk": "fatih karagumruk",
    "aek": "aek athens",
    "paok": "paok salonika",
    "olympiakos": "olympiacos",
}

_PLAYER_STAT_FIELDS = (
    "appearances",
    "subIns",
    "totalGoals",
    "goalAssists",
    "totalShots",
    "shotsOnTarget",
    "foulsCommitted",
    "foulsSuffered",
    "yellowCards",
    "redCards",
    "ownGoals",
    "saves",
    "goalsConceded",
    "shotsFaced",
)


@dataclass(frozen=True)
class CsvMatchRow:
    """Typed row representation of one Football-Data match."""

    match_uid: str
    date: pd.Timestamp
    home_team: str
    away_team: str
    fthg: int | None
    ftag: int | None


@dataclass(frozen=True)
class SourceMatchRow:
    """Typed row representation of one external source match."""

    source_id: str
    match_date: pd.Timestamp | None
    home_team_id: str
    home_team_name: str
    away_team_id: str
    away_team_name: str
    home_score: int | None
    away_score: int | None


@lru_cache(maxsize=32768)
def normalize_team_name(name: str) -> str:
    """Normalize a club name for robust cross-source matching."""
    ascii_name = unidecode(str(name)).lower().replace("&", " and ")
    cleaned = re.sub(r"[^a-z0-9\s]", " ", ascii_name)
    collapsed = re.sub(r"\s+", " ", cleaned).strip()
    return _KNOWN_TEAM_ALIASES.get(collapsed, collapsed)


@lru_cache(maxsize=65536)
def team_similarity(name_a: str, name_b: str) -> float:
    """Compute similarity in [0, 1] combining sequence match, tokens, and initials."""
    na = normalize_team_name(name_a)
    nb = normalize_team_name(name_b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0

    seq = SequenceMatcher(None, na, nb).ratio()
    toks_a = [t for t in na.split() if t not in _CLUB_STOPWORDS] or na.split()
    toks_b = [t for t in nb.split() if t not in _CLUB_STOPWORDS] or nb.split()
    set_a, set_b = set(toks_a), set(toks_b)
    jaccard = len(set_a & set_b) / max(len(set_a | set_b), 1)
    core_seq = SequenceMatcher(None, " ".join(toks_a), " ".join(toks_b)).ratio()

    generic_words = {
        "united",
        "city",
        "town",
        "rovers",
        "wanderers",
        "albion",
        "county",
        "union",
    }
    shared = (set_a & set_b) - generic_words
    containment = 0.0
    if (
        shared
        and (set_a <= set_b or set_b <= set_a)
        and max(len(t) for t in shared) >= 4
    ):
        containment = 0.85

    acronym_a = "".join(t[0] for t in toks_a)
    acronym_b = "".join(t[0] for t in toks_b)
    acronym_bonus = 0.0
    if (len(na) <= 4 and na == acronym_b) or (len(nb) <= 4 and nb == acronym_a):
        acronym_bonus = 0.75

    return max(seq, core_seq, 0.5 * seq + 0.5 * jaccard, containment, acronym_bonus)


def normalize_position_group(raw_pos: Any) -> str | None:
    """Normalize diverse provider position labels into G, D, M, or F."""
    if raw_pos is None or pd.isna(raw_pos):
        return None
    s = str(raw_pos).strip().lower()
    if not s or s in {"-", "sub", "nan", "none"}:
        return None
    if s in {"g", "gk"} or "goal" in s or "keeper" in s:
        return "G"
    if s in {"m", "mf", "cm", "dm", "am", "lm", "rm"} or "midfield" in s:
        return "M"
    if s in {"d", "df", "cb", "lb", "rb"} or "defen" in s or "back" in s:
        return "D"
    if (
        s in {"f", "fw", "cf", "st", "lw", "rw"}
        or "forw" in s
        or "strik" in s
        or "wing" in s
        or "attack" in s
    ):
        return "F"
    return None


def assign_season_from_csv_windows(
    csv_df: pd.DataFrame,
    source_df: pd.DataFrame,
    *,
    div_col: str = "div",
    date_col: str = "match_date",
) -> pd.Series:
    """Assign Football-Data season folder to external matches via per-(div, season) date windows."""
    windows: dict[str, list[tuple[str, pd.Timestamp, pd.Timestamp]]] = defaultdict(list)
    for (div_val, season_val), grp in csv_df.groupby(["Div", "season"], sort=True):
        windows[str(div_val)].append(
            (
                str(season_val),
                pd.Timestamp(grp["Date"].min()),
                pd.Timestamp(grp["Date"].max()),
            )
        )

    assigned: list[str | None] = []
    for div_val, dt_val in zip(source_df[div_col], source_df[date_col], strict=True):
        if pd.isna(dt_val):
            assigned.append(None)
            continue
        dt = pd.Timestamp(dt_val).normalize()
        div_wins = windows.get(str(div_val), [])
        best_season: str | None = None
        best_dist = 10**9
        for season_val, d_min, d_max in div_wins:
            lo = d_min.normalize() - pd.Timedelta(days=4)
            hi = d_max.normalize() + pd.Timedelta(days=4)
            if lo <= dt <= hi:
                mid = d_min.normalize() + (d_max.normalize() - d_min.normalize()) / 2
                dist = abs((dt - mid).days)
                if dist < best_dist:
                    best_dist = dist
                    best_season = season_val
        assigned.append(best_season)
    return pd.Series(assigned, index=source_df.index, dtype="string")


def safe_int(value: Any) -> int | None:
    """Convert value to int safely, handling dicts and NaNs."""
    if value is None or value == "":
        return None
    if isinstance(value, dict):
        value = value.get("value")
    try:
        if pd.isna(value):
            return None
        return int(float(value))
    except TypeError, ValueError:
        return None


def safe_float(value: Any) -> float | None:
    """Convert value to float safely."""
    if value is None or value == "":
        return None
    try:
        if pd.isna(value):
            return None
        return float(value)
    except TypeError, ValueError:
        return None


def _parse_clock_minute(clock_display: str | None) -> int | None:
    if not clock_display:
        return None
    nums = [int(n) for n in re.findall(r"(\d{1,3})", clock_display)]
    return sum(nums) if nums else None


def _extract_sub_minutes(
    player: dict[str, Any],
) -> tuple[bool, bool, int | None, int | None]:
    """Extract (subbed_in, subbed_out, sub_in_min, sub_out_min) across ESPN variants."""
    raw_in = player.get("subbedIn")
    raw_out = player.get("subbedOut")
    sub_in = bool(raw_in["didSub"]) if isinstance(raw_in, dict) else bool(raw_in)
    sub_out = bool(raw_out["didSub"]) if isinstance(raw_out, dict) else bool(raw_out)

    in_min: int | None = None
    out_min: int | None = None

    if isinstance(raw_in, dict) and sub_in:
        in_min = _parse_clock_minute(raw_in.get("clock", {}).get("displayValue"))
    if isinstance(raw_out, dict) and sub_out:
        out_min = _parse_clock_minute(raw_out.get("clock", {}).get("displayValue"))

    if (sub_in and in_min is None) or (sub_out and out_min is None):
        sub_plays = [e for e in player.get("plays", []) if e.get("substitution")]
        if sub_in and sub_plays and in_min is None:
            in_min = _parse_clock_minute(
                sub_plays[0].get("clock", {}).get("displayValue")
            )
        if sub_out and sub_plays and out_min is None:
            idx = 0 if not sub_in else 1
            if idx < len(sub_plays):
                out_min = _parse_clock_minute(
                    sub_plays[idx].get("clock", {}).get("displayValue")
                )

    return sub_in, sub_out, in_min, out_min


def parse_summary_record(
    event_id: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Parse one compacted ESPN summary JSON into match metadata and lineup rows."""
    comp = payload.get("competition", {})
    competitors = comp.get("competitors", [])
    if len(competitors) < 2:
        return None, []

    by_side: dict[str, dict[str, Any]] = {}
    for c in competitors:
        side = str(c.get("homeAway", "")).lower()
        if side in ("home", "away"):
            by_side[side] = c
    if "home" not in by_side or "away" not in by_side:
        by_side = {"home": competitors[0], "away": competitors[1]}

    home_c = by_side["home"]
    away_c = by_side["away"]
    home_team_obj = home_c.get("team", {})
    away_team_obj = away_c.get("team", {})

    rosters = payload.get("rosters", [])
    roster_by_side: dict[str, dict[str, Any]] = {}
    for idx, r in enumerate(rosters):
        side = str(r.get("homeAway", "")).lower()
        if side not in ("home", "away"):
            side = "home" if idx == 0 else "away"
        roster_by_side[side] = r

    lineup_rows: list[dict[str, Any]] = []
    counts = {
        "home_starters": 0,
        "away_starters": 0,
        "home_roster": 0,
        "away_roster": 0,
    }

    for side in ("home", "away"):
        r_obj = roster_by_side.get(side, {})
        players = r_obj.get("roster") or []
        team_obj = r_obj.get("team") or (
            home_team_obj if side == "home" else away_team_obj
        )
        espn_team_id = str(team_obj.get("id", ""))
        team_name = str(team_obj.get("displayName") or team_obj.get("name") or "")
        formation = r_obj.get("formation")

        counts[f"{side}_roster"] = len(players)
        for p in players:
            athlete = p.get("athlete", {})
            is_starter = bool(p.get("starter", False))
            if is_starter:
                counts[f"{side}_starters"] += 1
            sub_in, sub_out, sub_in_min, sub_out_min = _extract_sub_minutes(p)
            pos_obj = p.get("position") or {}
            stats_map = {
                s["name"]: safe_float(s.get("value"))
                for s in p.get("stats", [])
                if isinstance(s, dict) and "name" in s
            }
            row: dict[str, Any] = {
                "espn_event_id": event_id,
                "team_side": side,
                "espn_team_id": espn_team_id,
                "espn_team_name": team_name,
                "formation": formation,
                "espn_player_id": str(athlete.get("id", "")),
                "player_name": athlete.get("displayName"),
                "player_full_name": athlete.get("fullName"),
                "player_short_name": athlete.get("shortName"),
                "jersey": safe_int(p.get("jersey")),
                "position": pos_obj.get("name") or pos_obj.get("displayName"),
                "position_abbr": pos_obj.get("abbreviation"),
                "formation_place": safe_int(p.get("formationPlace")),
                "is_starter": is_starter,
                "active": bool(p.get("active", True)),
                "subbed_in": sub_in,
                "subbed_out": sub_out,
                "sub_in_min": sub_in_min,
                "sub_out_min": sub_out_min,
            }
            for stat_name in _PLAYER_STAT_FIELDS:
                row[f"stat_{stat_name}"] = stats_map.get(stat_name)
            lineup_rows.append(row)

    game_info = payload.get("gameInfo", {})
    venue = game_info.get("venue", {})
    status_name = comp.get("status", {}).get("type", {}).get("name")

    match_rec: dict[str, Any] = {
        "espn_event_id": event_id,
        "espn_date_utc": comp.get("date"),
        "espn_status": status_name,
        "espn_home_team_id": str(home_team_obj.get("id", "")),
        "espn_home_team": str(
            home_team_obj.get("displayName") or home_team_obj.get("name") or ""
        ),
        "espn_away_team_id": str(away_team_obj.get("id", "")),
        "espn_away_team": str(
            away_team_obj.get("displayName") or away_team_obj.get("name") or ""
        ),
        "espn_home_score": safe_int(home_c.get("score")),
        "espn_away_score": safe_int(away_c.get("score")),
        "home_formation": roster_by_side.get("home", {}).get("formation"),
        "away_formation": roster_by_side.get("away", {}).get("formation"),
        "venue": venue.get("fullName"),
        "attendance": safe_int(game_info.get("attendance")),
        "home_starter_count": counts["home_starters"],
        "away_starter_count": counts["away_starters"],
        "home_roster_count": counts["home_roster"],
        "away_roster_count": counts["away_roster"],
        "has_lineup": counts["home_roster"] > 0 and counts["away_roster"] > 0,
    }
    return match_rec, lineup_rows


def _to_csv_rows(df: pd.DataFrame) -> list[CsvMatchRow]:
    rows: list[CsvMatchRow] = []
    for rec in df[
        ["match_uid", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    ].to_dict("records"):
        rows.append(
            CsvMatchRow(
                match_uid=str(rec["match_uid"]),
                date=pd.Timestamp(rec["Date"]),
                home_team=str(rec["HomeTeam"]),
                away_team=str(rec["AwayTeam"]),
                fthg=safe_int(rec["FTHG"]),
                ftag=safe_int(rec["FTAG"]),
            )
        )
    return rows


def _to_source_rows(df: pd.DataFrame) -> list[SourceMatchRow]:
    cols = [
        "source_id",
        "match_date",
        "home_team_id",
        "home_team_name",
        "away_team_id",
        "away_team_name",
        "home_score",
        "away_score",
    ]
    rows: list[SourceMatchRow] = []
    for rec in df[cols].to_dict("records"):
        raw_dt = rec["match_date"]
        rows.append(
            SourceMatchRow(
                source_id=str(rec["source_id"]),
                match_date=None if pd.isna(raw_dt) else pd.Timestamp(raw_dt),
                home_team_id=str(rec["home_team_id"]),
                home_team_name=str(rec["home_team_name"]),
                away_team_id=str(rec["away_team_id"]),
                away_team_name=str(rec["away_team_name"]),
                home_score=safe_int(rec["home_score"]),
                away_score=safe_int(rec["away_score"]),
            )
        )
    return rows


def _resolve_season_team_mapping(
    csv_rows: list[CsvMatchRow],
    source_rows: list[SourceMatchRow],
    team_alias_map: dict[str, str] | None = None,
) -> tuple[dict[str, str], pd.DataFrame]:
    """Solve 1-to-1 club mapping between CSV names and source team IDs for one (div, season)."""
    csv_teams = sorted(
        {r.home_team for r in csv_rows if r.home_team}
        | {r.away_team for r in csv_rows if r.away_team}
    )
    src_team_names: dict[str, str] = {}
    for sr in source_rows:
        if sr.home_team_id:
            src_team_names[sr.home_team_id] = sr.home_team_name
        if sr.away_team_id:
            src_team_names[sr.away_team_id] = sr.away_team_name
    src_ids = sorted(src_team_names.keys())

    if not csv_teams or not src_ids:
        return {}, pd.DataFrame()

    votes: dict[tuple[str, str], float] = defaultdict(float)
    src_by_score: dict[tuple[int, int], list[SourceMatchRow]] = defaultdict(list)
    for sr in source_rows:
        if (
            sr.home_score is not None
            and sr.away_score is not None
            and sr.match_date is not None
        ):
            src_by_score[(sr.home_score, sr.away_score)].append(sr)

    for cr in csv_rows:
        if cr.fthg is None or cr.ftag is None or pd.isna(cr.date):
            continue
        c_date = cr.date.normalize()
        for sr in src_by_score.get((cr.fthg, cr.ftag), []):
            if sr.match_date is None:
                continue
            day_diff = abs((c_date - sr.match_date.normalize()).days)
            if day_diff <= 2:
                w = 1.0 if day_diff == 0 else 0.7
                h_sim = team_similarity(cr.home_team, sr.home_team_name)
                a_sim = team_similarity(cr.away_team, sr.away_team_name)
                votes[(cr.home_team, sr.home_team_id)] += w * (1.0 + 2.0 * h_sim)
                votes[(cr.away_team, sr.away_team_id)] += w * (1.0 + 2.0 * a_sim)

    n_csv = len(csv_teams)
    n_src = len(src_ids)
    score_mat = np.zeros((n_csv, n_src), dtype=np.float64)
    for i, c_team in enumerate(csv_teams):
        for j, s_id in enumerate(src_ids):
            sim = team_similarity(c_team, src_team_names[s_id])
            alias_bonus = 0.0
            if team_alias_map and team_alias_map.get(s_id) == c_team:
                alias_bonus = 4.0
            vote_score = votes.get((c_team, s_id), 0.0)
            score_mat[i, j] = vote_score + 5.0 * sim + alias_bonus

    row_ind, col_ind = linear_sum_assignment(-score_mat)
    mapping: dict[str, str] = {}
    audit_rows: list[dict[str, Any]] = []
    for r_idx, c_idx in zip(row_ind, col_ind, strict=True):
        c_team = csv_teams[int(r_idx)]
        s_id = src_ids[int(c_idx)]
        s_name = src_team_names[s_id]
        sim = team_similarity(c_team, s_name)
        v = votes.get((c_team, s_id), 0.0)
        alias_hit = bool(team_alias_map and team_alias_map.get(s_id) == c_team)
        if v >= 1.5 or sim >= 0.55 or alias_hit:
            mapping[c_team] = s_id
            audit_rows.append(
                {
                    "csv_team": c_team,
                    "source_team_id": s_id,
                    "source_team_name": s_name,
                    "cooccurrence_score": round(float(v), 2),
                    "name_similarity": round(float(sim), 3),
                }
            )

    return mapping, pd.DataFrame(audit_rows)


def link_csv_to_source(
    csv_df: pd.DataFrame,
    source_df: pd.DataFrame,
    *,
    source_name: str,
    team_alias_map: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Link Football-Data CSV matches 1-to-1 against any normalized external source table."""
    link_rows: list[dict[str, Any]] = []
    audit_frames: list[pd.DataFrame] = []

    if source_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    src_grouped = {
        (str(s), str(d)): grp.drop_duplicates(subset=["source_id"]).copy()
        for (s, d), grp in source_df.dropna(subset=["season", "div"]).groupby(
            ["season", "div"], sort=False
        )
    }

    for (season_val, div_val), csv_sub in csv_df.groupby(["season", "Div"], sort=True):
        season = str(season_val)
        div = str(div_val)
        src_sub = src_grouped.get((season, div))
        if src_sub is None or src_sub.empty:
            continue

        csv_rows = _to_csv_rows(csv_sub)
        src_rows = _to_source_rows(src_sub)
        team_map, audit_df = _resolve_season_team_mapping(
            csv_rows, src_rows, team_alias_map=team_alias_map
        )
        if not audit_df.empty:
            audit_df["source"] = source_name
            audit_df["season"] = season
            audit_df["div"] = div
            audit_frames.append(audit_df)

        used_ids: set[str] = set()
        src_by_pair: dict[tuple[str, str], list[SourceMatchRow]] = defaultdict(list)
        src_by_date_score: dict[tuple[str, int, int], list[SourceMatchRow]] = (
            defaultdict(list)
        )
        for sr in src_rows:
            src_by_pair[(sr.home_team_id, sr.away_team_id)].append(sr)
            if (
                sr.home_score is not None
                and sr.away_score is not None
                and sr.match_date is not None
            ):
                d_str = sr.match_date.strftime("%Y%m%d")
                src_by_date_score[(d_str, sr.home_score, sr.away_score)].append(sr)

        for cr in csv_rows:
            h_id = team_map.get(cr.home_team)
            a_id = team_map.get(cr.away_team)
            c_date = cr.date.normalize()
            best_sr: SourceMatchRow | None = None
            method = ""

            if h_id and a_id:
                candidates = [
                    sr
                    for sr in src_by_pair.get((h_id, a_id), [])
                    if sr.source_id not in used_ids and sr.match_date is not None
                ]
                scored: list[tuple[tuple[int, int], str, SourceMatchRow]] = []
                for sr in candidates:
                    if sr.match_date is None:
                        continue
                    day_diff = abs((c_date - sr.match_date.normalize()).days)
                    score_eq = (
                        cr.fthg is not None
                        and cr.ftag is not None
                        and sr.home_score is not None
                        and sr.away_score is not None
                        and sr.home_score == cr.fthg
                        and sr.away_score == cr.ftag
                    )
                    if day_diff <= 3 and score_eq:
                        scored.append(((0, day_diff), "mapped_team_date_score", sr))
                    elif day_diff <= 21 and score_eq:
                        scored.append(
                            ((1, day_diff), "mapped_team_rescheduled_score", sr)
                        )
                    elif day_diff <= 2 and (cr.fthg is None or sr.home_score is None):
                        scored.append(((2, day_diff), "mapped_team_date_no_score", sr))
                    elif day_diff <= 1:
                        scored.append(((3, day_diff), "mapped_team_date_only", sr))

                if scored:
                    scored.sort(key=lambda x: x[0])
                    _, method, best_sr = scored[0]

            if best_sr is None and cr.fthg is not None and cr.ftag is not None:
                d_str = c_date.strftime("%Y%m%d")
                fallback_cands = [
                    sr
                    for sr in src_by_date_score.get((d_str, cr.fthg, cr.ftag), [])
                    if sr.source_id not in used_ids
                ]
                best_sim = 0.0
                for sr in fallback_cands:
                    sim = 0.5 * (
                        team_similarity(cr.home_team, sr.home_team_name)
                        + team_similarity(cr.away_team, sr.away_team_name)
                    )
                    if sim >= 0.70 and sim > best_sim:
                        best_sim = sim
                        best_sr = sr
                        method = "fallback_date_score_fuzzy"

            if best_sr is not None and best_sr.match_date is not None:
                used_ids.add(best_sr.source_id)
                day_diff_signed = int((best_sr.match_date.normalize() - c_date).days)
                link_rows.append(
                    {
                        "match_uid": cr.match_uid,
                        "source_id": best_sr.source_id,
                        "source_home_team_id": best_sr.home_team_id,
                        "source_away_team_id": best_sr.away_team_id,
                        "source_home_team": best_sr.home_team_name,
                        "source_away_team": best_sr.away_team_name,
                        "link_method": method,
                        "date_diff_days": day_diff_signed,
                    }
                )

    links_df = pd.DataFrame(link_rows)
    audit_all = (
        pd.concat(audit_frames, ignore_index=True) if audit_frames else pd.DataFrame()
    )
    return links_df, audit_all
