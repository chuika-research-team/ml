"""Cross-source player bridging, leakage-free pre-match ratings, and Parquet builder."""

from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from unidecode import unidecode

from ml.espn_config import LEAGUE_SPECS
from ml.external_sources import EspnCacheBundle, HfDatasetBundle, TmDatasetBundle
from ml.matcher import link_csv_to_source, normalize_position_group, safe_int


@lru_cache(maxsize=65536)
def _norm_player_name(name: str) -> str:
    return " ".join(unidecode(name).lower().replace(".", " ").split())


@lru_cache(maxsize=500000)
def _sim_norm_names(na: str, nb: str) -> float:
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ta = na.split()
    tb = nb.split()
    last_eq = ta[-1] == tb[-1]
    first_init = (len(ta[0]) == 1 and tb[0].startswith(ta[0])) or (
        len(tb[0]) == 1 and ta[0].startswith(tb[0])
    )
    if last_eq and first_init:
        return 0.92
    if last_eq:
        return max(0.70, SequenceMatcher(None, na, nb).ratio())
    return SequenceMatcher(None, na, nb).ratio()


def _player_name_similarity(a: str, b: str) -> float:
    return _sim_norm_names(_norm_player_name(a), _norm_player_name(b))


def build_hf_tm_player_bridge(
    matches_df: pd.DataFrame,
    hf_fp: pd.DataFrame,
    tm_gl: pd.DataFrame,
) -> dict[int, int]:
    """Map hf_player_id -> tm_player_id using overlapping matched matches."""
    both = matches_df.dropna(subset=["hf_fixture_id", "tm_game_id"])[
        [
            "match_uid",
            "hf_fixture_id",
            "tm_game_id",
            "hf_home_team_id",
            "hf_away_team_id",
            "tm_home_club_id",
            "tm_away_club_id",
        ]
    ]
    if both.empty or hf_fp.empty or tm_gl.empty:
        return {}

    hf_sub = hf_fp[hf_fp["fixture_id"].isin(set(both["hf_fixture_id"].astype(int)))][
        ["fixture_id", "team_id", "player_id", "player_name", "number", "is_starter"]
    ].copy()
    hf_sub["norm_name"] = [
        "" if pd.isna(v) else _norm_player_name(str(v)) for v in hf_sub["player_name"]
    ]
    hf_sub["num_int"] = [safe_int(v) for v in hf_sub["number"]]

    tm_sub = tm_gl[tm_gl["game_id"].isin(set(both["tm_game_id"].astype(int)))][
        ["game_id", "club_id", "player_id", "player_name", "number", "type"]
    ].copy()
    tm_sub["norm_name"] = [
        "" if pd.isna(v) else _norm_player_name(str(v)) for v in tm_sub["player_name"]
    ]
    tm_sub["num_int"] = [safe_int(v) for v in tm_sub["number"]]
    tm_sub["is_st"] = tm_sub["type"] == "starting_lineup"

    hf_by_fix_team: dict[tuple[int, str], list[tuple[int, str, int | None, bool]]] = (
        defaultdict(list)
    )
    for fid_v, tid_v, pid_v, nn_v, num_v, st_v in zip(
        hf_sub["fixture_id"],
        hf_sub["team_id"],
        hf_sub["player_id"],
        hf_sub["norm_name"],
        hf_sub["num_int"],
        hf_sub["is_starter"],
        strict=True,
    ):
        hf_by_fix_team[(int(fid_v), str(tid_v))].append(
            (int(pid_v), str(nn_v), num_v, bool(st_v))
        )

    tm_by_game_club: dict[tuple[int, str], list[tuple[int, str, int | None, bool]]] = (
        defaultdict(list)
    )
    for gid_v, cid_v, pid_v, nn_v, num_v, st_v in zip(
        tm_sub["game_id"],
        tm_sub["club_id"],
        tm_sub["player_id"],
        tm_sub["norm_name"],
        tm_sub["num_int"],
        tm_sub["is_st"],
        strict=True,
    ):
        tm_by_game_club[(int(gid_v), str(cid_v))].append(
            (int(pid_v), str(nn_v), num_v, bool(st_v))
        )

    pair_votes: dict[tuple[int, int], float] = defaultdict(float)

    for idx_m, m in enumerate(both.to_dict("records"), start=1):
        fid = int(m["hf_fixture_id"])
        gid = int(m["tm_game_id"])
        sides = [
            (str(m["hf_home_team_id"]), str(m["tm_home_club_id"])),
            (str(m["hf_away_team_id"]), str(m["tm_away_club_id"])),
        ]
        for hf_tid, tm_cid in sides:
            hf_list = hf_by_fix_team.get((fid, hf_tid), [])
            tm_list = tm_by_game_club.get((gid, tm_cid), [])
            if not hf_list or not tm_list:
                continue

            # Fast path 1: unique exact normalized name match inside team sheet
            tm_by_nn: dict[str, list[int]] = defaultdict(list)
            for j, (_tpid, t_nn, _t_num, _t_st) in enumerate(tm_list):
                if t_nn:
                    tm_by_nn[t_nn].append(j)
            hf_by_nn: dict[str, list[int]] = defaultdict(list)
            for i, (_hpid, h_nn, _h_num, _h_st) in enumerate(hf_list):
                if h_nn:
                    hf_by_nn[h_nn].append(i)

            used_hf: set[int] = set()
            used_tm: set[int] = set()
            for nn, h_idxs in hf_by_nn.items():
                t_idxs = tm_by_nn.get(nn)
                if t_idxs and len(h_idxs) == 1 and len(t_idxs) == 1:
                    hi, ti = h_idxs[0], t_idxs[0]
                    hpid, _, h_num, _ = hf_list[hi]
                    tpid, _, t_num, _ = tm_list[ti]
                    same_num = h_num is not None and h_num == t_num
                    pair_votes[(hpid, tpid)] += 1.0 + (0.5 if same_num else 0.0)
                    used_hf.add(hi)
                    used_tm.add(ti)

            rem_hf = [p for i, p in enumerate(hf_list) if i not in used_hf]
            rem_tm = [p for j, p in enumerate(tm_list) if j not in used_tm]
            if not rem_hf or not rem_tm:
                continue

            mat = np.zeros((len(rem_hf), len(rem_tm)), dtype=np.float64)
            for i, (_hpid, h_nn, h_num, h_st) in enumerate(rem_hf):
                for j, (_tpid, t_nn, t_num, t_st) in enumerate(rem_tm):
                    sim = (
                        1.0 if (h_nn and h_nn == t_nn) else _sim_norm_names(h_nn, t_nn)
                    )
                    num_bonus = 0.6 if (h_num is not None and h_num == t_num) else 0.0
                    st_bonus = 0.25 if h_st == t_st else 0.0
                    mat[i, j] = 2.0 * sim + num_bonus + st_bonus

            r_ind, c_ind = linear_sum_assignment(-mat)
            for r_i, c_i in zip(r_ind, c_ind, strict=True):
                hpid, h_nn, h_num, _ = rem_hf[int(r_i)]
                tpid, t_nn, t_num, _ = rem_tm[int(c_i)]
                sim = 1.0 if (h_nn and h_nn == t_nn) else _sim_norm_names(h_nn, t_nn)
                same_num = h_num is not None and h_num == t_num
                if sim >= 0.72 or (same_num and sim >= 0.45):
                    pair_votes[(hpid, tpid)] += sim + (0.5 if same_num else 0.0)

        if idx_m % 10000 == 0:
            print(f"  player bridge scanned {idx_m}/{len(both)} matches...", flush=True)

    if not pair_votes:
        return {}

    # Keep strongest 1-to-1 bridge per hf_player_id and tm_player_id
    best_tm_for_hf: dict[int, tuple[float, int]] = {}
    for (hf_pid, tm_pid), score in pair_votes.items():
        cur = best_tm_for_hf.get(hf_pid)
        if cur is None or score > cur[0]:
            best_tm_for_hf[hf_pid] = (score, tm_pid)

    best_hf_for_tm: dict[int, tuple[float, int]] = {}
    for hf_pid, (score, tm_pid) in best_tm_for_hf.items():
        cur = best_hf_for_tm.get(tm_pid)
        if cur is None or score > cur[0]:
            best_hf_for_tm[tm_pid] = (score, hf_pid)

    return {hf_pid: tm_pid for tm_pid, (_, hf_pid) in best_hf_for_tm.items()}


def compute_prematch_rolling_features(lineups_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly pre-match rolling ratings and minutes per canonical player."""
    if lineups_df.empty:
        return lineups_df

    df = lineups_df.sort_values(
        ["canonical_player_id", "date", "match_uid"]
    ).reset_index(drop=True)

    rated_counts = np.zeros(len(df), dtype=np.int64)
    ewm_vals = np.full(len(df), np.nan, dtype=np.float64)
    avg5_vals = np.full(len(df), np.nan, dtype=np.float64)
    avg10_vals = np.full(len(df), np.nan, dtype=np.float64)
    min5_vals = np.full(len(df), np.nan, dtype=np.float64)

    pids = df["canonical_player_id"].to_numpy()
    ratings = pd.to_numeric(df["post_rating"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    minutes = pd.to_numeric(df["post_minutes"], errors="coerce").to_numpy(
        dtype=np.float64
    )

    # Single O(N) pass per player slice: exact, zero off-by-one or forward-fill leakage
    alpha = 2.0 / (8.0 + 1.0)
    n = len(df)
    idx = 0
    while idx < n:
        cur_pid = pids[idx]
        end = idx + 1
        while end < n and pids[end] == cur_pid:
            end += 1

        recent_ratings: list[float] = []
        recent_minutes: list[float] = []
        ewm_acc: float | None = None

        for pos in range(idx, end):
            rated_counts[pos] = len(recent_ratings)
            if recent_ratings:
                ewm_vals[pos] = ewm_acc if ewm_acc is not None else np.nan
                avg5_vals[pos] = float(np.mean(recent_ratings[-5:]))
                avg10_vals[pos] = float(np.mean(recent_ratings[-10:]))
            if recent_minutes:
                min5_vals[pos] = float(np.mean(recent_minutes[-5:]))

            r_val = ratings[pos]
            if not np.isnan(r_val):
                recent_ratings.append(float(r_val))
                ewm_acc = (
                    float(r_val)
                    if ewm_acc is None
                    else (alpha * float(r_val) + (1.0 - alpha) * ewm_acc)
                )

            m_val = minutes[pos]
            if not np.isnan(m_val):
                recent_minutes.append(float(m_val))

        idx = end

    df["prematch_rated_matches"] = rated_counts
    df["prematch_rating_ewm"] = np.round(ewm_vals, 3)
    df["prematch_rating_avg5"] = np.round(avg5_vals, 3)
    df["prematch_rating_avg10"] = np.round(avg10_vals, 3)
    df["prematch_minutes_avg5"] = np.round(min5_vals, 1)
    return df


def _attach_tm_valuations_and_bio(
    lineups_df: pd.DataFrame,
    tm_bundle: TmDatasetBundle | None,
) -> pd.DataFrame:
    if lineups_df.empty or tm_bundle is None:
        lineups_df["tm_market_value_eur"] = pd.Series(
            pd.NA, index=lineups_df.index, dtype="Int64"
        )
        lineups_df["player_age_years"] = np.nan
        lineups_df["player_foot"] = pd.Series(
            pd.NA, index=lineups_df.index, dtype="string"
        )
        lineups_df["player_height_cm"] = pd.Series(
            pd.NA, index=lineups_df.index, dtype="Int64"
        )
        lineups_df["player_sub_position"] = pd.Series(
            pd.NA, index=lineups_df.index, dtype="string"
        )
        return lineups_df

    df = lineups_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Attach bio attributes from Transfermarkt players
    pl = tm_bundle.players.rename(
        columns={
            "player_id": "tm_player_id",
            "foot": "player_foot",
            "height_in_cm": "player_height_cm",
            "sub_position": "player_sub_position",
        }
    )[
        [
            "tm_player_id",
            "date_of_birth",
            "player_foot",
            "player_height_cm",
            "player_sub_position",
        ]
    ].copy()
    pl["date_of_birth"] = pd.to_datetime(pl["date_of_birth"], errors="coerce")
    df = df.merge(pl, on="tm_player_id", how="left")
    df["player_age_years"] = (
        (df["date"] - df["date_of_birth"]).dt.days / 365.25
    ).round(2)
    df = df.drop(columns=["date_of_birth"])
    df["player_height_cm"] = pd.to_numeric(
        df["player_height_cm"], errors="coerce"
    ).astype("Int64")
    df["player_foot"] = df["player_foot"].astype("string")
    df["player_sub_position"] = df["player_sub_position"].astype("string")

    # Attach historical valuation strictly on or before match date
    has_tm = df["tm_player_id"].notna()
    left_tm = df[has_tm].copy()
    left_no_tm = df[~has_tm].copy()
    left_no_tm["tm_market_value_eur"] = pd.Series(
        pd.NA, index=left_no_tm.index, dtype="Int64"
    )

    if not left_tm.empty and not tm_bundle.player_valuations.empty:
        left_tm["tm_player_id"] = left_tm["tm_player_id"].astype("int64")
        left_tm = left_tm.sort_values(["date", "tm_player_id"]).reset_index(drop=True)
        vals = tm_bundle.player_valuations.rename(
            columns={"player_id": "tm_player_id"}
        )[["tm_player_id", "date", "market_value_in_eur"]].sort_values(
            ["date", "tm_player_id"]
        )

        merged_tm = pd.merge_asof(
            left_tm,
            vals,
            on="date",
            by="tm_player_id",
            direction="backward",
            allow_exact_matches=True,
        )
        merged_tm["tm_market_value_eur"] = pd.to_numeric(
            merged_tm["market_value_in_eur"], errors="coerce"
        ).astype("Int64")
        merged_tm = merged_tm.drop(columns=["market_value_in_eur"])
        out = pd.concat([merged_tm, left_no_tm], ignore_index=True)
    else:
        left_tm["tm_market_value_eur"] = pd.Series(
            pd.NA, index=left_tm.index, dtype="Int64"
        )
        out = pd.concat([left_tm, left_no_tm], ignore_index=True)

    return out.sort_values(
        ["date", "match_uid", "team_side", "is_starter"],
        ascending=[True, True, True, False],
    ).reset_index(drop=True)


def _build_hf_lineups(
    matched_hf: pd.DataFrame,
    hf_bundle: HfDatasetBundle,
    player_bridge: dict[int, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract normalized HF lineup rows and match-level formation/coach metadata."""
    target_fix = set(matched_hf["hf_fixture_id"].astype(int).tolist())
    fp = hf_bundle.fixture_players[
        hf_bundle.fixture_players["fixture_id"].isin(target_fix)
    ].copy()
    if fp.empty:
        return pd.DataFrame(), pd.DataFrame()

    fps_cols = [
        "fixture_player_id",
        "goals_total",
        "goals_assists",
        "shots_total",
        "shots_on",
        "passes_total",
        "passes_key",
        "passes_accuracy",
        "tackles_total",
        "tackles_interceptions",
        "duels_total",
        "duels_won",
        "dribbles_attempts",
        "dribbles_success",
        "fouls_committed",
        "fouls_drawn",
        "cards_yellow",
        "cards_red",
        "goals_saves",
        "goals_conceded",
    ]
    fps = hf_bundle.fixture_player_stats[
        hf_bundle.fixture_player_stats["fixture_id"].isin(target_fix)
    ][fps_cols].drop_duplicates(subset=["fixture_player_id"])

    fp = fp.merge(fps, left_on="id", right_on="fixture_player_id", how="left")

    fl = hf_bundle.fixture_lineups[
        hf_bundle.fixture_lineups["fixture_id"].isin(target_fix)
    ].drop_duplicates(subset=["fixture_id", "team_id"])

    meta = matched_hf[
        [
            "match_uid",
            "season",
            "Div",
            "Date",
            "hf_fixture_id",
            "hf_home_team_id",
            "hf_away_team_id",
            "hf_home_team",
            "hf_away_team",
        ]
    ].rename(columns={"Div": "div", "Date": "date"})
    meta["hf_fixture_id"] = meta["hf_fixture_id"].astype(int)

    fp["team_id_str"] = fp["team_id"].astype(str)
    merged = fp.merge(meta, left_on="fixture_id", right_on="hf_fixture_id", how="inner")

    merged["team_side"] = np.where(
        merged["team_id_str"] == merged["hf_home_team_id"].astype(str),
        "home",
        np.where(
            merged["team_id_str"] == merged["hf_away_team_id"].astype(str),
            "away",
            "unknown",
        ),
    )
    merged = merged[merged["team_side"] != "unknown"].copy()
    merged["team_name"] = np.where(
        merged["team_side"] == "home", merged["hf_home_team"], merged["hf_away_team"]
    )

    fl_small = fl[["fixture_id", "team_id", "formation", "coach_name"]].copy()
    fl_small["team_id_str"] = fl_small["team_id"].astype(str)
    merged = merged.merge(
        fl_small[["fixture_id", "team_id_str", "formation", "coach_name"]],
        on=["fixture_id", "team_id_str"],
        how="left",
    )

    hf_pids = merged["player_id"].astype("int64")
    tm_pids = hf_pids.map(player_bridge)

    lineups = pd.DataFrame(
        {
            "match_uid": merged["match_uid"].astype("string"),
            "season": merged["season"].astype("string"),
            "div": merged["div"].astype("string"),
            "date": pd.to_datetime(merged["date"]),
            "lineup_source": pd.Series(
                "hf_apifootball", index=merged.index, dtype="string"
            ),
            "team_side": merged["team_side"].astype("string"),
            "team_name": merged["team_name"].astype("string"),
            "hf_fixture_id": merged["fixture_id"].astype("Int64"),
            "hf_team_id": merged["team_id_str"].astype("string"),
            "hf_player_id": hf_pids.astype("Int64"),
            "tm_game_id": pd.Series(pd.NA, index=merged.index, dtype="Int64"),
            "tm_club_id": pd.Series(pd.NA, index=merged.index, dtype="string"),
            "tm_player_id": tm_pids.astype("Int64"),
            "espn_event_id": pd.Series(pd.NA, index=merged.index, dtype="string"),
            "espn_player_id": pd.Series(pd.NA, index=merged.index, dtype="string"),
            "player_name": merged["player_name"].astype("string"),
            "is_starter": merged["is_starter"].astype(bool),
            "position_raw": merged["position"].astype("string"),
            "position_group": merged["position"]
            .map(normalize_position_group)
            .astype("string"),
            "jersey_number": pd.to_numeric(merged["number"], errors="coerce").astype(
                "Int64"
            ),
            "is_captain": merged["captain"].fillna(False).astype(bool),
            "formation": merged["formation"].astype("string"),
            "post_minutes": pd.to_numeric(merged["minutes"], errors="coerce"),
            "post_rating": pd.to_numeric(merged["rating"], errors="coerce"),
            "post_goals": pd.to_numeric(merged["goals_total"], errors="coerce"),
            "post_assists": pd.to_numeric(merged["goals_assists"], errors="coerce"),
            "post_shots_total": pd.to_numeric(merged["shots_total"], errors="coerce"),
            "post_shots_on": pd.to_numeric(merged["shots_on"], errors="coerce"),
            "post_passes_total": pd.to_numeric(merged["passes_total"], errors="coerce"),
            "post_passes_key": pd.to_numeric(merged["passes_key"], errors="coerce"),
            "post_passes_accuracy": pd.to_numeric(
                merged["passes_accuracy"], errors="coerce"
            ),
            "post_tackles_total": pd.to_numeric(
                merged["tackles_total"], errors="coerce"
            ),
            "post_interceptions": pd.to_numeric(
                merged["tackles_interceptions"], errors="coerce"
            ),
            "post_duels_total": pd.to_numeric(merged["duels_total"], errors="coerce"),
            "post_duels_won": pd.to_numeric(merged["duels_won"], errors="coerce"),
            "post_dribbles_attempts": pd.to_numeric(
                merged["dribbles_attempts"], errors="coerce"
            ),
            "post_dribbles_success": pd.to_numeric(
                merged["dribbles_success"], errors="coerce"
            ),
            "post_fouls_committed": pd.to_numeric(
                merged["fouls_committed"], errors="coerce"
            ),
            "post_fouls_drawn": pd.to_numeric(merged["fouls_drawn"], errors="coerce"),
            "post_yellow_cards": pd.to_numeric(merged["cards_yellow"], errors="coerce"),
            "post_red_cards": pd.to_numeric(merged["cards_red"], errors="coerce"),
            "post_saves": pd.to_numeric(merged["goals_saves"], errors="coerce"),
            "post_goals_conceded": pd.to_numeric(
                merged["goals_conceded"], errors="coerce"
            ),
        }
    )

    # Match-level formation & coach metadata
    home_fl = (
        merged[merged["team_side"] == "home"]
        .drop_duplicates("match_uid")[["match_uid", "formation", "coach_name"]]
        .rename(columns={"formation": "home_formation", "coach_name": "home_coach"})
    )
    away_fl = (
        merged[merged["team_side"] == "away"]
        .drop_duplicates("match_uid")[["match_uid", "formation", "coach_name"]]
        .rename(columns={"formation": "away_formation", "coach_name": "away_coach"})
    )
    fl_meta = (
        meta[["match_uid"]]
        .merge(home_fl, on="match_uid", how="left")
        .merge(away_fl, on="match_uid", how="left")
    )
    return lineups, fl_meta


def _build_tm_lineups(
    matched_tm: pd.DataFrame,
    tm_bundle: TmDatasetBundle,
) -> pd.DataFrame:
    """Extract normalized Transfermarkt lineup rows for matches without HF lineups."""
    if matched_tm.empty:
        return pd.DataFrame()

    target_games = set(matched_tm["tm_game_id"].astype(int).tolist())
    gl = tm_bundle.game_lineups[
        tm_bundle.game_lineups["game_id"].isin(target_games)
    ].copy()
    if gl.empty:
        return pd.DataFrame()

    app = tm_bundle.appearances[
        tm_bundle.appearances["game_id"].isin(target_games)
    ].drop_duplicates(subset=["game_id", "player_id"])
    gl = gl.merge(
        app[
            [
                "game_id",
                "player_id",
                "goals",
                "assists",
                "yellow_cards",
                "red_cards",
                "minutes_played",
            ]
        ],
        on=["game_id", "player_id"],
        how="left",
    )

    meta = matched_tm[
        [
            "match_uid",
            "season",
            "Div",
            "Date",
            "tm_game_id",
            "tm_home_club_id",
            "tm_away_club_id",
            "tm_home_team",
            "tm_away_team",
        ]
    ].rename(columns={"Div": "div", "Date": "date"})
    meta["tm_game_id"] = meta["tm_game_id"].astype(int)

    gl["club_id_str"] = gl["club_id"].fillna(-1).astype(int).astype(str)
    merged = gl.merge(meta, left_on="game_id", right_on="tm_game_id", how="inner")
    merged["team_side"] = np.where(
        merged["club_id_str"] == merged["tm_home_club_id"].astype(str),
        "home",
        np.where(
            merged["club_id_str"] == merged["tm_away_club_id"].astype(str),
            "away",
            "unknown",
        ),
    )
    merged = merged[merged["team_side"] != "unknown"].copy()
    merged["team_name"] = np.where(
        merged["team_side"] == "home", merged["tm_home_team"], merged["tm_away_team"]
    )

    empty_float = pd.Series(np.nan, index=merged.index, dtype="float64")
    return pd.DataFrame(
        {
            "match_uid": merged["match_uid"].astype("string"),
            "season": merged["season"].astype("string"),
            "div": merged["div"].astype("string"),
            "date": pd.to_datetime(merged["date"]),
            "lineup_source": pd.Series(
                "transfermarkt", index=merged.index, dtype="string"
            ),
            "team_side": merged["team_side"].astype("string"),
            "team_name": merged["team_name"].astype("string"),
            "hf_fixture_id": pd.Series(pd.NA, index=merged.index, dtype="Int64"),
            "hf_team_id": pd.Series(pd.NA, index=merged.index, dtype="string"),
            "hf_player_id": pd.Series(pd.NA, index=merged.index, dtype="Int64"),
            "tm_game_id": merged["game_id"].astype("Int64"),
            "tm_club_id": merged["club_id_str"].astype("string"),
            "tm_player_id": merged["player_id"].astype("Int64"),
            "espn_event_id": pd.Series(pd.NA, index=merged.index, dtype="string"),
            "espn_player_id": pd.Series(pd.NA, index=merged.index, dtype="string"),
            "player_name": merged["player_name"].astype("string"),
            "is_starter": (merged["type"] == "starting_lineup").astype(bool),
            "position_raw": merged["position"].astype("string"),
            "position_group": merged["position"]
            .map(normalize_position_group)
            .astype("string"),
            "jersey_number": pd.to_numeric(merged["number"], errors="coerce").astype(
                "Int64"
            ),
            "is_captain": (merged["team_captain"].fillna(0).astype(int) == 1).astype(
                bool
            ),
            "formation": pd.Series(pd.NA, index=merged.index, dtype="string"),
            "post_minutes": pd.to_numeric(merged["minutes_played"], errors="coerce"),
            "post_rating": empty_float,
            "post_goals": pd.to_numeric(merged["goals"], errors="coerce"),
            "post_assists": pd.to_numeric(merged["assists"], errors="coerce"),
            "post_shots_total": empty_float,
            "post_shots_on": empty_float,
            "post_passes_total": empty_float,
            "post_passes_key": empty_float,
            "post_passes_accuracy": empty_float,
            "post_tackles_total": empty_float,
            "post_interceptions": empty_float,
            "post_duels_total": empty_float,
            "post_duels_won": empty_float,
            "post_dribbles_attempts": empty_float,
            "post_dribbles_success": empty_float,
            "post_fouls_committed": empty_float,
            "post_fouls_drawn": empty_float,
            "post_yellow_cards": pd.to_numeric(merged["yellow_cards"], errors="coerce"),
            "post_red_cards": pd.to_numeric(merged["red_cards"], errors="coerce"),
            "post_saves": empty_float,
            "post_goals_conceded": empty_float,
        }
    )


def _build_espn_lineups(
    matched_espn: pd.DataFrame,
    espn_bundle: EspnCacheBundle,
) -> pd.DataFrame:
    """Extract normalized ESPN lineup rows for remaining matches not covered by HF/TM."""
    if matched_espn.empty or espn_bundle.lineups.empty:
        return pd.DataFrame()

    target_events = set(matched_espn["espn_event_id"].astype(str).tolist())
    el = espn_bundle.lineups[
        espn_bundle.lineups["espn_event_id"].isin(target_events)
    ].copy()
    if el.empty:
        return pd.DataFrame()

    meta = matched_espn[["match_uid", "season", "Div", "Date", "espn_event_id"]].rename(
        columns={"Div": "div", "Date": "date"}
    )
    merged = el.merge(meta, on="espn_event_id", how="inner")
    empty_float = pd.Series(np.nan, index=merged.index, dtype="float64")

    return pd.DataFrame(
        {
            "match_uid": merged["match_uid"].astype("string"),
            "season": merged["season"].astype("string"),
            "div": merged["div"].astype("string"),
            "date": pd.to_datetime(merged["date"]),
            "lineup_source": pd.Series(
                "espn_cache", index=merged.index, dtype="string"
            ),
            "team_side": merged["team_side"].astype("string"),
            "team_name": merged["espn_team_name"].astype("string"),
            "hf_fixture_id": pd.Series(pd.NA, index=merged.index, dtype="Int64"),
            "hf_team_id": pd.Series(pd.NA, index=merged.index, dtype="string"),
            "hf_player_id": pd.Series(pd.NA, index=merged.index, dtype="Int64"),
            "tm_game_id": pd.Series(pd.NA, index=merged.index, dtype="Int64"),
            "tm_club_id": pd.Series(pd.NA, index=merged.index, dtype="string"),
            "tm_player_id": pd.Series(pd.NA, index=merged.index, dtype="Int64"),
            "espn_event_id": merged["espn_event_id"].astype("string"),
            "espn_player_id": merged["espn_player_id"].astype("string"),
            "player_name": merged["player_name"].astype("string"),
            "is_starter": merged["is_starter"].astype(bool),
            "position_raw": merged["position"].astype("string"),
            "position_group": merged["position"]
            .map(normalize_position_group)
            .astype("string"),
            "jersey_number": pd.to_numeric(merged["jersey"], errors="coerce").astype(
                "Int64"
            ),
            "is_captain": pd.Series(False, index=merged.index, dtype=bool),
            "formation": merged["formation"].astype("string"),
            "post_minutes": empty_float,
            "post_rating": empty_float,
            "post_goals": _opt_num_col(merged, "stat_totalGoals"),
            "post_assists": _opt_num_col(merged, "stat_goalAssists"),
            "post_shots_total": _opt_num_col(merged, "stat_totalShots"),
            "post_shots_on": _opt_num_col(merged, "stat_shotsOnTarget"),
            "post_passes_total": empty_float,
            "post_passes_key": empty_float,
            "post_passes_accuracy": empty_float,
            "post_tackles_total": empty_float,
            "post_interceptions": empty_float,
            "post_duels_total": empty_float,
            "post_duels_won": empty_float,
            "post_dribbles_attempts": empty_float,
            "post_dribbles_success": empty_float,
            "post_fouls_committed": _opt_num_col(merged, "stat_foulsCommitted"),
            "post_fouls_drawn": _opt_num_col(merged, "stat_foulsSuffered"),
            "post_yellow_cards": _opt_num_col(merged, "stat_yellowCards"),
            "post_red_cards": _opt_num_col(merged, "stat_redCards"),
            "post_saves": _opt_num_col(merged, "stat_saves"),
            "post_goals_conceded": _opt_num_col(merged, "stat_goalsConceded"),
        }
    )


def _opt_num_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def enrich_and_build_parquet_tables(
    csv_df: pd.DataFrame,
    hf_bundle: HfDatasetBundle | None,
    tm_bundle: TmDatasetBundle | None,
    espn_bundle: EspnCacheBundle | None,
) -> dict[str, pd.DataFrame]:
    """Run cross-source linking, lineup assembly, pre-match feature calculation, and coverage."""
    matches = csv_df.copy()
    team_audits: list[pd.DataFrame] = []

    # 1. Link matches across HF, Transfermarkt, and ESPN cache
    if hf_bundle is not None:
        hf_links, hf_audit = link_csv_to_source(
            csv_df,
            hf_bundle.matches_source,
            source_name="hf_apifootball",
            team_alias_map=hf_bundle.team_fd_aliases,
        )
        if not hf_audit.empty:
            team_audits.append(hf_audit)
        if not hf_links.empty:
            hf_links = hf_links.rename(
                columns={
                    "source_id": "hf_fixture_id",
                    "source_home_team_id": "hf_home_team_id",
                    "source_away_team_id": "hf_away_team_id",
                    "source_home_team": "hf_home_team",
                    "source_away_team": "hf_away_team",
                    "link_method": "hf_link_method",
                    "date_diff_days": "hf_date_diff_days",
                }
            )
            hf_links["hf_fixture_id"] = hf_links["hf_fixture_id"].astype("Int64")
            matches = matches.merge(hf_links, on="match_uid", how="left")
            print(f"Linked HF matches: {len(hf_links):,}", flush=True)
    if "hf_fixture_id" not in matches.columns:
        matches["hf_fixture_id"] = pd.Series(pd.NA, index=matches.index, dtype="Int64")

    if tm_bundle is not None:
        tm_links, tm_audit = link_csv_to_source(
            csv_df, tm_bundle.matches_source, source_name="transfermarkt"
        )
        if not tm_audit.empty:
            team_audits.append(tm_audit)
        if not tm_links.empty:
            tm_links = tm_links.rename(
                columns={
                    "source_id": "tm_game_id",
                    "source_home_team_id": "tm_home_club_id",
                    "source_away_team_id": "tm_away_club_id",
                    "source_home_team": "tm_home_team",
                    "source_away_team": "tm_away_team",
                    "link_method": "tm_link_method",
                    "date_diff_days": "tm_date_diff_days",
                }
            )
            tm_links["tm_game_id"] = tm_links["tm_game_id"].astype("Int64")
            matches = matches.merge(tm_links, on="match_uid", how="left")
            print(f"Linked Transfermarkt matches: {len(tm_links):,}", flush=True)
    if "tm_game_id" not in matches.columns:
        matches["tm_game_id"] = pd.Series(pd.NA, index=matches.index, dtype="Int64")

    if espn_bundle is not None:
        espn_links, espn_audit = link_csv_to_source(
            csv_df, espn_bundle.matches_source, source_name="espn_cache"
        )
        if not espn_audit.empty:
            team_audits.append(espn_audit)
        if not espn_links.empty:
            espn_links = espn_links.rename(
                columns={
                    "source_id": "espn_event_id",
                    "source_home_team_id": "espn_home_team_id",
                    "source_away_team_id": "espn_away_team_id",
                    "source_home_team": "espn_home_team",
                    "source_away_team": "espn_away_team",
                    "link_method": "espn_link_method",
                    "date_diff_days": "espn_date_diff_days",
                }
            )
            matches = matches.merge(espn_links, on="match_uid", how="left")
            print(f"Linked ESPN cache matches: {len(espn_links):,}", flush=True)
    if "espn_event_id" not in matches.columns:
        matches["espn_event_id"] = pd.Series(pd.NA, index=matches.index, dtype="string")

    # 2. Build HF <-> Transfermarkt player bridge on overlapping matches
    player_bridge: dict[int, int] = {}
    if hf_bundle is not None and tm_bundle is not None:
        player_bridge = build_hf_tm_player_bridge(
            matches, hf_bundle.fixture_players, tm_bundle.game_lineups
        )
    print(
        f"Player bridge mapped {len(player_bridge):,} HF players to Transfermarkt IDs."
    )

    # 3. Assemble unified lineups with priority: hf_apifootball -> transfermarkt -> espn_cache
    lineup_parts: list[pd.DataFrame] = []
    covered_uids: set[str] = set()
    fl_meta_parts: list[pd.DataFrame] = []

    if hf_bundle is not None:
        hf_has_fp = set(hf_bundle.fixture_players["fixture_id"].unique())
        hf_matched = matches[matches["hf_fixture_id"].isin(hf_has_fp)].copy()
        hf_lu, hf_fl_meta = _build_hf_lineups(hf_matched, hf_bundle, player_bridge)
        if not hf_lu.empty:
            lineup_parts.append(hf_lu)
            covered_uids.update(hf_lu["match_uid"].astype(str).unique().tolist())
        if not hf_fl_meta.empty:
            fl_meta_parts.append(hf_fl_meta)

    if tm_bundle is not None:
        tm_has_gl = set(tm_bundle.game_lineups["game_id"].unique())
        tm_matched = matches[
            (~matches["match_uid"].isin(covered_uids))
            & matches["tm_game_id"].isin(tm_has_gl)
        ].copy()
        tm_lu = _build_tm_lineups(tm_matched, tm_bundle)
        if not tm_lu.empty:
            lineup_parts.append(tm_lu)
            covered_uids.update(tm_lu["match_uid"].astype(str).unique().tolist())

    if espn_bundle is not None:
        espn_has_lu = set(
            espn_bundle.match_meta[espn_bundle.match_meta["has_lineup"]][
                "espn_event_id"
            ].astype(str)
        )
        espn_matched = matches[
            (~matches["match_uid"].isin(covered_uids))
            & matches["espn_event_id"].astype(str).isin(espn_has_lu)
        ].copy()
        espn_lu = _build_espn_lineups(espn_matched, espn_bundle)
        if not espn_lu.empty:
            lineup_parts.append(espn_lu)
            covered_uids.update(espn_lu["match_uid"].astype(str).unique().tolist())
            espn_fl_meta = (
                espn_matched[["match_uid", "espn_event_id"]]
                .merge(
                    espn_bundle.match_meta[
                        ["espn_event_id", "home_formation", "away_formation"]
                    ].drop_duplicates("espn_event_id"),
                    on="espn_event_id",
                    how="left",
                )
                .drop(columns=["espn_event_id"])
            )
            espn_fl_meta["home_coach"] = pd.NA
            espn_fl_meta["away_coach"] = pd.NA
            fl_meta_parts.append(espn_fl_meta)

    lineups = (
        pd.concat(lineup_parts, ignore_index=True) if lineup_parts else pd.DataFrame()
    )

    if not lineups.empty:
        # Build canonical_player_id shared across HF and TM via bridge
        canon = np.where(
            lineups["tm_player_id"].notna(),
            "tm:" + lineups["tm_player_id"].fillna(-1).astype("int64").astype(str),
            np.where(
                lineups["hf_player_id"].notna(),
                "hf:" + lineups["hf_player_id"].fillna(-1).astype("int64").astype(str),
                "espn:" + lineups["espn_player_id"].fillna("").astype(str),
            ),
        )
        lineups["canonical_player_id"] = pd.Series(
            canon, index=lineups.index, dtype="string"
        )
        lineups = lineups.drop_duplicates(
            subset=["match_uid", "team_side", "canonical_player_id"]
        ).copy()

        print("Computing strictly pre-match rolling player ratings & minutes...")
        lineups = compute_prematch_rolling_features(lineups)
        print("Attaching Transfermarkt historical valuations and player bio...")
        lineups = _attach_tm_valuations_and_bio(lineups, tm_bundle)

    # 4. Aggregate lineup summaries and formations back onto matches
    if fl_meta_parts:
        fl_meta_all = pd.concat(fl_meta_parts, ignore_index=True).drop_duplicates(
            "match_uid"
        )
        matches = matches.merge(fl_meta_all, on="match_uid", how="left")
    else:
        matches["home_formation"] = pd.NA
        matches["away_formation"] = pd.NA
        matches["home_coach"] = pd.NA
        matches["away_coach"] = pd.NA

    if not lineups.empty:
        match_source_map = lineups.drop_duplicates("match_uid")[
            ["match_uid", "lineup_source"]
        ]
        matches = matches.merge(match_source_map, on="match_uid", how="left")

        starters = lineups[lineups["is_starter"]].copy()
        agg_list: list[pd.DataFrame] = []
        for side in ("home", "away"):
            side_all = (
                lineups[lineups["team_side"] == side]
                .groupby("match_uid")
                .agg(**{f"{side}_roster_count": ("canonical_player_id", "count")})
            )
            side_st = (
                starters[starters["team_side"] == side]
                .groupby("match_uid")
                .agg(
                    **{
                        f"{side}_starter_count": ("canonical_player_id", "count"),
                        f"{side}_xi_prematch_rating_mean": (
                            "prematch_rating_ewm",
                            "mean",
                        ),
                        f"{side}_xi_prematch_rating_known": (
                            "prematch_rating_ewm",
                            "count",
                        ),
                        f"{side}_xi_tm_value_eur_sum": ("tm_market_value_eur", "sum"),
                        f"{side}_xi_tm_value_known": ("tm_market_value_eur", "count"),
                        f"{side}_xi_age_mean": ("player_age_years", "mean"),
                    }
                )
            )
            agg_list.extend([side_all, side_st])

        # Also count whether match has any post-match rating or prematch rating or TM valuation
        match_flags = lineups.groupby("match_uid").agg(
            rated_players_count=("post_rating", "count"),
            prematch_rated_players_count=("prematch_rating_ewm", "count"),
            tm_valued_players_count=("tm_market_value_eur", "count"),
        )
        agg_list.append(match_flags)
        merged_agg = pd.concat(agg_list, axis=1).reset_index()
        matches = matches.merge(merged_agg, on="match_uid", how="left")
    else:
        matches["lineup_source"] = pd.NA
        for col in (
            "home_roster_count",
            "away_roster_count",
            "home_starter_count",
            "away_starter_count",
            "rated_players_count",
            "prematch_rated_players_count",
            "tm_valued_players_count",
        ):
            matches[col] = 0

    for col in (
        "home_roster_count",
        "away_roster_count",
        "home_starter_count",
        "away_starter_count",
        "rated_players_count",
        "prematch_rated_players_count",
        "tm_valued_players_count",
        "home_xi_prematch_rating_known",
        "away_xi_prematch_rating_known",
        "home_xi_tm_value_known",
        "away_xi_tm_value_known",
    ):
        if col in matches.columns:
            matches[col] = matches[col].fillna(0).astype("Int64")

    matches["has_lineup"] = (matches["home_roster_count"] > 0) & (
        matches["away_roster_count"] > 0
    )
    matches["has_starters_11_11"] = (matches["home_starter_count"] == 11) & (
        matches["away_starter_count"] == 11
    )
    matches["has_post_ratings"] = matches["rated_players_count"] > 0
    matches["has_prematch_ratings"] = matches["prematch_rated_players_count"] > 0
    matches["has_tm_valuations"] = matches["tm_valued_players_count"] > 0

    # 5. Build canonical players dimension table
    if not lineups.empty:
        players_dim = (
            lineups.sort_values(["canonical_player_id", "date"])
            .groupby("canonical_player_id", as_index=False)
            .agg(
                player_name=("player_name", "last"),
                hf_player_id=("hf_player_id", "last"),
                tm_player_id=("tm_player_id", "last"),
                espn_player_id=("espn_player_id", "last"),
                position_group=("position_group", "last"),
                player_sub_position=("player_sub_position", "last"),
                player_foot=("player_foot", "last"),
                player_height_cm=("player_height_cm", "last"),
                matches_in_dataset=("match_uid", "count"),
                starts_in_dataset=("is_starter", "sum"),
                rated_matches=("post_rating", "count"),
                last_seen_date=("date", "max"),
                last_prematch_rating_ewm=("prematch_rating_ewm", "last"),
                last_tm_market_value_eur=("tm_market_value_eur", "last"),
            )
        )
    else:
        players_dim = pd.DataFrame()

    # 6. Build coverage report per (season, div)
    matches["_src_hf"] = matches["lineup_source"] == "hf_apifootball"
    matches["_src_tm"] = matches["lineup_source"] == "transfermarkt"
    matches["_src_espn"] = matches["lineup_source"] == "espn_cache"

    coverage_df = (
        matches.groupby(["season", "Div"], as_index=False)
        .agg(
            csv_matches=("match_uid", "count"),
            with_lineup=("has_lineup", "sum"),
            with_starters_11_11=("has_starters_11_11", "sum"),
            with_post_ratings=("has_post_ratings", "sum"),
            with_prematch_ratings=("has_prematch_ratings", "sum"),
            with_tm_valuations=("has_tm_valuations", "sum"),
            src_hf=("_src_hf", "sum"),
            src_tm=("_src_tm", "sum"),
            src_espn=("_src_espn", "sum"),
        )
        .rename(columns={"Div": "div"})
    )
    coverage_df["league_name"] = coverage_df["div"].map(
        lambda d: (
            LEAGUE_SPECS[str(d)].soccerdata_name if str(d) in LEAGUE_SPECS else str(d)
        )
    )
    coverage_df["lineup_coverage_pct"] = (
        100.0 * coverage_df["with_lineup"] / coverage_df["csv_matches"]
    ).round(2)
    coverage_df["prematch_rating_pct"] = (
        100.0 * coverage_df["with_prematch_ratings"] / coverage_df["csv_matches"]
    ).round(2)
    coverage_df["tm_valuation_pct"] = (
        100.0 * coverage_df["with_tm_valuations"] / coverage_df["csv_matches"]
    ).round(2)

    if not lineups.empty:
        p_counts = (
            lineups.groupby(["season", "div"])
            .size()
            .rename("player_rows")
            .reset_index()
        )
        coverage_df = coverage_df.merge(p_counts, on=["season", "div"], how="left")
        coverage_df["player_rows"] = (
            coverage_df["player_rows"].fillna(0).astype("int64")
        )
    else:
        coverage_df["player_rows"] = 0

    matches = matches.drop(columns=["_src_hf", "_src_tm", "_src_espn"])
    team_mapping_df = (
        pd.concat(team_audits, ignore_index=True) if team_audits else pd.DataFrame()
    )

    return {
        "matches": matches,
        "lineups": lineups,
        "players": players_dim,
        "team_mapping": team_mapping_df,
        "coverage": coverage_df.sort_values(["season", "div"]).reset_index(drop=True),
    }
