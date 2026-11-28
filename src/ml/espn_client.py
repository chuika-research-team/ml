"""Concurrent, resumable ESPN API client backed by a compressed SQLite cache."""

from __future__ import annotations

import json
import random
import sqlite3
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from ml.espn_config import LEAGUE_SPECS, season_folder_to_espn_year

CORE_EVENTS_URL = (
    "https://sports.core.api.espn.com/v2/sports/soccer/leagues/{slug}/seasons/{year}"
)
SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={date}"
SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary?event={event_id}"


def _compact_summary_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep only fields needed for match linking, rosters, and player stats."""
    header_comps = raw.get("header", {}).get("competitions", [])
    boxscore_teams = raw.get("boxscore", {}).get("teams", [])
    return {
        "competition": header_comps[0] if header_comps else {},
        "gameInfo": raw.get("gameInfo", {}),
        "rosters": raw.get("rosters", []),
        "boxscoreTeams": boxscore_teams,
    }


def _make_session(pool_size: int) -> requests.Session:
    """Create a pooled requests session suitable for concurrent ESPN calls."""
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; ml-research/1.0)"})
    return session


def _get_json_with_retry(
    session: requests.Session,
    url: str,
    timeout: float = 15.0,
    max_attempts: int = 4,
) -> tuple[int, dict[str, Any] | None]:
    """GET JSON with exponential backoff on transient failures and rate limits."""
    last_status = 0
    for attempt in range(max_attempts):
        try:
            resp = session.get(url, timeout=timeout)
            last_status = resp.status_code
            if resp.status_code == 200:
                return 200, resp.json()
            if resp.status_code in (400, 404):
                return resp.status_code, None
        except requests.RequestException, ValueError:
            last_status = 0

        if attempt + 1 < max_attempts:
            delay = (0.4 * (2**attempt)) + random.uniform(0.05, 0.35)
            time.sleep(delay)
    return last_status, None


class EspnCacheClient:
    """Manages ESPN event discovery and cached match summary retrieval."""

    def __init__(self, cache_db: Path, max_workers: int = 24) -> None:
        self.cache_db = cache_db
        self.max_workers = max_workers
        self.cache_db.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.cache_db)
        self._init_schema()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS season_events (
                div TEXT NOT NULL,
                season TEXT NOT NULL,
                slug TEXT NOT NULL,
                event_id TEXT NOT NULL,
                source TEXT NOT NULL,
                PRIMARY KEY (div, season, event_id)
            );
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS season_discovery_done (
                div TEXT NOT NULL,
                season TEXT NOT NULL,
                source TEXT NOT NULL,
                event_count INTEGER NOT NULL,
                PRIMARY KEY (div, season, source)
            );
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS event_summaries (
                event_id TEXT PRIMARY KEY,
                slug TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                fetched_at TEXT NOT NULL,
                payload_zlib BLOB
            );
            """
        )
        self._conn.commit()

    def _is_discovery_done(self, div: str, season: str, source: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM season_discovery_done WHERE div=? AND season=? AND source=?",
            (div, season, source),
        ).fetchone()
        return row is not None

    def _discover_core_season(
        self,
        session: requests.Session,
        div: str,
        season: str,
        slug: str,
    ) -> list[str]:
        year = season_folder_to_espn_year(season)
        base = CORE_EVENTS_URL.format(slug=slug, year=year)
        status, types_data = _get_json_with_retry(session, f"{base}/types?limit=50")
        if status != 200 or not types_data:
            return []

        event_ids: list[str] = []
        seen: set[str] = set()
        for item in types_data.get("items", []):
            ref = str(item.get("$ref", ""))
            tid = ref.split("/types/")[-1].split("?")[0]
            if not tid:
                continue
            page = 1
            while True:
                ev_url = f"{base}/types/{tid}/events?limit=1000&page={page}"
                ev_status, ev_data = _get_json_with_retry(session, ev_url)
                if ev_status != 200 or not ev_data:
                    break
                for ev in ev_data.get("items", []):
                    eid = str(ev.get("$ref", "")).split("/events/")[-1].split("?")[0]
                    if eid and eid not in seen:
                        seen.add(eid)
                        event_ids.append(eid)
                page_count = int(ev_data.get("pageCount", 1))
                if page >= page_count:
                    break
                page += 1
        return event_ids

    def _discover_scoreboard_dates(
        self,
        session: requests.Session,
        slug: str,
        dates: list[str],
    ) -> list[str]:
        seen: set[str] = set()
        event_ids: list[str] = []

        def _fetch_day(d: str) -> list[str]:
            status, sb = _get_json_with_retry(
                session, SCOREBOARD_URL.format(slug=slug, date=d)
            )
            if status != 200 or not sb:
                return []
            return [str(e["id"]) for e in sb.get("events", []) if "id" in e]

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for eids in pool.map(_fetch_day, dates):
                for eid in eids:
                    if eid not in seen:
                        seen.add(eid)
                        event_ids.append(eid)
        return event_ids

    def discover_all_events(self, matches_df: pd.DataFrame) -> pd.DataFrame:
        """Discover all relevant ESPN event IDs across every (div, season)."""
        session = _make_session(self.max_workers + 8)
        grouped = matches_df.groupby(["season", "Div"], sort=True)

        # 1. Core API discovery for completed historical seasons (s1617..s2526)
        core_targets: list[tuple[str, str, str, int]] = []
        sb_targets: list[tuple[str, str, str, list[str]]] = []
        for (season_val, div_val), grp in grouped:
            season = str(season_val)
            div = str(div_val)
            spec = LEAGUE_SPECS.get(div)
            if spec is None:
                continue
            if season == "s2627":
                if not self._is_discovery_done(div, season, "scoreboard"):
                    base_dates = pd.to_datetime(grp["Date"].unique())
                    expanded = sorted(
                        {
                            (d + pd.Timedelta(days=offset)).strftime("%Y%m%d")
                            for d in base_dates
                            for offset in (-1, 0, 1)
                        }
                    )
                    sb_targets.append((div, season, spec.espn_slug, expanded))
            else:
                if not self._is_discovery_done(div, season, "core"):
                    core_targets.append((div, season, spec.espn_slug, len(grp)))

        if core_targets:
            print(
                f"Discovering Core API events for {len(core_targets)} (div, season) slices..."
            )
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                fut_map = {
                    pool.submit(
                        self._discover_core_season, session, div, season, slug
                    ): (div, season, slug, csv_n)
                    for div, season, slug, csv_n in core_targets
                }
                for fut in as_completed(fut_map):
                    div, season, slug, _ = fut_map[fut]
                    eids = fut.result()
                    self._conn.executemany(
                        """
                        INSERT OR IGNORE INTO season_events(div, season, slug, event_id, source)
                        VALUES (?, ?, ?, ?, 'core')
                        """,
                        [(div, season, slug, eid) for eid in eids],
                    )
                    self._conn.execute(
                        """
                        INSERT OR REPLACE INTO season_discovery_done(div, season, source, event_count)
                        VALUES (?, ?, 'core', ?)
                        """,
                        (div, season, len(eids)),
                    )
            self._conn.commit()

        # 2. Scoreboard discovery for s2627 (avoids fetching future 2027 fixtures)
        #    and as supplemental fallback if Core API had fewer events than CSV rows.
        for (season_val, div_val), grp in grouped:
            season = str(season_val)
            div = str(div_val)
            spec = LEAGUE_SPECS.get(div)
            if spec is None or season == "s2627":
                continue
            row = self._conn.execute(
                "SELECT COUNT(*) FROM season_events WHERE div=? AND season=?",
                (div, season),
            ).fetchone()
            core_cnt = int(row[0]) if row else 0
            if core_cnt < len(grp) and not self._is_discovery_done(
                div, season, "scoreboard_fallback"
            ):
                dates = sorted(grp["Date"].dt.strftime("%Y%m%d").unique().tolist())
                sb_targets.append((div, season, spec.espn_slug, dates))

        if sb_targets:
            print(
                f"Discovering Scoreboard events for {len(sb_targets)} (div, season) slices..."
            )
            for div, season, slug, dates in sb_targets:
                eids = self._discover_scoreboard_dates(session, slug, dates)
                src = "scoreboard" if season == "s2627" else "scoreboard_fallback"
                self._conn.executemany(
                    """
                    INSERT OR IGNORE INTO season_events(div, season, slug, event_id, source)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [(div, season, slug, eid, src) for eid in eids],
                )
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO season_discovery_done(div, season, source, event_count)
                    VALUES (?, ?, ?, ?)
                    """,
                    (div, season, src, len(eids)),
                )
            self._conn.commit()

        return pd.read_sql_query(
            "SELECT div, season, slug, event_id, source FROM season_events",
            self._conn,
        )

    def fetch_missing_summaries(
        self,
        events_df: pd.DataFrame,
        min_delay: float = 0.0,
    ) -> dict[str, int]:
        """Download and cache summaries for any event_id not already cached with 200."""
        cached_ok = {
            row[0]
            for row in self._conn.execute(
                "SELECT event_id FROM event_summaries WHERE status_code = 200"
            ).fetchall()
        }
        unique_events = events_df.drop_duplicates(subset=["event_id"])
        pending = [
            (str(r.event_id), str(r.slug))
            for r in unique_events.itertuples(index=False)
            if str(r.event_id) not in cached_ok
        ]
        total_pending = len(pending)
        print(
            f"Events total={len(unique_events)}, already_cached_ok={len(cached_ok)}, "
            f"pending={total_pending}"
        )
        if total_pending == 0:
            return {"ok": len(cached_ok), "failed": 0, "blocked_403": 0}

        session = _make_session(self.max_workers + 8)
        t0 = time.perf_counter()
        ok_cnt = 0
        fail_cnt = 0
        blocked_403 = 0
        batch: list[tuple[str, str, int, str, bytes | None]] = []

        def _fetch_one(eid: str, slug: str) -> tuple[str, str, int, bytes | None]:
            if min_delay > 0:
                time.sleep(min_delay)
            status, raw = _get_json_with_retry(
                session, SUMMARY_URL.format(slug=slug, event_id=eid)
            )
            if status == 200 and raw is not None:
                compacted = _compact_summary_payload(raw)
                blob = zlib.compress(
                    json.dumps(compacted, separators=(",", ":")).encode("utf-8"),
                    level=6,
                )
                return eid, slug, 200, blob
            return eid, slug, status, None

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = [pool.submit(_fetch_one, eid, slug) for eid, slug in pending]
            for idx, fut in enumerate(as_completed(futs), start=1):
                eid, slug, status, blob = fut.result()
                if status == 403:
                    blocked_403 += 1
                    if blocked_403 >= 5:
                        for rem in futs:
                            rem.cancel()
                        print(
                            "  Stopping ESPN fetch early after HTTP 403 rate-limit response.",
                            flush=True,
                        )
                        break
                    continue

                ts = datetime.now(tz=UTC).isoformat()
                batch.append((eid, slug, status, ts, blob))
                if status == 200:
                    ok_cnt += 1
                else:
                    fail_cnt += 1

                if len(batch) >= 250 or idx == total_pending:
                    self._conn.executemany(
                        """
                        INSERT OR REPLACE INTO event_summaries
                            (event_id, slug, status_code, fetched_at, payload_zlib)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        batch,
                    )
                    self._conn.commit()
                    batch.clear()

                if idx % 500 == 0 or idx == total_pending:
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    rate = idx / elapsed
                    eta_min = (total_pending - idx) / rate / 60.0
                    print(
                        f"  summaries {idx}/{total_pending} "
                        f"(ok={ok_cnt}, fail={fail_cnt}, {rate:.1f} req/s, ETA {eta_min:.1f}m)",
                        flush=True,
                    )

        if batch:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO event_summaries
                    (event_id, slug, status_code, fetched_at, payload_zlib)
                VALUES (?, ?, ?, ?, ?)
                """,
                batch,
            )
            self._conn.commit()

        return {
            "ok": len(cached_ok) + ok_cnt,
            "failed": fail_cnt,
            "blocked_403": blocked_403,
        }

    def read_events_index(self) -> pd.DataFrame:
        """Read cached season_events table into a DataFrame."""
        return pd.read_sql_query(
            "SELECT div, season, slug, event_id, source FROM season_events",
            self._conn,
        )

    def iter_cached_summaries(self) -> list[tuple[str, dict[str, Any]]]:
        """Load all cached status-200 payloads from SQLite."""
        rows = self._conn.execute(
            "SELECT event_id, payload_zlib FROM event_summaries WHERE status_code = 200"
        ).fetchall()
        out: list[tuple[str, dict[str, Any]]] = []
        for eid, blob in rows:
            if blob is None:
                continue
            payload = json.loads(zlib.decompress(blob).decode("utf-8"))
            out.append((str(eid), payload))
        return out
