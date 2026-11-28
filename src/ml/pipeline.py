"""CLI pipeline to enrich Football-Data CSVs into Parquet tables and coverage reports."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ml.csv_loader import load_all_csv_matches
from ml.enrichment import enrich_and_build_parquet_tables
from ml.espn_config import (
    DEFAULT_CACHE_DB,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    LEAGUE_SPECS,
)
from ml.external_sources import (
    DEFAULT_HF_DIR,
    DEFAULT_TM_DIR,
    ensure_hf_cache,
    ensure_tm_cache,
    load_espn_cache_bundle,
    load_hf_bundle,
    load_tm_bundle,
)


def build_coverage_markdown(coverage_df: pd.DataFrame) -> str:
    """Render a detailed Markdown coverage report across leagues, seasons, and sources."""
    total_csv = int(coverage_df["csv_matches"].sum())
    total_lu = int(coverage_df["with_lineup"].sum())
    total_xi = int(coverage_df["with_starters_11_11"].sum())
    total_post_r = int(coverage_df["with_post_ratings"].sum())
    total_pre_r = int(coverage_df["with_prematch_ratings"].sum())
    total_tm_v = int(coverage_df["with_tm_valuations"].sum())
    total_players = int(coverage_df["player_rows"].sum())

    def _pct(num: int) -> float:
        return 100.0 * num / total_csv if total_csv else 0.0

    lines: list[str] = [
        "# Покрытие составами и рейтингами игроков",
        "",
        "## Сводка по всему датасету",
        f"- Всего матчей в `data/`: **{total_csv:,}**",
        f"- Матчи с составами (`has_lineup=True`): **{total_lu:,}** ({_pct(total_lu):.2f}%)",
        f"- Матчи с полным стартом 11+11: **{total_xi:,}** ({_pct(total_xi):.2f}%)",
        f"- Матчи с оценками игроков за матч (`post_rating`): **{total_post_r:,}** ({_pct(total_post_r):.2f}%)",
        f"- Матчи с доматчевыми скользящими рейтингами (`prematch_rating_ewm`, без утечки): **{total_pre_r:,}** ({_pct(total_pre_r):.2f}%)",
        f"- Матчи с рыночной стоимостью игроков Transfermarkt на дату матча: **{total_tm_v:,}** ({_pct(total_tm_v):.2f}%)",
        f"- Всего строк игроков в `lineups.parquet`: **{total_players:,}**",
        "",
        "### Источники составов",
        f"- `hf_apifootball` (`eatpizzanot/soccer-dataset`): **{int(coverage_df['src_hf'].sum()):,}** матчей",
        f"- `transfermarkt` (`dcaribou/transfermarkt-datasets`): **{int(coverage_df['src_tm'].sum()):,}** матчей",
        f"- `espn_cache` (кэш ESPN): **{int(coverage_df['src_espn'].sum()):,}** матчей",
        "",
        "## Покрытие составами по лигам и сезонам (%)",
        "",
    ]

    piv = coverage_df.pivot(index="div", columns="season", values="lineup_coverage_pct")
    by_div = (
        coverage_df.groupby("div")[
            [
                "csv_matches",
                "with_lineup",
                "with_prematch_ratings",
                "with_tm_valuations",
            ]
        ]
        .sum()
        .assign(
            lu_pct=lambda d: (100.0 * d["with_lineup"] / d["csv_matches"]).round(1),
            rat_pct=lambda d: (
                100.0 * d["with_prematch_ratings"] / d["csv_matches"]
            ).round(1),
            tm_pct=lambda d: (100.0 * d["with_tm_valuations"] / d["csv_matches"]).round(
                1
            ),
        )
    )
    piv_full = piv.join(
        by_div[["csv_matches", "with_lineup", "lu_pct", "rat_pct", "tm_pct"]]
    )

    headers = (
        ["Div", "Лига"]
        + list(piv.columns)
        + ["CSV", "Составы", "Составы %", "Прематч-рейтинг %", "TM-стоимость %"]
    )
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for div, row in piv_full.iterrows():
        spec = LEAGUE_SPECS.get(str(div))
        lname = spec.soccerdata_name if spec else str(div)
        vals = [f"{row[c]:.1f}%" if pd.notna(row[c]) else "-" for c in piv.columns]
        lines.append(
            f"| {div} | {lname} | "
            + " | ".join(vals)
            + f" | {int(row['csv_matches'])} | {int(row['with_lineup'])} "
            + f"| {row['lu_pct']:.1f}% | {row['rat_pct']:.1f}% | {row['tm_pct']:.1f}% |"
        )

    lines.extend(["", "## Сводка по сезонам", ""])
    by_season = coverage_df.groupby("season")[
        [
            "csv_matches",
            "with_lineup",
            "with_prematch_ratings",
            "with_tm_valuations",
            "src_hf",
            "src_tm",
            "src_espn",
            "player_rows",
        ]
    ].sum()
    lines.append(
        "| Сезон | CSV | С составами | Покрытие % | Прематч-рейтинги % | TM-стоимости % | HF | TM | ESPN | Строк игроков |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for season, row in by_season.iterrows():
        n = int(row["csv_matches"])
        lu_p = 100.0 * row["with_lineup"] / n if n else 0.0
        r_p = 100.0 * row["with_prematch_ratings"] / n if n else 0.0
        t_p = 100.0 * row["with_tm_valuations"] / n if n else 0.0
        lines.append(
            f"| {season} | {n} | {int(row['with_lineup'])} | {lu_p:.1f}% | {r_p:.1f}% | {t_p:.1f}% "
            f"| {int(row['src_hf'])} | {int(row['src_tm'])} | {int(row['src_espn'])} | {int(row['player_rows']):,} |"
        )

    return "\n".join(lines) + "\n"


def run_pipeline(
    data_dir: Path = DEFAULT_DATA_DIR,
    hf_dir: Path = DEFAULT_HF_DIR,
    tm_dir: Path = DEFAULT_TM_DIR,
    cache_db: Path = DEFAULT_CACHE_DB,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    download: bool = True,
    refresh_sources: bool = False,
) -> pd.DataFrame:
    """Execute multi-source enrichment and export Parquet tables + coverage report."""
    print(f"Loading CSV files from {data_dir}...")
    csv_df = load_all_csv_matches(data_dir)
    print(
        f"Loaded {len(csv_df):,} CSV matches across {csv_df['Div'].nunique()} leagues."
    )

    if download:
        print("Ensuring HuggingFace and Transfermarkt caches are present...")
        ensure_hf_cache(hf_dir, refresh=refresh_sources)
        ensure_tm_cache(tm_dir, refresh=refresh_sources)

    print("Loading HuggingFace (eatpizzanot/soccer-dataset) bundle...")
    hf_bundle = load_hf_bundle(hf_dir, csv_df)
    print("Loading Transfermarkt (dcaribou/transfermarkt-datasets) bundle...")
    tm_bundle = load_tm_bundle(tm_dir, csv_df)
    print("Loading local ESPN cache bundle...")
    espn_bundle = load_espn_cache_bundle(cache_db, csv_df)

    tables = enrich_and_build_parquet_tables(
        csv_df=csv_df,
        hf_bundle=hf_bundle,
        tm_bundle=tm_bundle,
        espn_bundle=espn_bundle,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("matches", "lineups", "players", "team_mapping", "coverage"):
        df = tables[name]
        df.to_parquet(output_dir / f"{name}.parquet", index=False, compression="zstd")
        print(
            f"  wrote {output_dir / f'{name}.parquet'} ({len(df):,} rows, {df.shape[1]} cols)"
        )

    coverage_df = tables["coverage"]
    coverage_df.to_csv(output_dir / "coverage.csv", index=False)
    (output_dir / "COVERAGE.md").write_text(
        build_coverage_markdown(coverage_df), encoding="utf-8"
    )
    print(f"Wrote coverage report to {(output_dir / 'COVERAGE.md').resolve()}")
    return coverage_df


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Enrich match CSVs with multi-source lineups and player ratings into Parquet."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--hf-dir", type=Path, default=DEFAULT_HF_DIR)
    parser.add_argument("--tm-dir", type=Path, default=DEFAULT_TM_DIR)
    parser.add_argument("--cache-db", type=Path, default=DEFAULT_CACHE_DB)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Skip downloading missing source archives into .cache/",
    )
    parser.add_argument(
        "--refresh-sources",
        action="store_true",
        help="Re-download HuggingFace and Transfermarkt caches from upstream",
    )
    args = parser.parse_args()

    run_pipeline(
        data_dir=args.data_dir,
        hf_dir=args.hf_dir,
        tm_dir=args.tm_dir,
        cache_db=args.cache_db,
        output_dir=args.output_dir,
        download=not args.no_download,
        refresh_sources=args.refresh_sources,
    )


if __name__ == "__main__":
    main()
