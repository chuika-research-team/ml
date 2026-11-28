"""Loader and schema harmonizer for Football-Data CSV files."""

from pathlib import Path

import pandas as pd

_STRING_COLUMNS = {
    "match_uid",
    "season",
    "Div",
    "Time",
    "HomeTeam",
    "AwayTeam",
    "FTR",
    "HTR",
    "Referee",
}


def _read_single_csv(path: Path) -> pd.DataFrame:
    """Read a Football-Data CSV with utf-8-sig and cp1252 fallback."""
    try:
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1252", low_memory=False)


def load_all_csv_matches(data_dir: Path) -> pd.DataFrame:
    """Load and harmonize all season/division CSV files into one DataFrame."""
    frames: list[pd.DataFrame] = []
    for csv_path in sorted(data_dir.glob("s*/*.csv")):
        season = csv_path.parent.name
        div = csv_path.stem
        df = _read_single_csv(csv_path)
        drop_cols = [c for c in df.columns if str(c).startswith("Unnamed:")]
        if drop_cols:
            df = df.drop(columns=drop_cols)
        df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam"]).copy()
        if df.empty:
            continue

        df["Div"] = df.get("Div", div)
        df["Div"] = df["Div"].fillna(div).astype(str).str.strip()
        df["season"] = season
        df["Date"] = pd.to_datetime(
            df["Date"], dayfirst=True, format="mixed", errors="coerce"
        )
        df = df.dropna(subset=["Date"]).copy()
        df = df.reset_index(drop=True)
        df["match_uid"] = [f"{season}_{div}_{idx:04d}" for idx in range(len(df))]
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True, sort=False)

    # Coerce string and numeric columns consistently so Parquet serialization is clean.
    for col in combined.columns:
        if col == "Date":
            continue
        if col in _STRING_COLUMNS:
            combined[col] = combined[col].astype("string")
        else:
            combined[col] = pd.to_numeric(combined[col], errors="coerce")

    for int_col in ("FTHG", "FTAG", "HTHG", "HTAG"):
        if int_col in combined.columns:
            combined[int_col] = combined[int_col].astype("Int64")

    lead_cols = [
        "match_uid",
        "season",
        "Div",
        "Date",
        "Time",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "FTR",
        "HTHG",
        "HTAG",
        "HTR",
    ]
    ordered = [c for c in lead_cols if c in combined.columns] + sorted(
        c for c in combined.columns if c not in lead_cols
    )
    return combined[ordered]
