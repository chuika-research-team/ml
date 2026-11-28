"""League, season, and path configuration for Football-Data & ESPN integration."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LeagueSpec:
    """Metadata mapping a Football-Data division code to ESPN and soccerdata."""

    div: str
    espn_slug: str
    soccerdata_name: str
    country: str


LEAGUE_SPECS: dict[str, LeagueSpec] = {
    "E0": LeagueSpec("E0", "eng.1", "ENG-Premier League", "England"),
    "E1": LeagueSpec("E1", "eng.2", "ENG-Championship", "England"),
    "E2": LeagueSpec("E2", "eng.3", "ENG-League One", "England"),
    "E3": LeagueSpec("E3", "eng.4", "ENG-League Two", "England"),
    "EC": LeagueSpec("EC", "eng.5", "ENG-National League", "England"),
    "SP1": LeagueSpec("SP1", "esp.1", "ESP-La Liga", "Spain"),
    "SP2": LeagueSpec("SP2", "esp.2", "ESP-Segunda Division", "Spain"),
    "D1": LeagueSpec("D1", "ger.1", "GER-Bundesliga", "Germany"),
    "D2": LeagueSpec("D2", "ger.2", "GER-2. Bundesliga", "Germany"),
    "I1": LeagueSpec("I1", "ita.1", "ITA-Serie A", "Italy"),
    "I2": LeagueSpec("I2", "ita.2", "ITA-Serie B", "Italy"),
    "F1": LeagueSpec("F1", "fra.1", "FRA-Ligue 1", "France"),
    "F2": LeagueSpec("F2", "fra.2", "FRA-Ligue 2", "France"),
    "N1": LeagueSpec("N1", "ned.1", "NED-Eredivisie", "Netherlands"),
    "B1": LeagueSpec("B1", "bel.1", "BEL-Pro League", "Belgium"),
    "P1": LeagueSpec("P1", "por.1", "POR-Primeira Liga", "Portugal"),
    "T1": LeagueSpec("T1", "tur.1", "TUR-Super Lig", "Turkey"),
    "G1": LeagueSpec("G1", "gre.1", "GRE-Super League", "Greece"),
    "SC0": LeagueSpec("SC0", "sco.1", "SCO-Premiership", "Scotland"),
    "SC1": LeagueSpec("SC1", "sco.2", "SCO-Championship", "Scotland"),
    "SC2": LeagueSpec("SC2", "sco.3", "SCO-League One", "Scotland"),
    "SC3": LeagueSpec("SC3", "sco.4", "SCO-League Two", "Scotland"),
}

DEFAULT_DATA_DIR = Path("data")
DEFAULT_CACHE_DB = Path(".cache") / "espn_cache.sqlite"
DEFAULT_OUTPUT_DIR = Path("data_enriched")


def season_folder_to_espn_year(season_folder: str) -> int:
    """Convert a season folder name such as 's1617' to ESPN start year 2016."""
    if len(season_folder) != 5 or not season_folder.startswith("s"):
        raise ValueError(f"Unexpected season folder format: {season_folder!r}")
    return 2000 + int(season_folder[1:3])
