import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def export_processed_data(df: pd.DataFrame, filename: str) -> None:
    """Export a processed DataFrame to the data/processed directory."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = PROCESSED_DATA_DIR / filename
    df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"Exported processed data to {output_path}")


def _require_file(filepath: str | Path) -> Path:
    """Return a Path for an existing file, raising a clear error otherwise."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"No file in {path}.")
    return path


def _validate_columns(
    df: pd.DataFrame, required_columns: list[str], dataset: str
) -> None:
    """Raise a ValueError if any required column is missing."""
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing Column(s) in {dataset}: {missing_columns}.")


def _clean_text(series: pd.Series) -> pd.Series:
    """Strip and collapse whitespace, preserving missing values as NA."""
    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    # Treat empty strings as missing values.
    return cleaned.mask(cleaned == "")


def load_team_details(filepath: str | Path) -> pd.DataFrame:
    path = _require_file(filepath)
    df = pd.read_csv(path)

    required_columns = [
        "club_id",
        "club_code",
        "name",
        "domestic_competition_id",
    ]

    # Throw an error if a column doesn't exist to prevent missing columns later.
    _validate_columns(df, required_columns, "clubs")

    df_cleaned = df[required_columns].copy()

    # Remove invalid club IDs.
    before = len(df_cleaned)
    df_cleaned["club_id"] = pd.to_numeric(df_cleaned["club_id"], errors="coerce")
    df_cleaned = df_cleaned[df_cleaned["club_id"] >= 0].copy()
    df_cleaned["club_id"] = df_cleaned["club_id"].astype(int)
    print(f"Dropped {before - len(df_cleaned)} rows with invalid club IDs.")

    for col in ["club_code", "name", "domestic_competition_id"]:
        df_cleaned[col] = _clean_text(df_cleaned[col])

    # Remove duplicate clubs, keeping the first occurrence.
    dupes = df_cleaned["club_id"].duplicated().sum()
    if dupes:
        print(f"Dropping {dupes} duplicate club_id rows")
        df_cleaned = df_cleaned.drop_duplicates(subset="club_id", keep="first")

    if "name" in df_cleaned.columns:
        df_cleaned["cleaned_name"] = df_cleaned["name"].str.lower()

    df_cleaned = df_cleaned.sort_values(by="club_id", ascending=True)

    return df_cleaned.reset_index(drop=True)


def load_game_details(filepath: str | Path) -> pd.DataFrame:
    path = _require_file(filepath)
    df = pd.read_csv(path)

    required_columns = [
        "game_id",
        "competition_id",
        "season",
        "date",
        "home_club_id",
        "away_club_id",
        "home_club_goals",
        "away_club_goals",
        "competition_type",
    ]

    # Throw an error if a column doesn't exist to prevent missing columns later.
    _validate_columns(df, required_columns, "games")

    df_cleaned = df[required_columns].copy()

    # Remove invalid rows.
    before = len(df_cleaned)
    id_columns = ["game_id", "home_club_id", "away_club_id"]
    goal_columns = ["home_club_goals", "away_club_goals"]

    for col in id_columns + goal_columns:
        df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors="coerce")

    for col in id_columns:
        df_cleaned = df_cleaned[df_cleaned[col] > 0]
    for col in goal_columns:
        df_cleaned = df_cleaned[df_cleaned[col] >= 0]

    df_cleaned[id_columns + goal_columns] = df_cleaned[
        id_columns + goal_columns
    ].astype(int)

    print(
        f"Dropped {before - len(df_cleaned)} rows with invalid Game ID, "
        "club ID or goals"
    )

    # Normalize text columns and keep competition IDs in a consistent case.
    df_cleaned["competition_id"] = _clean_text(
        df_cleaned["competition_id"]
    ).str.upper()
    df_cleaned["competition_type"] = _clean_text(df_cleaned["competition_type"])

    # Remove rows that cannot be linked to a competition.
    before = len(df_cleaned)
    df_cleaned = df_cleaned.dropna(subset=["competition_id"])
    if before != len(df_cleaned):
        print(f"Dropped {before - len(df_cleaned)} rows with invalid competition IDs.")

    df_cleaned["season"] = pd.to_numeric(
        df_cleaned["season"], errors="coerce"
    ).astype("Int64")

    df_cleaned["date"] = pd.to_datetime(df_cleaned["date"], errors="coerce")

    # Remove duplicate games, keeping the first occurrence.
    dupes = df_cleaned["game_id"].duplicated().sum()
    if dupes:
        print(f"Dropped {dupes} duplicate rows.")
        df_cleaned = df_cleaned.drop_duplicates(subset="game_id", keep="first")

    df_cleaned = df_cleaned.sort_values(by=["date", "game_id"], ascending=True)

    return df_cleaned.reset_index(drop=True)


def load_competition_details(filepath: str | Path) -> pd.DataFrame:
    path = _require_file(filepath)
    df = pd.read_csv(path)

    required_columns = [
        "competition_id",
        "competition_code",
        "name",
        "sub_type",
        "type",
        "domestic_league_code",
    ]

    _validate_columns(df, required_columns, "competitions")

    df_cleaned = df[required_columns].copy()

    for col in required_columns:
        df_cleaned[col] = _clean_text(df_cleaned[col])

    # Use the same competition ID casing as the games dataset so they can join.
    df_cleaned["competition_id"] = df_cleaned["competition_id"].str.upper()
    df_cleaned["domestic_league_code"] = df_cleaned["domestic_league_code"].str.upper()

    # Remove rows without a usable competition ID.
    before = len(df_cleaned)
    df_cleaned = df_cleaned.dropna(subset=["competition_id"])
    if before != len(df_cleaned):
        print(f"Dropped {before - len(df_cleaned)} rows with invalid competition IDs.")

    # Remove duplicate competitions, keeping the first occurrence.
    dupes = df_cleaned["competition_id"].duplicated().sum()
    if dupes:
        print(f"Dropped {dupes} duplicate rows.")
        df_cleaned = df_cleaned.drop_duplicates(
            subset="competition_id", keep="first"
        )

    df_cleaned = df_cleaned.sort_values(by="competition_id", ascending=True)

    return df_cleaned.reset_index(drop=True)
