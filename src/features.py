"""Team-level features: goal aggregates, home/away splits, rolling form, Elo.

All features use only past matches, so there is no data leakage.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_GAMES_PATH = PROCESSED_DATA_DIR / "games_cleaned.csv"
DEFAULT_CLUBS_PATH = PROCESSED_DATA_DIR / "clubs_cleaned.csv"
DEFAULT_OUTPUT_PATH = PROCESSED_DATA_DIR / "team_features.csv"

REQUIRED_STANDINGS_COLUMNS = ["team", "played", "goals_for", "goals_against"]

REQUIRED_GAMES_COLUMNS = [
    "game_id",
    "competition_id",
    "season",
    "round",
    "date",
    "home_club_id",
    "away_club_id",
    "home_club_goals",
    "away_club_goals",
    "competition_type",
    "is_neutral",
    "confederation",
]

REQUIRED_CLUBS_COLUMNS = [
    "club_id",
    "club_code",
    "name",
    "domestic_competition_id",
]

IDENTIFIER_COLUMNS = [
    "club_id",
    "club_code",
    "name",
    "domestic_competition_id",
]

BASE_FEATURE_COLUMNS = [
    "matches_played",
    "wins",
    "draws",
    "losses",
    "points",
    "goals_for",
    "goals_against",
    "goal_difference",
    "goals_for_per_match",
    "goals_against_per_match",
    "home_matches",
    "home_goals_for",
    "home_goals_against",
    "home_goals_for_per_match",
    "home_goals_against_per_match",
    "away_matches",
    "away_goals_for",
    "away_goals_against",
    "away_goals_for_per_match",
    "away_goals_against_per_match",
]


def _read_if_path(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Return a DataFrame, reading it from disk when a path is supplied."""
    if isinstance(data, (str, Path)):
        path = Path(data)
        if not path.exists():
            raise FileNotFoundError(f"No file in {path}.")
        return pd.read_csv(path)
    return data


def _require_columns(
    df: pd.DataFrame, required_columns: list[str], dataset: str
) -> None:
    """Raise a clear error when a processed dataset is missing columns."""
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing Column(s) in {dataset}: {missing_columns}.")


def compute_league_average_goals(
    match_history: pd.DataFrame | str | Path,
) -> float:
    """Average total goals per match (both teams) from a total_goals column."""
    df = _read_if_path(match_history)

    if "total_goals" not in df.columns:
        raise ValueError("Missing Column(s) in match history: ['total_goals'].")
    if df.empty:
        raise ValueError("Match history is empty; cannot compute a league average.")

    return float(df["total_goals"].mean())


def get_attacking_strength(
    standings: pd.DataFrame | str | Path,
    league_avg: float,
) -> pd.DataFrame:
    """Per-team attacking/defensive strength relative to the league average.

    ``league_avg`` is the average total goals per match; dividing by two gives
    the per-team baseline used for the ratios.
    """
    df = _read_if_path(standings)

    missing_columns = [
        col for col in REQUIRED_STANDINGS_COLUMNS if col not in df.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing Column(s) in standings: {missing_columns}.")
    if league_avg <= 0:
        raise ValueError("league_avg must be greater than zero.")

    strengths = df[REQUIRED_STANDINGS_COLUMNS].copy()

    for col in ["played", "goals_for", "goals_against"]:
        strengths[col] = pd.to_numeric(strengths[col], errors="coerce")

    per_team_avg = league_avg / 2

    strengths["attacking_strength"] = (
        strengths["goals_for"] / strengths["played"]
    ) / per_team_avg
    strengths["defensive_strength"] = (
        strengths["goals_against"] / strengths["played"]
    ) / per_team_avg

    # Replace infinities from teams with no matches.
    strengths[["attacking_strength", "defensive_strength"]] = strengths[
        ["attacking_strength", "defensive_strength"]
    ].replace([float("inf"), float("-inf")], float("nan"))

    return strengths.sort_values(
        by="attacking_strength", ascending=False
    ).reset_index(drop=True)


# Loading and validation


def load_processed_games(path: str | Path = DEFAULT_GAMES_PATH) -> pd.DataFrame:
    """Load and validate games, sorted chronologically for the Elo engine."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No processed games file found at {path}.")

    games = pd.read_csv(path)
    _require_columns(games, REQUIRED_GAMES_COLUMNS, "games")

    games["date"] = pd.to_datetime(games["date"], errors="coerce")
    numeric_columns = [
        "game_id",
        "home_club_id",
        "away_club_id",
        "home_club_goals",
        "away_club_goals",
    ]
    for col in numeric_columns:
        games[col] = pd.to_numeric(games[col], errors="coerce")

    required_numeric = ["date"] + numeric_columns
    if games[required_numeric].isna().any().any():
        raise ValueError(
            "Games contain invalid dates, club IDs, game IDs or goal values."
        )

    integer_columns = [
        "game_id",
        "home_club_id",
        "away_club_id",
        "home_club_goals",
        "away_club_goals",
    ]
    games[integer_columns] = games[integer_columns].astype(int)

    # Venue and competition metadata used by the Elo engine.
    if not pd.api.types.is_bool_dtype(games["is_neutral"]):
        if set(games["is_neutral"].dropna().unique()) <= {0, 1}:
            games["is_neutral"] = games["is_neutral"].astype(bool)
        else:
            raise ValueError("Games contain non-boolean is_neutral values.")
    if games["is_neutral"].isna().any():
        raise ValueError("Games contain missing is_neutral values.")
    if games["round"].isna().any():
        raise ValueError("Games contain missing round values.")
    if games["confederation"].isna().any():
        raise ValueError("Games contain missing confederation values.")

    if games["game_id"].duplicated().any():
        raise ValueError("Games contain duplicate game_id values.")
    if (games["home_club_id"] == games["away_club_id"]).any():
        raise ValueError("Games contain a club playing itself.")
    if (
        (games["home_club_goals"] < 0) | (games["away_club_goals"] < 0)
    ).any():
        raise ValueError("Games contain negative goal values.")

    return games.sort_values(["date", "game_id"]).reset_index(drop=True)


def load_processed_clubs(path: str | Path = DEFAULT_CLUBS_PATH) -> pd.DataFrame:
    """Load and validate the processed clubs dataset."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No processed clubs file found at {path}.")

    clubs = pd.read_csv(path)
    _require_columns(clubs, REQUIRED_CLUBS_COLUMNS, "clubs")
    clubs["club_id"] = pd.to_numeric(clubs["club_id"], errors="coerce")

    if clubs["club_id"].isna().any():
        raise ValueError("Clubs contain invalid club_id values.")
    clubs["club_id"] = clubs["club_id"].astype(int)

    if clubs["club_id"].duplicated().any():
        raise ValueError("Clubs contain duplicate club_id values.")

    for col in ["club_code", "name", "domestic_competition_id"]:
        if clubs[col].isna().any():
            raise ValueError(f"Clubs contain missing values in {col}.")

    return clubs.sort_values("club_id").reset_index(drop=True)


# Goal aggregations and rolling windows


def _club_only_games(games: pd.DataFrame) -> pd.DataFrame:
    """Exclude national-team fixtures and rows with unknown competition types.

    ``NaN != "national_team_competition"`` is True, so null types would slip
    through a plain inequality filter; they are excluded explicitly here.
    """
    typed = games["competition_type"].notna()
    club_typed = games["competition_type"] != "national_team_competition"
    return games.loc[typed & club_typed].copy()


def _team_match_rows(games: pd.DataFrame) -> pd.DataFrame:
    """Return one row per club per match with venue and result columns."""
    home = pd.DataFrame(
        {
            "club_id": games["home_club_id"].astype(int),
            "date": games["date"],
            "game_id": games["game_id"].astype(int),
            "venue": "home",
            "goals_for": games["home_club_goals"].astype(int),
            "goals_against": games["away_club_goals"].astype(int),
        }
    )
    away = pd.DataFrame(
        {
            "club_id": games["away_club_id"].astype(int),
            "date": games["date"],
            "game_id": games["game_id"].astype(int),
            "venue": "away",
            "goals_for": games["away_club_goals"].astype(int),
            "goals_against": games["home_club_goals"].astype(int),
        }
    )

    team_matches = pd.concat([home, away], ignore_index=True)
    team_matches["result"] = np.select(
        [
            team_matches["goals_for"] > team_matches["goals_against"],
            team_matches["goals_for"] < team_matches["goals_against"],
        ],
        ["W", "L"],
        default="D",
    )
    team_matches["win"] = (team_matches["result"] == "W").astype(int)
    team_matches["draw"] = (team_matches["result"] == "D").astype(int)
    team_matches["loss"] = (team_matches["result"] == "L").astype(int)

    return team_matches.sort_values(
        ["club_id", "date", "game_id"]
    ).reset_index(drop=True)


def _safe_divide(
    numerator: pd.Series, denominator: pd.Series
) -> pd.Series:
    """Divide two series, returning zero where the denominator is zero."""
    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")
    return (numerator / denominator.replace(0, np.nan)).fillna(0.0)


def _latest_window_features(
    team_matches: pd.DataFrame, window: int
) -> pd.DataFrame:
    """Return the latest ``window`` matches per club as aggregate features."""
    latest = team_matches.groupby("club_id", group_keys=False).tail(window)
    grouped = latest.groupby("club_id")

    features = pd.DataFrame(
        {
            f"last_{window}_matches": grouped.size().astype(int),
            f"last_{window}_goals_for": grouped["goals_for"].sum().astype(int),
            f"last_{window}_goals_against": grouped["goals_against"]
            .sum()
            .astype(int),
        }
    )
    features[f"last_{window}_goals_for_per_match"] = _safe_divide(
        features[f"last_{window}_goals_for"],
        features[f"last_{window}_matches"],
    )
    features[f"last_{window}_goals_against_per_match"] = _safe_divide(
        features[f"last_{window}_goals_against"],
        features[f"last_{window}_matches"],
    )
    return features


def compute_team_goal_features(
    games: pd.DataFrame,
    rolling_windows: tuple[int, ...] | list[int] = (5, 10),
) -> pd.DataFrame:
    """Build overall, home/away and rolling goal features for every club."""
    if not rolling_windows:
        raise ValueError("At least one rolling window is required.")

    windows = sorted({int(window) for window in rolling_windows})
    if any(window < 1 for window in windows):
        raise ValueError("Rolling windows must be positive integers.")

    club_games = _club_only_games(games)
    if club_games.empty:
        raise ValueError("No club matches found in the games dataset.")

    team_matches = _team_match_rows(club_games)
    grouped = team_matches.groupby("club_id")

    overall = pd.DataFrame(
        {
            "matches_played": grouped.size().astype(int),
            "wins": grouped["win"].sum().astype(int),
            "draws": grouped["draw"].sum().astype(int),
            "losses": grouped["loss"].sum().astype(int),
            "goals_for": grouped["goals_for"].sum().astype(int),
            "goals_against": grouped["goals_against"].sum().astype(int),
        }
    )
    overall["points"] = 3 * overall["wins"] + overall["draws"]
    overall["goal_difference"] = (
        overall["goals_for"] - overall["goals_against"]
    )
    overall["goals_for_per_match"] = _safe_divide(
        overall["goals_for"], overall["matches_played"]
    )
    overall["goals_against_per_match"] = _safe_divide(
        overall["goals_against"], overall["matches_played"]
    )

    home_grouped = team_matches.loc[
        team_matches["venue"] == "home"
    ].groupby("club_id")
    home = pd.DataFrame(
        {
            "home_matches": home_grouped.size().astype(int),
            "home_goals_for": home_grouped["goals_for"].sum().astype(int),
            "home_goals_against": home_grouped["goals_against"]
            .sum()
            .astype(int),
        }
    )
    home["home_goals_for_per_match"] = _safe_divide(
        home["home_goals_for"], home["home_matches"]
    )
    home["home_goals_against_per_match"] = _safe_divide(
        home["home_goals_against"], home["home_matches"]
    )

    away_grouped = team_matches.loc[
        team_matches["venue"] == "away"
    ].groupby("club_id")
    away = pd.DataFrame(
        {
            "away_matches": away_grouped.size().astype(int),
            "away_goals_for": away_grouped["goals_for"].sum().astype(int),
            "away_goals_against": away_grouped["goals_against"]
            .sum()
            .astype(int),
        }
    )
    away["away_goals_for_per_match"] = _safe_divide(
        away["away_goals_for"], away["away_matches"]
    )
    away["away_goals_against_per_match"] = _safe_divide(
        away["away_goals_against"], away["away_matches"]
    )

    features = overall.join(home, how="outer").join(away, how="outer")
    features = features.fillna(0)

    for window in windows:
        features = features.join(
            _latest_window_features(team_matches, window), how="left"
        )
    features = features.fillna(0)

    count_columns = [
        "matches_played",
        "wins",
        "draws",
        "losses",
        "points",
        "goals_for",
        "goals_against",
        "goal_difference",
        "home_matches",
        "home_goals_for",
        "home_goals_against",
        "away_matches",
        "away_goals_for",
        "away_goals_against",
    ]
    for window in windows:
        count_columns.extend(
            [
                f"last_{window}_matches",
                f"last_{window}_goals_for",
                f"last_{window}_goals_against",
            ]
        )
    features[count_columns] = features[count_columns].astype(int)

    features.index.name = "club_id"
    return features.reset_index().sort_values("club_id").reset_index(drop=True)


# Elo rating engine


def expected_score(
    rating_a: float, rating_b: float, home_advantage: float = 0.0
) -> float:
    """Expected score for team A; home_advantage is added to A's rating."""
    return 1.0 / (
        1.0 + 10.0 ** ((rating_b - rating_a - home_advantage) / 400.0)
    )


def match_result(home_goals: int, away_goals: int) -> float:
    """Return 1.0 for a home win, 0.5 for a draw and 0.0 for an away win."""
    if home_goals > away_goals:
        return 1.0
    if home_goals < away_goals:
        return 0.0
    return 0.5


def update_elo_pair(
    home_elo: float,
    away_elo: float,
    home_goals: int,
    away_goals: int,
    k_factor: float = 20.0,
    home_advantage: float = 100.0,
) -> tuple[float, float]:
    """Return the post-match Elo ratings for a home/away pair."""
    if k_factor <= 0:
        raise ValueError("k_factor must be greater than zero.")
    if home_advantage < 0:
        raise ValueError("home_advantage cannot be negative.")

    expected_home = expected_score(home_elo, away_elo, home_advantage)
    actual_home = match_result(home_goals, away_goals)
    change = k_factor * (actual_home - expected_home)

    return home_elo + change, away_elo - change


def compute_elo_ratings(
    games: pd.DataFrame,
    k_factor: float = 20.0,
    european_k_factor: float = 40.0,
    home_advantage: float = 100.0,
    base_rating: float = 1500.0,
    return_history: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Update Elo match by match in date order from base_rating.

    European fixtures (``confederation == "europa"``) update with the larger
    ``european_k_factor`` because they are the competitions we predict;
    all other fixtures use ``k_factor``. Neutral venues (finals) update with
    no home advantage. Set return_history=True to also get pre/post ratings
    for every fixture.
    """
    if k_factor <= 0:
        raise ValueError("k_factor must be greater than zero.")
    if european_k_factor <= 0:
        raise ValueError("european_k_factor must be greater than zero.")
    if home_advantage < 0:
        raise ValueError("home_advantage cannot be negative.")
    if base_rating <= 0:
        raise ValueError("base_rating must be greater than zero.")

    club_games = _club_only_games(games).sort_values(
        ["date", "game_id"]
    ).reset_index(drop=True)

    if club_games.empty:
        raise ValueError("No club matches found; cannot calculate Elo ratings.")

    club_ids = sorted(
        set(club_games["home_club_id"]) | set(club_games["away_club_id"])
    )
    ratings = {club_id: float(base_rating) for club_id in club_ids}
    matches = {club_id: 0 for club_id in club_ids}
    history: list[dict[str, object]] = []

    for row in club_games.itertuples(index=False):
        home_club_id = int(row.home_club_id)
        away_club_id = int(row.away_club_id)

        # European matches update ratings faster; finals have no home edge.
        match_k = (
            european_k_factor
            if row.confederation == "europa"
            else k_factor
        )
        venue_advantage = 0.0 if row.is_neutral else home_advantage

        home_pre = ratings[home_club_id]
        away_pre = ratings[away_club_id]
        predicted_home = expected_score(
            home_pre, away_pre, venue_advantage
        )
        actual_home = match_result(
            int(row.home_club_goals), int(row.away_club_goals)
        )

        home_post, away_post = update_elo_pair(
            home_pre,
            away_pre,
            int(row.home_club_goals),
            int(row.away_club_goals),
            k_factor=match_k,
            home_advantage=venue_advantage,
        )
        ratings[home_club_id] = home_post
        ratings[away_club_id] = away_post
        matches[home_club_id] += 1
        matches[away_club_id] += 1

        if return_history:
            history.append(
                {
                    "game_id": int(row.game_id),
                    "date": row.date,
                    "home_club_id": home_club_id,
                    "away_club_id": away_club_id,
                    "home_goals": int(row.home_club_goals),
                    "away_goals": int(row.away_club_goals),
                    "neutral": bool(row.is_neutral),
                    "k_factor": match_k,
                    "home_elo_pre": home_pre,
                    "away_elo_pre": away_pre,
                    "home_expected": predicted_home,
                    "home_actual": actual_home,
                    "home_elo_post": home_post,
                    "away_elo_post": away_post,
                }
            )

    ratings_frame = pd.DataFrame(
        {
            "club_id": club_ids,
            "elo": [ratings[club_id] for club_id in club_ids],
            "elo_matches": [matches[club_id] for club_id in club_ids],
        }
    ).sort_values("club_id").reset_index(drop=True)

    if return_history:
        return ratings_frame, pd.DataFrame(history)

    return ratings_frame


# Merging, validation and export


def merge_team_features(
    clubs: pd.DataFrame,
    goal_features: pd.DataFrame,
    elo_features: pd.DataFrame,
) -> pd.DataFrame:
    """Join club metadata, goal features and Elo ratings into one table."""
    _require_columns(clubs, IDENTIFIER_COLUMNS, "clubs")
    _require_columns(goal_features, ["club_id"], "goal features")
    _require_columns(
        elo_features, ["club_id", "elo", "elo_matches"], "Elo features"
    )

    if clubs["club_id"].duplicated().any():
        raise ValueError("Clubs contain duplicate club_id values.")
    if goal_features["club_id"].duplicated().any():
        raise ValueError("Goal features contain duplicate club_id values.")
    if elo_features["club_id"].duplicated().any():
        raise ValueError("Elo features contain duplicate club_id values.")

    features = (
        clubs[IDENTIFIER_COLUMNS]
        .merge(
            goal_features,
            on="club_id",
            how="inner",
            validate="one_to_one",
        )
        .merge(
            elo_features,
            on="club_id",
            how="inner",
            validate="one_to_one",
        )
    )

    features = features.sort_values(
        ["elo", "club_id"], ascending=[False, True]
    ).reset_index(drop=True)
    features["elo_rank"] = np.arange(1, len(features) + 1)

    ordered_columns = IDENTIFIER_COLUMNS + ["elo", "elo_rank", "elo_matches"]
    ordered_columns += [
        column
        for column in features.columns
        if column not in ordered_columns
    ]

    return features[ordered_columns]


def build_team_features(
    games: pd.DataFrame,
    clubs: pd.DataFrame,
    rolling_windows: tuple[int, ...] | list[int] = (5, 10),
    k_factor: float = 20.0,
    european_k_factor: float = 40.0,
    home_advantage: float = 100.0,
    base_rating: float = 1500.0,
) -> pd.DataFrame:
    """Build the complete team feature table."""
    goal_features = compute_team_goal_features(games, rolling_windows)
    elo_features = compute_elo_ratings(
        games,
        k_factor=k_factor,
        european_k_factor=european_k_factor,
        home_advantage=home_advantage,
        base_rating=base_rating,
    )
    features = merge_team_features(clubs, goal_features, elo_features)
    validate_team_features(features)
    return features


def validate_team_features(features: pd.DataFrame) -> None:
    """Validate schema, numeric types, completeness and internal consistency."""
    if features.empty:
        raise ValueError("Team feature table is empty.")

    required_columns = IDENTIFIER_COLUMNS + ["elo", "elo_rank", "elo_matches"]
    required_columns += BASE_FEATURE_COLUMNS
    _require_columns(features, required_columns, "team features")

    if features["club_id"].duplicated().any():
        raise ValueError("Team features contain duplicate club_id values.")
    if features.isna().any().any():
        missing = features.columns[features.isna().any()].tolist()
        raise ValueError(f"Team features contain missing values in: {missing}.")

    numeric_columns = ["elo", "elo_rank", "elo_matches"] + BASE_FEATURE_COLUMNS
    rolling_windows = sorted(
        {
            int(column.split("_")[1])
            for column in features.columns
            if column.startswith("last_") and column.endswith("_matches")
        }
    )
    for window in rolling_windows:
        numeric_columns.extend(
            [
                f"last_{window}_matches",
                f"last_{window}_goals_for",
                f"last_{window}_goals_against",
                f"last_{window}_goals_for_per_match",
                f"last_{window}_goals_against_per_match",
            ]
        )

    non_numeric = [
        column
        for column in numeric_columns
        if not pd.api.types.is_numeric_dtype(features[column])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric feature columns: {non_numeric}.")

    if (features["matches_played"] <= 0).any():
        raise ValueError("Every club must have at least one match.")
    if (features["elo"] <= 0).any():
        raise ValueError("Elo ratings must be positive.")
    if not features["elo"].is_monotonic_decreasing:
        raise ValueError("Team features must be sorted by descending Elo.")
    if features["elo_rank"].tolist() != list(range(1, len(features) + 1)):
        raise ValueError("elo_rank must run from 1 to the number of clubs.")

    checks = {
        "matches_played = home_matches + away_matches": np.isclose(
            features["matches_played"],
            features["home_matches"] + features["away_matches"],
        ),
        "wins + draws + losses = matches_played": np.isclose(
            features["wins"] + features["draws"] + features["losses"],
            features["matches_played"],
        ),
        "points = 3 * wins + draws": np.isclose(
            features["points"], 3 * features["wins"] + features["draws"]
        ),
        "goals_for = home_goals_for + away_goals_for": np.isclose(
            features["goals_for"],
            features["home_goals_for"] + features["away_goals_for"],
        ),
        "goals_against = home_goals_against + away_goals_against": np.isclose(
            features["goals_against"],
            features["home_goals_against"] + features["away_goals_against"],
        ),
        "goal_difference = goals_for - goals_against": np.isclose(
            features["goal_difference"],
            features["goals_for"] - features["goals_against"],
        ),
        "goals_for_per_match": np.allclose(
            features["goals_for_per_match"],
            _safe_divide(features["goals_for"], features["matches_played"]),
        ),
        "goals_against_per_match": np.allclose(
            features["goals_against_per_match"],
            _safe_divide(
                features["goals_against"], features["matches_played"]
            ),
        ),
        "home_goals_for_per_match": np.allclose(
            features["home_goals_for_per_match"],
            _safe_divide(features["home_goals_for"], features["home_matches"]),
        ),
        "home_goals_against_per_match": np.allclose(
            features["home_goals_against_per_match"],
            _safe_divide(
                features["home_goals_against"], features["home_matches"]
            ),
        ),
        "away_goals_for_per_match": np.allclose(
            features["away_goals_for_per_match"],
            _safe_divide(features["away_goals_for"], features["away_matches"]),
        ),
        "away_goals_against_per_match": np.allclose(
            features["away_goals_against_per_match"],
            _safe_divide(
                features["away_goals_against"], features["away_matches"]
            ),
        ),
        "elo_matches = matches_played": np.isclose(
            features["elo_matches"], features["matches_played"]
        ),
    }

    for window in rolling_windows:
        checks[f"last_{window}_matches"] = np.isclose(
            features[f"last_{window}_matches"],
            np.minimum(features["matches_played"], window),
        )
        checks[f"last_{window}_goals_for_per_match"] = np.allclose(
            features[f"last_{window}_goals_for_per_match"],
            _safe_divide(
                features[f"last_{window}_goals_for"],
                features[f"last_{window}_matches"],
            ),
        )
        checks[f"last_{window}_goals_against_per_match"] = np.allclose(
            features[f"last_{window}_goals_against_per_match"],
            _safe_divide(
                features[f"last_{window}_goals_against"],
                features[f"last_{window}_matches"],
            ),
        )

    failures = []
    for name, passed in checks.items():
        if isinstance(passed, (bool, np.bool_)):
            is_valid = bool(passed)
        else:
            is_valid = bool(np.asarray(passed).all())
        if not is_valid:
            failures.append(name)
    if failures:
        raise ValueError(f"Feature consistency checks failed: {failures}.")


def export_team_features(
    features: pd.DataFrame,
    path: str | Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Validate and export the engineered features to CSV."""
    validate_team_features(features)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(path, index=False, encoding="utf-8")
    return path


def run_feature_pipeline(
    games_path: str | Path = DEFAULT_GAMES_PATH,
    clubs_path: str | Path = DEFAULT_CLUBS_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    rolling_windows: tuple[int, ...] | list[int] = (5, 10),
    k_factor: float = 20.0,
    european_k_factor: float = 40.0,
    home_advantage: float = 100.0,
    base_rating: float = 1500.0,
) -> tuple[pd.DataFrame, Path]:
    """Load processed data, build features and export the team feature CSV."""
    games = load_processed_games(games_path)
    clubs = load_processed_clubs(clubs_path)
    features = build_team_features(
        games,
        clubs,
        rolling_windows=rolling_windows,
        k_factor=k_factor,
        european_k_factor=european_k_factor,
        home_advantage=home_advantage,
        base_rating=base_rating,
    )
    output_path = export_team_features(features, output_path)
    return features, output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build team-level goal, home/away, rolling-form and Elo features "
            "from the processed games and clubs datasets."
        )
    )
    parser.add_argument(
        "--games",
        default=str(DEFAULT_GAMES_PATH),
        help="Path to games_cleaned.csv.",
    )
    parser.add_argument(
        "--clubs",
        default=str(DEFAULT_CLUBS_PATH),
        help="Path to clubs_cleaned.csv.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Path for team_features.csv.",
    )
    parser.add_argument(
        "--rolling-windows",
        nargs="+",
        type=int,
        default=[5, 10],
        help="Rolling windows in matches (default: 5 10).",
    )
    parser.add_argument(
        "--k-factor",
        type=float,
        default=20.0,
        help="Elo K-factor for non-European matches (default: 20).",
    )
    parser.add_argument(
        "--european-k-factor",
        type=float,
        default=40.0,
        help="Elo K-factor for European matches (default: 40).",
    )
    parser.add_argument(
        "--home-advantage",
        type=float,
        default=100.0,
        help="Elo home advantage in rating points (default: 100).",
    )
    parser.add_argument(
        "--base-rating",
        type=float,
        default=1500.0,
        help="Initial Elo rating for every club (default: 1500).",
    )
    args = parser.parse_args(argv)

    features, output_path = run_feature_pipeline(
        games_path=args.games,
        clubs_path=args.clubs,
        output_path=args.output,
        rolling_windows=args.rolling_windows,
        k_factor=args.k_factor,
        european_k_factor=args.european_k_factor,
        home_advantage=args.home_advantage,
        base_rating=args.base_rating,
    )

    print(
        f"Built {len(features):,} team feature rows "
        f"with {len(features.columns):,} columns."
    )
    print(f"Rolling windows: {sorted(set(args.rolling_windows))}")
    print(
        f"Elo parameters: K={args.k_factor:g} (non-European), "
        f"K={args.european_k_factor:g} (European), "
        f"home advantage={args.home_advantage:g}, "
        f"base rating={args.base_rating:g}"
    )
    preview_columns = [
        "elo_rank",
        "club_id",
        "elo",
        "matches_played",
        "goals_for",
        "goals_against",
    ]
    print("\nTop 10 clubs by Elo:")
    print(features[preview_columns].head(10).to_string(index=False))
    print(f"\nWrote {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
