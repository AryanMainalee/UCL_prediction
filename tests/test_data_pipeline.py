"""Unit tests for the data filters and the Elo venue/K rules."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (
    ALLOWED_COMPETITION_TYPES,
    NEUTRAL_ROUNDS,
    load_game_details,
)
from src.features import (
    REQUIRED_GAMES_COLUMNS,
    _club_only_games,
    compute_elo_ratings,
    load_processed_games,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_GAMES = PROJECT_ROOT / "data" / "raw" / "games.csv"
RAW_COMPETITIONS = PROJECT_ROOT / "data" / "raw" / "competitions.csv"
PROCESSED_CLUBS = PROJECT_ROOT / "data" / "processed" / "clubs_cleaned.csv"


def _tiny_games(**overrides: object) -> pd.DataFrame:
    """Two valid club matches with all required columns."""
    frame = pd.DataFrame(
        {
            "game_id": [1, 2],
            "competition_id": ["BL1", "CL"],
            "season": [2020, 2020],
            "round": ["1. Matchday", "Final"],
            "date": ["2020-09-01", "2020-09-02"],
            "home_club_id": [1, 2],
            "away_club_id": [2, 3],
            "home_club_goals": [2, 1],
            "away_club_goals": [1, 1],
            "competition_type": ["domestic_league", "international_cup"],
            "is_neutral": [False, True],
            "confederation": ["europa", "europa"],
        }
    )
    for column, value in overrides.items():
        frame[column] = value
    return frame


def test_loader_filters_real_data() -> None:
    """Filtered games: no nulls, known clubs only, balanced goal totals."""
    if not RAW_GAMES.exists():
        print("  (raw games missing; skipped)")
        return
    games = load_game_details(
        RAW_GAMES,
        competitions_filepath=RAW_COMPETITIONS,
        clubs_filepath=PROCESSED_CLUBS,
    )
    assert games.notna().all().all()
    assert pd.to_datetime(games["date"], errors="coerce").notna().all()
    assert set(games["competition_type"]) <= ALLOWED_COMPETITION_TYPES
    assert games["confederation"].notna().all()

    neutral_rounds = games.loc[games["is_neutral"], "round"].str.casefold()
    assert set(neutral_rounds) <= NEUTRAL_ROUNDS

    club_ids = set(pd.read_csv(PROCESSED_CLUBS)["club_id"])
    assert games["home_club_id"].isin(club_ids).all()
    assert games["away_club_id"].isin(club_ids).all()

    # Every goal is scored by one known club and conceded by another.
    scored = games["home_club_goals"].sum() + games["away_club_goals"].sum()
    conceded = games["away_club_goals"].sum() + games["home_club_goals"].sum()
    assert scored == conceded


def test_club_only_games_excludes_unknown_types() -> None:
    """Null competition types must not slip through the inequality."""
    games = _tiny_games()
    national = games.iloc[[0]].copy()
    national["competition_type"] = "national_team_competition"
    unknown = games.iloc[[0]].copy()
    unknown["competition_type"] = np.nan
    combined = pd.concat([games, national, unknown], ignore_index=True)

    kept = _club_only_games(combined)
    assert len(kept) == 2
    assert kept["competition_type"].notna().all()
    assert (kept["competition_type"] != "national_team_competition").all()


def test_elo_neutral_removes_home_advantage() -> None:
    """A neutral match starts from an even expected score."""
    games = _tiny_games().iloc[[0]].copy()
    games["is_neutral"] = True

    _, history = compute_elo_ratings(games, return_history=True)
    assert history.loc[0, "home_expected"] == 0.5
    # K=40 (European) x (1.0 actual - 0.5 expected) = 20 rating points.
    assert np.isclose(
        history.loc[0, "home_elo_post"] - history.loc[0, "home_elo_pre"], 20.0
    )
    assert bool(history.loc[0, "neutral"])


def test_elo_european_matches_update_twice_as_fast() -> None:
    """The same European match moves ratings 40/20 = 2x a non-European one."""
    base = _tiny_games().iloc[[0]].copy()
    base["is_neutral"] = False

    european = base.copy()
    european["confederation"] = "europa"
    other = base.copy()
    other["confederation"] = "amerika"

    _, euro_history = compute_elo_ratings(european, return_history=True)
    _, other_history = compute_elo_ratings(other, return_history=True)

    euro_change = (
        euro_history.loc[0, "home_elo_post"] - euro_history.loc[0, "home_elo_pre"]
    )
    other_change = (
        other_history.loc[0, "home_elo_post"]
        - other_history.loc[0, "home_elo_pre"]
    )
    assert np.isclose(euro_change / other_change, 2.0)
    assert euro_history.loc[0, "k_factor"] == 40.0
    assert other_history.loc[0, "k_factor"] == 20.0


def _write_games_csv(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def test_load_processed_games_validates_new_columns() -> None:
    """Missing or malformed venue metadata is rejected with a clear error."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        valid = _write_games_csv(_tiny_games(), tmp_path / "valid.csv")
        loaded = load_processed_games(valid)
        assert loaded["is_neutral"].dtype == bool
        assert set(REQUIRED_GAMES_COLUMNS) <= set(loaded.columns)

        missing = _tiny_games().drop(columns=["is_neutral"])
        try:
            load_processed_games(_write_games_csv(missing, tmp_path / "m.csv"))
        except ValueError as exc:
            assert "is_neutral" in str(exc)
        else:
            raise AssertionError("missing is_neutral should raise")

        malformed = _tiny_games(is_neutral=["maybe", "perhaps"])
        try:
            load_processed_games(_write_games_csv(malformed, tmp_path / "b.csv"))
        except ValueError as exc:
            assert "non-boolean" in str(exc)
        else:
            raise AssertionError("non-boolean is_neutral should raise")

        missing_conf = _tiny_games(confederation=["europa", None])
        try:
            load_processed_games(
                _write_games_csv(missing_conf, tmp_path / "c.csv")
            )
        except ValueError as exc:
            assert "confederation" in str(exc)
        else:
            raise AssertionError("missing confederation should raise")
