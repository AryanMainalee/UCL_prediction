"""Unit tests for the opponent-adjusted Poisson model."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.poisson_model import fit_poisson_model

HOME_EFFECT = 0.2


def _synthetic_games(
    n_clubs: int = 12, n_matches: int = 800, seed: int = 7
) -> pd.DataFrame:
    """Simulated matches with known attack/defence structure."""
    rng = np.random.default_rng(seed)
    attack = rng.normal(0.0, 0.3, n_clubs)
    defence = rng.normal(0.0, 0.3, n_clubs)

    rows = []
    for k in range(n_matches):
        home, away = rng.choice(n_clubs, size=2, replace=False)
        lambda_home = np.exp(0.2 + HOME_EFFECT + attack[home] + defence[away])
        lambda_away = np.exp(0.2 + attack[away] + defence[home])
        rows.append(
            {
                "game_id": k + 1,
                "date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=k % 500),
                "home_club_id": int(home) + 1,
                "away_club_id": int(away) + 1,
                "home_club_goals": int(rng.poisson(lambda_home)),
                "away_club_goals": int(rng.poisson(lambda_away)),
                "is_neutral": False,
            }
        )
    return pd.DataFrame(rows)


def test_recovers_structure_from_synthetic_data() -> None:
    """Attack/defence ordering and the home effect are recoverable."""
    rng = np.random.default_rng(7)
    true_attack = rng.normal(0.0, 0.3, 12)
    games = _synthetic_games()
    model = fit_poisson_model(games)

    fitted = model.attack.sort_values(ascending=False).index.to_numpy() - 1
    expected = np.argsort(true_attack)[::-1]
    # Top-4 overlap must be strong for this signal-to-noise ratio.
    overlap = len(set(fitted[:4]) & set(expected[:4]))
    assert overlap >= 3, (fitted[:4], expected[:4])
    assert 0.05 < model.home_effect < 0.4, model.home_effect


def test_neutral_removes_exactly_the_home_effect() -> None:
    """lambda_home(neutral) equals lambda_home(home) / exp(home_effect)."""
    model = fit_poisson_model(_synthetic_games())
    home_id, away_id = 1, 2
    with_home = model.expected_goals(home_id, away_id, neutral=False)
    without_home = model.expected_goals(home_id, away_id, neutral=True)
    assert np.isclose(
        without_home[0] * np.exp(model.home_effect), with_home[0]
    )
    assert without_home[1] == with_home[1]


def test_effects_are_centred() -> None:
    """Attack and defence scales average to zero after the fit."""
    model = fit_poisson_model(_synthetic_games())
    assert abs(model.attack.mean()) < 1e-12
    assert abs(model.defence.mean()) < 1e-12


def test_fit_is_deterministic() -> None:
    """Two identical fits return bit-identical parameters."""
    games = _synthetic_games()
    first = fit_poisson_model(games)
    second = fit_poisson_model(games)
    assert first.intercept == second.intercept
    assert first.home_effect == second.home_effect
    assert first.attack.equals(second.attack)
    assert first.defence.equals(second.defence)


def test_shrinkage_keeps_small_samples_near_zero() -> None:
    """A club with few matches is pulled harder toward the league rate."""
    rows = []
    game_id = 0
    # A fixed cast: club 1 plays only 4 matches, club 2 plays 120; both
    # score at exactly the same observed rate against the same opponents.
    for club, n_matches in ((1, 4), (2, 120)):
        for _ in range(n_matches):
            game_id += 1
            rows.append(
                {
                    "game_id": game_id,
                    "date": pd.Timestamp("2020-01-01")
                    + pd.Timedelta(days=game_id),
                    "home_club_id": club,
                    "away_club_id": 3,
                    "home_club_goals": 2,
                    "away_club_goals": 1,
                    "is_neutral": False,
                }
            )
    # Give the league some neutral background so the fit is well posed.
    rng = np.random.default_rng(3)
    for _ in range(400):
        game_id += 1
        home, away = int(rng.integers(4, 15)), int(rng.integers(4, 15))
        if home == away:
            away = away + 1 if away < 14 else away - 1
        rows.append(
            {
                "game_id": game_id,
                "date": pd.Timestamp("2020-01-01")
                + pd.Timedelta(days=game_id % 400),
                "home_club_id": home,
                "away_club_id": away,
                "home_club_goals": int(rng.poisson(1.5)),
                "away_club_goals": int(rng.poisson(1.1)),
                "is_neutral": False,
            }
        )
    model = fit_poisson_model(pd.DataFrame(rows))
    small = abs(model.attack.loc[1])
    large = abs(model.attack.loc[2])
    assert small < large, (small, large)


def test_cutoff_excludes_later_matches() -> None:
    """A club debuting after the cutoff is unknown to the model."""
    rng = np.random.default_rng(5)
    rows = []
    game_id = 0
    # Clubs 1-6 play in January; club 7 debuts only in February.
    for day in range(30):
        for _ in range(5):
            game_id += 1
            home, away = rng.choice([1, 2, 3, 4, 5, 6], 2, replace=False)
            rows.append(
                {
                    "game_id": game_id,
                    "date": pd.Timestamp("2020-01-01")
                    + pd.Timedelta(days=day),
                    "home_club_id": int(home),
                    "away_club_id": int(away),
                    "home_club_goals": int(rng.poisson(1.5)),
                    "away_club_goals": int(rng.poisson(1.1)),
                    "is_neutral": False,
                }
            )
    for _ in range(10):
        game_id += 1
        rows.append(
            {
                "game_id": game_id,
                "date": pd.Timestamp("2020-02-01"),
                "home_club_id": 7,
                "away_club_id": 1,
                "home_club_goals": 1,
                "away_club_goals": 1,
                "is_neutral": False,
            }
        )
    games = pd.DataFrame(rows)
    model = fit_poisson_model(games, cutoff_date="2020-01-20")
    assert 7 not in model.attack.index
    assert model.n_matches == 95  # 19 days x 5 matches before the cutoff
    model.expected_goals(1, 2)  # known clubs still work
    try:
        model.expected_goals(7, 1)
    except ValueError as exc:
        assert "not in the model's training window" in str(exc)
    else:
        raise AssertionError("club after the cutoff should be unknown")


def test_invalid_inputs_raise() -> None:
    """Bad hyperparameters and malformed data raise clear errors."""
    games = _synthetic_games(n_matches=50)
    for kwargs in ({"ridge": -1.0}, {"half_life_days": 0.0}):
        try:
            fit_poisson_model(games, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{kwargs} should raise")

    try:
        fit_poisson_model(games.iloc[0:0])
    except ValueError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("empty data should raise")

    missing = games.drop(columns=["is_neutral"])
    try:
        fit_poisson_model(missing)
    except ValueError as exc:
        assert "is_neutral" in str(exc)
    else:
        raise AssertionError("missing column should raise")

    model = fit_poisson_model(games)
    for home_id, away_id in ((1, 1), (999, 1)):
        try:
            model.expected_goals(home_id, away_id)
        except ValueError:
            pass
        else:
            raise AssertionError("bad fixture should raise")
