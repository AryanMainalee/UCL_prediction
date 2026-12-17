"""Unit tests for the probability engine's by-construction properties.

These check mathematical guarantees of the formulas (normalisation, the
home-advantage split, shrinkage), not empirical model quality; empirical
validation lives in ``src/backtest.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.probability_engine import (
    compute_team_strengths,
    estimate_expected_goals,
    fit_dixon_coles_rho,
    outcome_probabilities,
    predict_match,
    scoreline_probability_matrix,
    validate_scoreline_matrix,
)


def _features() -> pd.DataFrame:
    """A tiny fabricated feature table with unequal sample sizes."""
    return pd.DataFrame(
        {
            "club_id": [1, 2, 3],
            "matches_played": [10, 40, 100],
            "goals_for": [20, 40, 100],
            "goals_against": [10, 50, 200],
            "home_matches": [5, 20, 50],
            "home_goals_for": [12, 22, 55],
            "away_matches": [5, 20, 50],
            "away_goals_for": [8, 18, 45],
        }
    )


def test_strength_scales_average_one_without_shrinkage() -> None:
    """Without shrinkage both scales average to exactly 1.0 by construction."""
    features = _features()
    strengths = compute_team_strengths(features, shrink_matches=0)
    weights = features["matches_played"].to_numpy()
    attack = np.average(strengths["attack_strength"], weights=weights)
    defense = np.average(strengths["defense_strength"], weights=weights)
    assert np.isclose(attack, 1.0, rtol=1e-12), attack
    assert np.isclose(defense, 1.0, rtol=1e-12), defense


def test_shrinkage_pulls_small_samples_toward_one() -> None:
    """Pseudo-matches move a tiny-sample club's strength toward 1.0."""
    raw = compute_team_strengths(_features(), shrink_matches=0).set_index(
        "club_id"
    )
    shrunk = compute_team_strengths(_features(), shrink_matches=30).set_index(
        "club_id"
    )
    raw_deviation = abs(raw.loc[1, "attack_strength"] - 1.0)
    shrunk_deviation = abs(shrunk.loc[1, "attack_strength"] - 1.0)
    assert shrunk_deviation < raw_deviation, (raw_deviation, shrunk_deviation)


def test_home_advantage_split_preserves_total() -> None:
    """The sqrt split keeps the goal total and sets the home/away ratio."""
    baseline, advantage = 1.4, 1.3
    lambda_home, lambda_away = estimate_expected_goals(
        1.0, 1.0, 1.0, 1.0, baseline, advantage
    )
    assert np.isclose(lambda_home * lambda_away, baseline**2)
    assert np.isclose(lambda_home / lambda_away, advantage)


def test_neutral_switches_home_advantage_off() -> None:
    """A neutral fixture drops the factor but keeps the goal total."""
    features = _features()
    with_advantage = predict_match(features, 1, 2)
    neutral = predict_match(features, 1, 2, neutral=True)

    assert neutral["home_advantage"] == 1.0
    ratio_with = with_advantage["lambda_home"] / with_advantage["lambda_away"]
    ratio_neutral = neutral["lambda_home"] / neutral["lambda_away"]
    assert np.isclose(
        ratio_with / ratio_neutral, with_advantage["home_advantage"]
    )
    assert np.isclose(
        with_advantage["lambda_home"] * with_advantage["lambda_away"],
        neutral["lambda_home"] * neutral["lambda_away"],
    )


def test_scoreline_matrix_normalises() -> None:
    """Matrices sum to one and stay non-negative, even for extreme lambdas."""
    for lambda_home, lambda_away in [(1.2, 0.9), (0.0, 5.0), (30.0, 25.0)]:
        matrix = scoreline_probability_matrix(
            lambda_home, lambda_away, max_goals=40
        )
        validate_scoreline_matrix(matrix)
        assert (matrix >= 0).all()


def test_outcome_probabilities_split_the_matrix() -> None:
    """Home/draw/away are the lower/diagonal/upper triangle sums."""
    matrix = scoreline_probability_matrix(1.5, 1.1)
    outcomes = outcome_probabilities(matrix)
    assert np.isclose(sum(outcomes.values()), 1.0)
    assert np.isclose(outcomes["draw"], np.trace(matrix))
    assert np.isclose(outcomes["home"], np.tril(matrix, k=-1).sum())
    assert np.isclose(outcomes["away"], np.triu(matrix, k=1).sum())


def test_dixon_coles_moves_mass_to_low_scores() -> None:
    """DC raises 0-0 and 1-1, lowers 0-1 and 1-0, keeps validity."""
    plain = scoreline_probability_matrix(1.3, 1.0)
    corrected = scoreline_probability_matrix(1.3, 1.0, dixon_coles=True)
    assert corrected[0, 0] > plain[0, 0]
    assert corrected[1, 1] > plain[1, 1]
    assert corrected[0, 1] < plain[0, 1]
    assert corrected[1, 0] < plain[1, 0]
    validate_scoreline_matrix(corrected)


def test_rho_fit_recovers_zero_on_independent_data() -> None:
    """Independent Poisson scorelines imply rho near zero."""
    rng = np.random.default_rng(11)
    home_goals = rng.poisson(1.4, 40_000)
    away_goals = rng.poisson(1.2, 40_000)
    rho = fit_dixon_coles_rho(
        np.full(40_000, 1.4),
        np.full(40_000, 1.2),
        home_goals,
        away_goals,
    )
    assert abs(rho) <= 0.05, rho


def test_predict_match_rejects_bad_fixtures() -> None:
    """Self-play and unknown clubs raise clear errors."""
    features = _features()
    try:
        predict_match(features, 1, 1)
    except ValueError as exc:
        assert "itself" in str(exc)
    else:
        raise AssertionError("self-play should raise")

    try:
        predict_match(features, 999, 2)
    except ValueError as exc:
        assert "Unknown home_club_id" in str(exc)
    else:
        raise AssertionError("unknown club should raise")
