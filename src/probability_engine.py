"""Match probability engine: expected goals, scoreline matrix and 1X2 odds.

Consumes the team feature table built by ``src/features.py`` to estimate each
side's expected goals (lambda), then builds a Poisson scoreline probability
matrix with an optional Dixon-Coles correction and derives the match outcome
probabilities from it.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.poisson_model import (
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_RIDGE,
    PoissonStrengthModel,
    fit_poisson_model,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FEATURES_PATH = (
    PROJECT_ROOT / "data" / "processed" / "team_features.csv"
)
DEFAULT_GAMES_PATH = PROJECT_ROOT / "data" / "processed" / "games_cleaned.csv"

DEFAULT_MAX_GOALS = 10
DEFAULT_RHO = -0.13
# Pseudo-matches pulling per-team rates toward the league rate.
DEFAULT_SHRINK_MATCHES = 30.0

REQUIRED_STRENGTH_COLUMNS = [
    "club_id",
    "matches_played",
    "goals_for",
    "goals_against",
]

REQUIRED_VENUE_COLUMNS = [
    "home_matches",
    "home_goals_for",
    "away_matches",
    "away_goals_for",
]


class MatchPrediction(TypedDict):
    """Expected goals, 1X2 odds and scoreline matrix for one fixture."""

    home_club_id: int
    away_club_id: int
    league_baseline: float
    home_advantage: float
    lambda_home: float
    lambda_away: float
    home: float
    draw: float
    away: float
    scoreline_matrix: np.ndarray


# Input validation helpers


def _finite_float(value: float, name: str) -> float:
    """Return value as a finite float or raise a clear error."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {value!r}.") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number!r}.")
    return number


def _positive_float(value: float, name: str) -> float:
    """Return a finite float that must be greater than zero."""
    number = _finite_float(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be greater than zero, got {number:g}.")
    return number


def _non_negative_float(value: float, name: str) -> float:
    """Return a finite float that must be zero or greater."""
    number = _finite_float(value, name)
    if number < 0:
        raise ValueError(f"{name} cannot be negative, got {number:g}.")
    return number


def _club_id(value: int, name: str) -> int:
    """Return a club id as a clean int, rejecting non-integral values."""
    number = _finite_float(value, name)
    if not number.is_integer():
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    return int(number)


def _max_goals(value: int) -> int:
    """Return a valid goal-grid size between 0 and 100."""
    try:
        grid = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"max_goals must be an integer, got {value!r}.") from exc
    if grid != value:
        raise ValueError(f"max_goals must be an integer, got {value!r}.")
    if not 0 <= grid <= 100:
        raise ValueError(f"max_goals must be between 0 and 100, got {grid}.")
    return grid


def _require_columns(
    df: pd.DataFrame, required_columns: list[str], dataset: str
) -> None:
    """Raise a clear error when a dataset is missing columns."""
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing Column(s) in {dataset}: {missing_columns}.")


def _coerce_numeric(
    df: pd.DataFrame, required_columns: list[str], dataset: str
) -> pd.DataFrame:
    """Return a copy with the required columns coerced to finite numbers."""
    _require_columns(df, required_columns, dataset)
    cleaned = df.copy()
    for col in required_columns:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        if cleaned[col].isna().any():
            raise ValueError(f"{dataset} contain invalid values in {col}.")
        if not np.isfinite(cleaned[col].to_numpy(dtype=float)).all():
            raise ValueError(f"{dataset} contain non-finite values in {col}.")
    return cleaned


# Strengths from the feature table


def _league_rate(features: pd.DataFrame, column: str) -> float:
    """Average goals per team per match for one goals column."""
    if features.empty:
        raise ValueError("Team feature table is empty.")
    df = _coerce_numeric(features, ["matches_played", column], "team features")

    total_matches = float(df["matches_played"].sum())
    if total_matches <= 0:
        raise ValueError("Team features contain no matches.")

    rate = float(df[column].sum()) / total_matches
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError(f"League {column} rate must be positive and finite.")
    return rate


def compute_league_baseline(features: pd.DataFrame) -> float:
    """Average goals scored per team per match (the Poisson baseline)."""
    return _league_rate(features, "goals_for")


def compute_home_advantage(features: pd.DataFrame) -> float:
    """Home goals per match divided by away goals per match.

    ``estimate_expected_goals`` splits this ratio across both sides.
    """
    if features.empty:
        raise ValueError("Team feature table is empty.")
    df = _coerce_numeric(features, REQUIRED_VENUE_COLUMNS, "team features")

    home_matches = float(df["home_matches"].sum())
    away_matches = float(df["away_matches"].sum())
    if home_matches <= 0 or away_matches <= 0:
        raise ValueError("Not enough home/away matches for home advantage.")

    home_rate = float(df["home_goals_for"].sum()) / home_matches
    away_rate = float(df["away_goals_for"].sum()) / away_matches
    if away_rate <= 0:
        raise ValueError("Away scoring rate must be positive.")

    return _positive_float(home_rate / away_rate, "home advantage factor")


def compute_team_strengths(
    features: pd.DataFrame,
    shrink_matches: float = DEFAULT_SHRINK_MATCHES,
) -> pd.DataFrame:
    """Attack and defence strengths relative to their league rates.

    Per-team rates are shrunk toward the league rate with the pseudo-match
    formula ``(goals + shrink_matches * rate) / (matches + shrink_matches)``
    so tiny-sample clubs are pulled toward 1.0 instead of running away.
    With ``shrink_matches=0`` both scales average to exactly 1.0, otherwise
    they average near 1.0. A higher defence strength means more goals
    conceded.
    """
    shrink_matches = float(shrink_matches)
    if not np.isfinite(shrink_matches) or shrink_matches < 0:
        raise ValueError(
            f"shrink_matches must be non-negative, got {shrink_matches!r}."
        )
    if features.empty:
        raise ValueError("Team feature table is empty.")
    strengths = _coerce_numeric(
        features, REQUIRED_STRENGTH_COLUMNS, "team features"
    )

    if strengths["club_id"].duplicated().any():
        raise ValueError("Team features contain duplicate club_id values.")
    if (strengths["club_id"] % 1 != 0).any():
        raise ValueError("club_id values must be integers.")
    if (strengths["matches_played"] <= 0).any():
        raise ValueError("Every club must have at least one match.")
    goal_columns = ["goals_for", "goals_against"]
    if (strengths[goal_columns] < 0).any().any():
        raise ValueError("Goals cannot be negative.")

    scoring_rate = compute_league_baseline(strengths)
    concession_rate = _league_rate(strengths, "goals_against")
    matches = strengths["matches_played"]
    shrunk_for = (
        strengths["goals_for"] + shrink_matches * scoring_rate
    ) / (matches + shrink_matches)
    shrunk_against = (
        strengths["goals_against"] + shrink_matches * concession_rate
    ) / (matches + shrink_matches)

    table = pd.DataFrame(
        {
            "club_id": strengths["club_id"].astype(int),
            "attack_strength": shrunk_for / scoring_rate,
            "defense_strength": shrunk_against / concession_rate,
        }
    )
    value_columns = ["attack_strength", "defense_strength"]
    if not np.isfinite(table[value_columns].to_numpy()).all():
        raise ValueError("Team strengths must be finite numbers.")
    return table.sort_values("club_id").reset_index(drop=True)


def estimate_expected_goals(
    home_attack: float,
    home_defense: float,
    away_attack: float,
    away_defense: float,
    league_baseline: float,
    home_advantage: float = 1.0,
) -> tuple[float, float]:
    """Return the expected goals (lambda) for the home and away side.

    lambda_home = baseline * home attack * away defence * sqrt(advantage)
    lambda_away = baseline * away attack * home defence / sqrt(advantage)

    The advantage factor is split across both sides, so it changes the
    home/away ratio without inflating the expected goal total.
    """
    baseline = _positive_float(league_baseline, "league_baseline")
    advantage = _positive_float(home_advantage, "home_advantage")
    home_attack = _non_negative_float(home_attack, "home_attack")
    home_defense = _non_negative_float(home_defense, "home_defense")
    away_attack = _non_negative_float(away_attack, "away_attack")
    away_defense = _non_negative_float(away_defense, "away_defense")

    split = float(np.sqrt(advantage))
    lambda_home = baseline * home_attack * away_defense * split
    lambda_away = baseline * away_attack * home_defense / split

    lambdas = {"lambda_home": lambda_home, "lambda_away": lambda_away}
    for name, value in lambdas.items():
        if not np.isfinite(value):
            raise ValueError(f"{name} overflowed; check the input strengths.")
    return lambda_home, lambda_away


# Scoreline probabilities


def _poisson_pmf_grid(lam: float, max_goals: int) -> np.ndarray:
    """Poisson probabilities for 0..max_goals goals, scaled to sum to one.

    Scaling in log space keeps very small probabilities from underflowing.
    """
    goals = np.arange(max_goals + 1)
    log_pmf = poisson.logpmf(goals, lam)
    peak = float(np.max(log_pmf))
    if not np.isfinite(peak):
        raise ValueError(f"lambda={lam:g} is too large for a Poisson grid.")

    weights = np.exp(log_pmf - peak)
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"lambda={lam:g} produced an invalid Poisson grid.")
    return weights / total


def _dixon_coles_tau(
    lambda_home: float, lambda_away: float, rho: float, max_goals: int
) -> np.ndarray:
    """Low-score correlation weights for the 0-0, 0-1, 1-0 and 1-1 cells."""
    grid = np.arange(max_goals + 1)
    home_goals = grid[:, None]
    away_goals = grid[None, :]

    tau = np.ones((max_goals + 1, max_goals + 1), dtype=float)
    tau = np.where(
        (home_goals == 0) & (away_goals == 0),
        1.0 - lambda_home * lambda_away * rho,
        tau,
    )
    tau = np.where(
        (home_goals == 0) & (away_goals == 1), 1.0 + lambda_home * rho, tau
    )
    tau = np.where(
        (home_goals == 1) & (away_goals == 0), 1.0 + lambda_away * rho, tau
    )
    tau = np.where((home_goals == 1) & (away_goals == 1), 1.0 - rho, tau)
    return tau


def scoreline_probability_matrix(
    lambda_home: float,
    lambda_away: float,
    max_goals: int = DEFAULT_MAX_GOALS,
    dixon_coles: bool = False,
    rho: float = DEFAULT_RHO,
) -> np.ndarray:
    """Return P(home scores i, away scores j) for i, j in 0..max_goals.

    The outer product of both Poisson PMFs is renormalised over the grid, so
    the matrix sums to one even when the expected goals are extreme.
    """
    lambda_home = _non_negative_float(lambda_home, "lambda_home")
    lambda_away = _non_negative_float(lambda_away, "lambda_away")
    max_goals = _max_goals(max_goals)
    if not isinstance(dixon_coles, (bool, np.bool_)):
        raise ValueError(f"dixon_coles must be a boolean, got {dixon_coles!r}.")
    rho = _finite_float(rho, "rho")
    if not -1.0 < rho < 1.0:
        raise ValueError(f"rho must be between -1 and 1, got {rho:g}.")

    home_pmf = _poisson_pmf_grid(lambda_home, max_goals)
    away_pmf = _poisson_pmf_grid(lambda_away, max_goals)
    matrix = np.outer(home_pmf, away_pmf)

    if dixon_coles:
        tau = _dixon_coles_tau(lambda_home, lambda_away, rho, max_goals)
        if not np.isfinite(tau).all():
            raise ValueError(
                "Dixon-Coles correction overflowed for these inputs."
            )
        matrix *= tau
        # tau can go negative for large lambda, so clip before renormalising.
        np.clip(matrix, 0.0, None, out=matrix)

    total = float(matrix.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Scoreline matrix has no usable probability mass.")
    matrix /= total
    return matrix


# Validation and match outcomes


def _validated_matrix(matrix: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Return the matrix as a validated square array of probabilities."""
    try:
        array = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Scoreline matrix must be numeric.") from exc

    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        shape = tuple(array.shape)
        raise ValueError(f"Scoreline matrix must be square, got {shape}.")
    if array.size == 0:
        raise ValueError("Scoreline matrix is empty.")
    if not np.isfinite(array).all():
        raise ValueError("Scoreline matrix contains NaN or infinite values.")
    if (array < 0).any():
        raise ValueError("Scoreline matrix contains negative probabilities.")

    total = float(array.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Scoreline matrix has no probability mass.")
    if not np.isclose(total, 1.0, atol=1e-6, rtol=1e-9):
        raise ValueError(
            f"Scoreline matrix must sum to 1.0, got {total:.12f}."
        )
    return array


def validate_scoreline_matrix(matrix: np.ndarray | pd.DataFrame) -> None:
    """Raise when a scoreline matrix is not a valid probability matrix."""
    _validated_matrix(matrix)


def outcome_probabilities(matrix: np.ndarray | pd.DataFrame) -> dict[str, float]:
    """Return home win, draw and away win probabilities from the matrix.

    The home win sums the lower triangle (home goals > away goals), the draw
    sums the main diagonal and the away win sums the upper triangle.
    """
    array = _validated_matrix(matrix)
    return {
        "home": float(np.tril(array, k=-1).sum()),
        "draw": float(np.trace(array)),
        "away": float(np.triu(array, k=1).sum()),
    }


# Convenience API


def predict_match(
    features: pd.DataFrame,
    home_club_id: int,
    away_club_id: int,
    max_goals: int = DEFAULT_MAX_GOALS,
    dixon_coles: bool = False,
    rho: float = DEFAULT_RHO,
    neutral: bool = False,
) -> MatchPrediction:
    """Estimate expected goals and 1X2 probabilities for a single fixture.

    ``neutral=True`` switches the home advantage off (e.g. a final).
    """
    baseline = compute_league_baseline(features)
    advantage = 1.0 if neutral else compute_home_advantage(features)
    strengths = compute_team_strengths(features).set_index("club_id")

    home_id = _club_id(home_club_id, "home_club_id")
    away_id = _club_id(away_club_id, "away_club_id")
    if home_id == away_id:
        raise ValueError("A club cannot play against itself.")
    for club_id, label in ((home_id, "home_club_id"), (away_id, "away_club_id")):
        if club_id not in strengths.index:
            raise ValueError(f"Unknown {label}: {club_id}.")

    lambda_home, lambda_away = estimate_expected_goals(
        home_attack=strengths.loc[home_id, "attack_strength"],
        home_defense=strengths.loc[home_id, "defense_strength"],
        away_attack=strengths.loc[away_id, "attack_strength"],
        away_defense=strengths.loc[away_id, "defense_strength"],
        league_baseline=baseline,
        home_advantage=advantage,
    )
    matrix = scoreline_probability_matrix(
        lambda_home,
        lambda_away,
        max_goals=max_goals,
        dixon_coles=dixon_coles,
        rho=rho,
    )
    outcomes = outcome_probabilities(matrix)

    return MatchPrediction(
        home_club_id=home_id,
        away_club_id=away_id,
        league_baseline=baseline,
        home_advantage=advantage,
        lambda_home=lambda_home,
        lambda_away=lambda_away,
        home=outcomes["home"],
        draw=outcomes["draw"],
        away=outcomes["away"],
        scoreline_matrix=matrix,
    )


def fit_dixon_coles_rho(
    lambda_home: np.ndarray | list[float],
    lambda_away: np.ndarray | list[float],
    home_goals: np.ndarray | list[int],
    away_goals: np.ndarray | list[int],
    candidates: np.ndarray | list[float] | None = None,
) -> float:
    """Grid-search the Dixon-Coles rho on observed scorelines.

    Maximises the standard (unnormalised) DC-corrected Poisson
    log-likelihood of the given matches over ``candidates`` and returns the
    rho with the highest likelihood.
    """
    lam_home = np.asarray(lambda_home, dtype=float)
    lam_away = np.asarray(lambda_away, dtype=float)
    goals_home = np.asarray(home_goals, dtype=float)
    goals_away = np.asarray(away_goals, dtype=float)

    arrays = {
        "lambda_home": lam_home,
        "lambda_away": lam_away,
        "home_goals": goals_home,
        "away_goals": goals_away,
    }
    for name, array in arrays.items():
        if array.ndim != 1 or array.size == 0:
            raise ValueError(f"{name} must be a non-empty 1-D array.")
    if len({len(array) for array in arrays.values()}) != 1:
        raise ValueError("All inputs must have the same length.")
    if not np.isfinite(lam_home).all() or not np.isfinite(lam_away).all():
        raise ValueError("Lambdas must be finite numbers.")
    if (lam_home <= 0).any() or (lam_away <= 0).any():
        raise ValueError("Lambdas must be greater than zero.")
    for name, array in (("home_goals", goals_home), ("away_goals", goals_away)):
        if (array < 0).any() or not np.equal(array, np.rint(array)).all():
            raise ValueError(f"{name} must be non-negative integers.")

    if candidates is None:
        candidates = np.round(np.arange(-0.30, 0.1001, 0.01), 2)
    candidates = np.asarray(candidates, dtype=float)
    if candidates.ndim != 1 or candidates.size == 0:
        raise ValueError("candidates must be a non-empty 1-D array.")

    gh = goals_home.astype(int)
    ga = goals_away.astype(int)
    base = poisson.logpmf(gh, lam_home) + poisson.logpmf(ga, lam_away)

    cell_00 = (gh == 0) & (ga == 0)
    cell_01 = (gh == 0) & (ga == 1)
    cell_10 = (gh == 1) & (ga == 0)
    cell_11 = (gh == 1) & (ga == 1)

    best_rho: float | None = None
    best_ll = -np.inf
    for candidate in candidates:
        rho = float(candidate)
        if not -1.0 < rho < 1.0:
            raise ValueError(f"rho candidates must be between -1 and 1, got {rho:g}.")

        tau = np.ones(len(gh), dtype=float)
        tau[cell_00] = 1.0 - lam_home[cell_00] * lam_away[cell_00] * rho
        tau[cell_01] = 1.0 + lam_home[cell_01] * rho
        tau[cell_10] = 1.0 + lam_away[cell_10] * rho
        tau[cell_11] = 1.0 - rho
        if (tau <= 0).any():
            continue  # this rho is invalid for these lambdas

        log_likelihood = float(np.sum(base + np.log(tau)))
        if log_likelihood > best_ll:
            best_ll = log_likelihood
            best_rho = rho

    if best_rho is None:
        raise ValueError("No valid rho candidate for these inputs.")
    return best_rho


def predict_match_poisson(
    model: PoissonStrengthModel,
    home_club_id: int,
    away_club_id: int,
    max_goals: int = DEFAULT_MAX_GOALS,
    dixon_coles: bool = False,
    rho: float = DEFAULT_RHO,
    neutral: bool = False,
) -> MatchPrediction:
    """Expected goals and 1X2 probabilities from a fitted Poisson model.

    ``neutral=True`` switches the home advantage off (e.g. a final).
    ``league_baseline`` reports the model's neutral-venue intercept.
    """
    home_id = _club_id(home_club_id, "home_club_id")
    away_id = _club_id(away_club_id, "away_club_id")
    lambda_home, lambda_away = model.expected_goals(
        home_id, away_id, neutral=neutral
    )
    matrix = scoreline_probability_matrix(
        lambda_home,
        lambda_away,
        max_goals=max_goals,
        dixon_coles=dixon_coles,
        rho=rho,
    )
    outcomes = outcome_probabilities(matrix)

    return MatchPrediction(
        home_club_id=home_id,
        away_club_id=away_id,
        league_baseline=float(np.exp(model.intercept)),
        home_advantage=1.0 if neutral else float(np.exp(model.home_effect)),
        lambda_home=lambda_home,
        lambda_away=lambda_away,
        home=outcomes["home"],
        draw=outcomes["draw"],
        away=outcomes["away"],
        scoreline_matrix=matrix,
    )


# Command line interface


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate expected goals and 1X2 probabilities for a fixture "
            "from the team feature table."
        )
    )
    parser.add_argument(
        "--model",
        choices=["poisson", "ratio"],
        default="poisson",
        help=(
            "Strength model: 'poisson' (opponent-adjusted, shrunk, "
            "recency-weighted; default) or 'ratio' (feature-table rates)."
        ),
    )
    parser.add_argument(
        "--features",
        default=str(DEFAULT_FEATURES_PATH),
        help="Path to team_features.csv (ratio model only).",
    )
    parser.add_argument(
        "--games",
        default=str(DEFAULT_GAMES_PATH),
        help="Path to games_cleaned.csv (poisson model only).",
    )
    parser.add_argument(
        "--home", type=int, required=True, help="Home club id."
    )
    parser.add_argument(
        "--away", type=int, required=True, help="Away club id."
    )
    parser.add_argument(
        "--neutral",
        action="store_true",
        help="Play at a neutral venue (no home advantage).",
    )
    parser.add_argument(
        "--ridge",
        type=float,
        default=DEFAULT_RIDGE,
        help=f"Poisson shrinkage strength (default: {DEFAULT_RIDGE:g}).",
    )
    parser.add_argument(
        "--half-life",
        type=float,
        default=DEFAULT_HALF_LIFE_DAYS,
        help=(
            "Recency half-life in days for the Poisson fit "
            f"(default: {DEFAULT_HALF_LIFE_DAYS:g})."
        ),
    )
    parser.add_argument(
        "--max-goals",
        type=int,
        default=DEFAULT_MAX_GOALS,
        help=f"Goal grid upper bound (default: {DEFAULT_MAX_GOALS}).",
    )
    parser.add_argument(
        "--dixon-coles",
        action="store_true",
        help="Apply the Dixon-Coles low-score correction.",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=DEFAULT_RHO,
        help=f"Dixon-Coles rho (default: {DEFAULT_RHO}).",
    )
    args = parser.parse_args(argv)

    if args.model == "poisson":
        games_path = Path(args.games)
        if not games_path.exists():
            raise FileNotFoundError(f"No games file found at {games_path}.")
        games = pd.read_csv(games_path)
        model = fit_poisson_model(
            games,
            half_life_days=args.half_life,
            ridge=args.ridge,
        )
        prediction = predict_match_poisson(
            model,
            args.home,
            args.away,
            max_goals=args.max_goals,
            dixon_coles=args.dixon_coles,
            rho=args.rho,
            neutral=args.neutral,
        )
    else:
        features_path = Path(args.features)
        if not features_path.exists():
            raise FileNotFoundError(
                f"No team features file found at {features_path}."
            )
        features = pd.read_csv(features_path)
        prediction = predict_match(
            features,
            args.home,
            args.away,
            max_goals=args.max_goals,
            dixon_coles=args.dixon_coles,
            rho=args.rho,
            neutral=args.neutral,
        )

    names: dict[int, str] = {}
    if DEFAULT_FEATURES_PATH.exists():
        name_table = pd.read_csv(DEFAULT_FEATURES_PATH)
        if {"club_id", "name"}.issubset(name_table.columns):
            names = {
                int(club_id): str(name)
                for club_id, name in zip(
                    name_table["club_id"], name_table["name"]
                )
            }
    home_name = names.get(prediction["home_club_id"], "?")
    away_name = names.get(prediction["away_club_id"], "?")

    print(f"Model: {args.model}")
    print(f"Fixture: {home_name} (home) vs {away_name} (away)")
    if args.neutral:
        print("Venue: neutral (no home advantage)")
    print(f"League baseline: {prediction['league_baseline']:.3f} goals/team/match")
    print(f"Home advantage factor: {prediction['home_advantage']:.3f}")
    print(
        f"Expected goals: home {prediction['lambda_home']:.2f} - "
        f"away {prediction['lambda_away']:.2f}"
    )
    print(
        "1X2 probabilities: "
        f"home {prediction['home']:.3f} | "
        f"draw {prediction['draw']:.3f} | "
        f"away {prediction['away']:.3f}"
    )

    matrix = prediction["scoreline_matrix"]
    rows, cols = np.indices(matrix.shape)
    cells = pd.DataFrame(
        {
            "home_goals": rows.ravel(),
            "away_goals": cols.ravel(),
            "prob": matrix.ravel(),
        }
    ).nlargest(3, "prob")
    print("Most likely scorelines:")
    for cell in cells.itertuples():
        print(f"  {cell.home_goals}-{cell.away_goals}: {cell.prob:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
