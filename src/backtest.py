"""Walk-forward backtest for Champions League match probabilities.

For every distinct CL match date the strength model and the Dixon-Coles
rho are refitted on club matches strictly earlier than that date, so no
information from the predicted match (or later) leaks into its
prediction. Each CL match on that date is then scored with log loss and
compared against a baseline built from the home/draw/away frequencies of
earlier CL matches only (Laplace-smoothed).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import load_processed_games
from src.poisson_model import (
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_RIDGE,
    PoissonStrengthModel,
    fit_poisson_model,
)
from src.probability_engine import (
    DEFAULT_RHO,
    fit_dixon_coles_rho,
    predict_match_poisson,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GAMES_PATH = PROJECT_ROOT / "data" / "processed" / "games_cleaned.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "backtest_predictions.csv"

# Champions League competition ids (main tournament + qualifying rounds).
CL_COMPETITIONS = ("CL", "CLQ")

# Laplace pseudo-counts for the baseline outcome frequencies.
BASELINE_ALPHA = 1.0

# Outcome encoding used in the results table.
OUTCOMES = ("H", "D", "A")


def select_cl_matches(games: pd.DataFrame, competitions: tuple[str, ...] = CL_COMPETITIONS) -> pd.DataFrame:
    """Return the Champions League matches from a cleaned games table."""
    if "competition_id" not in games.columns:
        raise ValueError("Missing Column(s) in games: ['competition_id'].")
    return games.loc[games["competition_id"].isin(competitions)].copy()


def historical_outcome_frequencies(
    cl_matches: pd.DataFrame,
    cutoff: pd.Timestamp,
    alpha: float = BASELINE_ALPHA,
) -> np.ndarray:
    """Home/draw/away frequencies of CL matches strictly before the cutoff.

    ``alpha`` Laplace pseudo-counts keep the baseline away from zero when
    little history exists yet.
    """
    if alpha < 0:
        raise ValueError(f"alpha must be non-negative, got {alpha!r}.")
    prior = cl_matches.loc[cl_matches["date"] < cutoff]
    home_wins = int((prior["home_club_goals"] > prior["away_club_goals"]).sum())
    draws = int((prior["home_club_goals"] == prior["away_club_goals"]).sum())
    away_wins = int((prior["home_club_goals"] < prior["away_club_goals"]).sum())

    counts = np.array([home_wins, draws, away_wins], dtype=float)
    return (counts + alpha) / (counts.sum() + 3.0 * alpha)


def _training_lambdas(
    model: PoissonStrengthModel, training: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised (lambda_home, lambda_away) for the training matches."""
    home = training["home_club_id"].to_numpy(dtype=int)
    away = training["away_club_id"].to_numpy(dtype=int)
    neutral = training["is_neutral"].to_numpy(dtype=bool)

    club_ids = model.attack.index.to_numpy()
    home_pos = np.searchsorted(club_ids, home)
    away_pos = np.searchsorted(club_ids, away)
    if not (
        np.array_equal(club_ids[home_pos], home)
        and np.array_equal(club_ids[away_pos], away)
    ):
        raise ValueError("Training matches contain clubs outside the model.")

    attack = model.attack.to_numpy()
    defence = model.defence.to_numpy()
    home_edge = np.where(neutral, 0.0, model.home_effect)

    lambda_home = np.exp(
        model.intercept + home_edge + attack[home_pos] + defence[away_pos]
    )
    lambda_away = np.exp(
        model.intercept + attack[away_pos] + defence[home_pos]
    )
    return lambda_home, lambda_away


def _outcome(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "H"
    if home_goals < away_goals:
        return "A"
    return "D"


def run_backtest(
    games: pd.DataFrame,
    *,
    competitions: tuple[str, ...] = CL_COMPETITIONS,
    max_dates: int | None = None,
    ridge: float = DEFAULT_RIDGE,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    progress: bool = False,
) -> pd.DataFrame:
    """Predict every CL match with a model trained only on earlier data.

    Returns one row per predicted match with model and baseline
    probabilities. Dates with no earlier matches (or debutant clubs) are
    skipped and counted in the frame's ``attrs``.
    """
    cl_matches = select_cl_matches(games, competitions)
    if cl_matches.empty:
        raise ValueError("No Champions League matches found in the games data.")

    dates = sorted(cl_matches["date"].unique())
    if max_dates is not None:
        if max_dates < 1:
            raise ValueError(f"max_dates must be positive, got {max_dates!r}.")
        dates = dates[-max_dates:]

    rows: list[dict[str, object]] = []
    skipped_dates = 0
    skipped_matches = 0

    for index, date in enumerate(dates, start=1):
        cutoff = pd.Timestamp(date)
        try:
            model = fit_poisson_model(
                games,
                cutoff_date=cutoff,
                ridge=ridge,
                half_life_days=half_life_days,
            )
        except ValueError:
            skipped_dates += 1  # no club matches earlier than this date
            continue

        training = games.loc[games["date"] < cutoff]
        lambda_home, lambda_away = _training_lambdas(model, training)
        try:
            rho = fit_dixon_coles_rho(
                lambda_home,
                lambda_away,
                training["home_club_goals"].to_numpy(),
                training["away_club_goals"].to_numpy(),
            )
        except ValueError:
            rho = DEFAULT_RHO  # degenerate window; fall back to the default

        baseline = historical_outcome_frequencies(cl_matches, cutoff)
        day_matches = cl_matches.loc[cl_matches["date"] == cutoff]

        for match in day_matches.itertuples(index=False):
            try:
                prediction = predict_match_poisson(
                    model,
                    int(match.home_club_id),
                    int(match.away_club_id),
                    dixon_coles=True,
                    rho=rho,
                    neutral=bool(match.is_neutral),
                )
                plain = predict_match_poisson(
                    model,
                    int(match.home_club_id),
                    int(match.away_club_id),
                    dixon_coles=False,
                    neutral=bool(match.is_neutral),
                )
            except ValueError:
                skipped_matches += 1  # a club with no earlier matches
                continue

            rows.append(
                {
                    "date": cutoff,
                    "season": int(match.season),
                    "game_id": int(match.game_id),
                    "home_club_id": int(match.home_club_id),
                    "away_club_id": int(match.away_club_id),
                    "neutral": bool(match.is_neutral),
                    "actual": _outcome(
                        int(match.home_club_goals), int(match.away_club_goals)
                    ),
                    "rho": rho,
                    "lambda_home": prediction["lambda_home"],
                    "lambda_away": prediction["lambda_away"],
                    "p_home": prediction["home"],
                    "p_draw": prediction["draw"],
                    "p_away": prediction["away"],
                    "p0_home": plain["home"],
                    "p0_draw": plain["draw"],
                    "p0_away": plain["away"],
                    "b_home": float(baseline[0]),
                    "b_draw": float(baseline[1]),
                    "b_away": float(baseline[2]),
                }
            )

        if progress and index % 50 == 0:
            print(f"  processed {index}/{len(dates)} dates")

    if not rows:
        raise ValueError("Backtest produced no predictions.")

    results = pd.DataFrame(rows)
    results.attrs["skipped_dates"] = skipped_dates
    results.attrs["skipped_matches"] = skipped_matches
    return results


def _log_loss(actual: pd.Series, probabilities: np.ndarray) -> float:
    """Mean -log P(observed outcome) over the three outcome columns."""
    codes = pd.Categorical(actual, categories=list(OUTCOMES)).codes
    if (codes < 0).any():
        raise ValueError(f"actual outcomes must be in {OUTCOMES}.")
    picked = probabilities[np.arange(len(codes)), codes]
    picked = np.clip(picked, 1e-15, 1.0)
    return float(-np.log(picked).mean())


def summarize_backtest(results: pd.DataFrame) -> dict[str, object]:
    """Log losses, draw calibration and per-season scores for a backtest."""
    required = [
        "actual",
        "p_home", "p_draw", "p_away",
        "p0_home", "p0_draw", "p0_away",
        "b_home", "b_draw", "b_away",
        "season",
    ]
    missing = [col for col in required if col not in results.columns]
    if missing:
        raise ValueError(f"Missing Column(s) in results: {missing}.")
    if results.empty:
        raise ValueError("Backtest results are empty.")

    model_probs = results[["p_home", "p_draw", "p_away"]].to_numpy()
    plain_probs = results[["p0_home", "p0_draw", "p0_away"]].to_numpy()
    base_probs = results[["b_home", "b_draw", "b_away"]].to_numpy()

    actual_draw_rate = float((results["actual"] == "D").mean())
    summary: dict[str, object] = {
        "n_predictions": int(len(results)),
        "log_loss_model": _log_loss(results["actual"], model_probs),
        "log_loss_model_no_dc": _log_loss(results["actual"], plain_probs),
        "log_loss_baseline": _log_loss(results["actual"], base_probs),
        "actual_draw_rate": actual_draw_rate,
        "predicted_draw_rate_model": float(model_probs[:, 1].mean()),
        "predicted_draw_rate_no_dc": float(plain_probs[:, 1].mean()),
        "predicted_draw_rate_baseline": float(base_probs[:, 1].mean()),
        "rho_median": float(results["rho"].median()),
        "skipped_dates": int(results.attrs.get("skipped_dates", 0)),
        "skipped_matches": int(results.attrs.get("skipped_matches", 0)),
    }

    per_season = []
    for season, group in results.groupby("season"):
        per_season.append(
            {
                "season": int(season),
                "n": int(len(group)),
                "log_loss_model": _log_loss(
                    group["actual"],
                    group[["p_home", "p_draw", "p_away"]].to_numpy(),
                ),
                "log_loss_baseline": _log_loss(
                    group["actual"],
                    group[["b_home", "b_draw", "b_away"]].to_numpy(),
                ),
            }
        )
    summary["per_season"] = pd.DataFrame(per_season)
    return summary


def print_summary(summary: dict[str, object]) -> None:
    """Print a human-readable backtest report."""
    print(f"Predictions: {summary['n_predictions']}")
    print(
        f"Skipped: {summary['skipped_dates']} dates, "
        f"{summary['skipped_matches']} matches (no earlier data)"
    )
    print("\nLog loss (lower is better):")
    print(f"  Poisson + fitted Dixon-Coles: {summary['log_loss_model']:.4f}")
    print(f"  Poisson, no Dixon-Coles:     {summary['log_loss_model_no_dc']:.4f}")
    print(f"  Historical 1X2 baseline:     {summary['log_loss_baseline']:.4f}")
    print("\nDraw frequency (predicted vs actual):")
    print(
        f"  actual: {summary['actual_draw_rate']:.3f} | "
        f"model: {summary['predicted_draw_rate_model']:.3f} | "
        f"model no DC: {summary['predicted_draw_rate_no_dc']:.3f} | "
        f"baseline: {summary['predicted_draw_rate_baseline']:.3f}"
    )
    print(f"\nFitted rho (median over refits): {summary['rho_median']:.3f}")
    print("\nPer-season log loss:")
    print(summary["per_season"].to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Walk-forward backtest of Champions League 1X2 probabilities "
            "against a historical home/draw/away frequency baseline."
        )
    )
    parser.add_argument(
        "--games",
        default=str(DEFAULT_GAMES_PATH),
        help="Path to games_cleaned.csv.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Path for the per-match predictions CSV.",
    )
    parser.add_argument(
        "--max-dates",
        type=int,
        default=None,
        help="Only backtest the last N match dates (for quick runs).",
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
    args = parser.parse_args(argv)

    games_path = Path(args.games)
    if not games_path.exists():
        raise FileNotFoundError(f"No games file found at {games_path}.")
    games = load_processed_games(games_path)

    print("Running walk-forward backtest (one refit per match date)...")
    results = run_backtest(
        games,
        max_dates=args.max_dates,
        ridge=args.ridge,
        half_life_days=args.half_life,
        progress=True,
    )
    summary = summarize_backtest(results)
    print_summary(summary)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False, encoding="utf-8")
    print(f"\nWrote {len(results):,} predictions to {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
