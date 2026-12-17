"""Opponent-adjusted Poisson model for team strengths.

Each match contributes two observations (one per side):

    log E[goals] = intercept + home + attack[team] + defence[opponent]

The fit is a ridge-penalised Poisson likelihood optimised with L-BFGS.
The ridge penalty shrinks small-sample clubs toward the league rate
(an attack or defence of 0 means "league average"), exponential decay
weights over match age give recent form more influence, and neutral
venues (finals) contribute no home effect.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize

# A match loses half its weight every two years (~2-3 seasons of recency).
DEFAULT_HALF_LIFE_DAYS = 730.0
# Ridge strength: roughly the pseudo-observation weight pulling each club
# toward the league rate. 0 disables shrinkage.
DEFAULT_RIDGE = 20.0

REQUIRED_COLUMNS = [
    "date",
    "home_club_id",
    "away_club_id",
    "home_club_goals",
    "away_club_goals",
    "is_neutral",
]

# Guards the log-likelihood against exp() overflow during line searches.
_ETA_MIN = -50.0
_ETA_MAX = 500.0


@dataclass(frozen=True)
class PoissonStrengthModel:
    """Fitted attack/defence effects on the log-goals scale."""

    intercept: float
    home_effect: float
    attack: pd.Series  # club_id -> log-goals effect, mean 0
    defence: pd.Series  # club_id -> log-goals effect, mean 0
    ridge: float
    half_life_days: float
    cutoff_date: pd.Timestamp | None
    n_matches: int
    converged: bool

    def expected_goals(
        self,
        home_club_id: int,
        away_club_id: int,
        *,
        neutral: bool = False,
    ) -> tuple[float, float]:
        """Return (lambda_home, lambda_away) for one fixture.

        ``neutral=True`` removes the home advantage (e.g. a final).
        """
        home_id = int(home_club_id)
        away_id = int(away_club_id)
        if home_id == away_id:
            raise ValueError("A club cannot play against itself.")
        for club_id, label in ((home_id, "home_club_id"), (away_id, "away_club_id")):
            if club_id not in self.attack.index:
                raise ValueError(
                    f"Unknown {label}: {club_id} is not in the model's "
                    "training window."
                )

        home_edge = 0.0 if neutral else self.home_effect
        lambda_home = float(
            np.exp(
                self.intercept
                + home_edge
                + self.attack.loc[home_id]
                + self.defence.loc[away_id]
            )
        )
        lambda_away = float(
            np.exp(
                self.intercept
                + self.attack.loc[away_id]
                + self.defence.loc[home_id]
            )
        )

        for name, value in (
            ("lambda_home", lambda_home),
            ("lambda_away", lambda_away),
        ):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} is not a valid expected goal count.")
        return lambda_home, lambda_away


def _validated_games(
    games: pd.DataFrame, cutoff_date: pd.Timestamp | str | None
) -> pd.DataFrame:
    """Return a cleaned copy of the matches strictly before the cutoff."""
    missing = [col for col in REQUIRED_COLUMNS if col not in games.columns]
    if missing:
        raise ValueError(f"Missing Column(s) in games: {missing}.")
    if games.empty:
        raise ValueError("Games dataset is empty; cannot fit the model.")

    df = games.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    numeric_columns = [
        "home_club_id",
        "away_club_id",
        "home_club_goals",
        "away_club_goals",
    ]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[["date"] + numeric_columns].isna().any().any():
        raise ValueError(
            "Games contain invalid dates, club IDs or goal values."
        )
    if (df[numeric_columns[3:]] < 0).any().any():
        raise ValueError("Games contain negative goal values.")

    if cutoff_date is not None:
        cutoff = pd.Timestamp(cutoff_date)
        df = df.loc[df["date"] < cutoff]
    if df.empty:
        raise ValueError("No matches before the cutoff date.")

    return df


def _match_rows(
    df: pd.DataFrame,
    cutoff: pd.Timestamp,
    half_life_days: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return team, opponent, goals, home flag and decay weight per row."""
    home_team = df["home_club_id"].to_numpy(dtype=int)
    away_team = df["away_club_id"].to_numpy(dtype=int)
    home_goals = df["home_club_goals"].to_numpy(dtype=int)
    away_goals = df["away_club_goals"].to_numpy(dtype=int)
    neutral = df["is_neutral"].to_numpy(dtype=bool)

    team = np.concatenate([home_team, away_team])
    opponent = np.concatenate([away_team, home_team])
    goals = np.concatenate([home_goals, away_goals])
    # The designated home side keeps its home flag; a neutral final gives
    # neither side a home effect.
    home_flag = np.concatenate([~neutral, np.zeros(len(df), dtype=bool)])

    age_days = (cutoff - df["date"]).dt.total_seconds().to_numpy() / 86400.0
    match_weight = np.power(0.5, np.clip(age_days, 0.0, None) / half_life_days)
    weight = np.concatenate([match_weight, match_weight])

    return team, opponent, goals, home_flag.astype(float), weight


def fit_poisson_model(
    games: pd.DataFrame,
    *,
    cutoff_date: pd.Timestamp | str | None = None,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    ridge: float = DEFAULT_RIDGE,
) -> PoissonStrengthModel:
    """Fit the opponent-adjusted Poisson model on matches before the cutoff.

    ``cutoff_date`` enables walk-forward fitting: only matches strictly
    earlier than the cutoff train the model, and decay weights are measured
    from the cutoff. ``ridge`` sets the shrinkage toward the league rate.
    """
    half_life_days = float(half_life_days)
    if not np.isfinite(half_life_days) or half_life_days <= 0:
        raise ValueError(
            f"half_life_days must be positive, got {half_life_days!r}."
        )
    ridge = float(ridge)
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError(f"ridge must be non-negative, got {ridge!r}.")

    df = _validated_games(games, cutoff_date)
    cutoff = (
        pd.Timestamp(cutoff_date)
        if cutoff_date is not None
        else df["date"].max()
    )

    team, opponent, goals, home_flag, weight = _match_rows(
        df, cutoff, half_life_days
    )
    club_ids = np.unique(np.concatenate([team, opponent]))
    n_clubs = len(club_ids)
    n_rows = len(team)

    team_idx = np.searchsorted(club_ids, team)
    opp_idx = np.searchsorted(club_ids, opponent)

    # Columns: 0 intercept, 1 home, 2..2+m attack, 2+m..2+2m defence.
    rows = np.repeat(np.arange(n_rows, dtype=int), 4)
    cols = np.stack(
        [
            np.zeros(n_rows, dtype=int),
            np.ones(n_rows, dtype=int),
            2 + team_idx,
            2 + n_clubs + opp_idx,
        ],
        axis=1,
    ).ravel()
    data = np.stack(
        [np.ones(n_rows), home_flag, np.ones(n_rows), np.ones(n_rows)],
        axis=1,
    ).ravel()
    design = sparse.csr_matrix(
        (data, (rows, cols)), shape=(n_rows, 2 + 2 * n_clubs)
    )

    def objective(beta: np.ndarray) -> float:
        eta = np.clip(design @ beta, _ETA_MIN, _ETA_MAX)
        # Negative weighted Poisson log-likelihood (factorials dropped).
        nll = -float(np.sum(weight * (goals * eta - np.exp(eta))))
        return nll + ridge * float(np.dot(beta[2:], beta[2:]))

    def gradient(beta: np.ndarray) -> np.ndarray:
        eta = np.clip(design @ beta, _ETA_MIN, _ETA_MAX)
        residual = weight * (np.exp(eta) - goals)
        grad = np.asarray(design.T @ residual).ravel()
        grad[2:] += 2.0 * ridge * beta[2:]
        return grad

    initial = np.zeros(2 + 2 * n_clubs, dtype=float)
    initial[0] = np.log(max(float(goals.mean()), 1e-3))

    result = minimize(
        objective,
        initial,
        jac=gradient,
        method="L-BFGS-B",
        options={"maxiter": 1000, "maxcor": 20},
    )
    if not np.isfinite(result.x).all():
        raise ValueError("Poisson fit produced non-finite parameters.")

    # Centre the effects so each scale averages to zero; the intercept
    # absorbs the shift and predictions stay identical.
    attack = result.x[2 : 2 + n_clubs].copy()
    defence = result.x[2 + n_clubs :].copy()
    attack_mean = float(attack.mean())
    defence_mean = float(defence.mean())
    attack -= attack_mean
    defence -= defence_mean
    intercept = float(result.x[0] + attack_mean + defence_mean)

    return PoissonStrengthModel(
        intercept=intercept,
        home_effect=float(result.x[1]),
        attack=pd.Series(attack, index=club_ids.astype(int), name="attack"),
        defence=pd.Series(defence, index=club_ids.astype(int), name="defence"),
        ridge=ridge,
        half_life_days=half_life_days,
        cutoff_date=(
            pd.Timestamp(cutoff_date) if cutoff_date is not None else None
        ),
        n_matches=len(df),
        converged=bool(result.success),
    )
