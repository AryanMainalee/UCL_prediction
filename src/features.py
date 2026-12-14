from pathlib import Path

import pandas as pd

REQUIRED_STANDINGS_COLUMNS = ["team", "played", "goals_for", "goals_against"]


def _read_if_path(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Return a DataFrame, reading it from disk when a path is supplied."""
    if isinstance(data, (str, Path)):
        path = Path(data)
        if not path.exists():
            raise FileNotFoundError(f"No file in {path}.")
        return pd.read_csv(path)
    return data


def compute_league_average_goals(
    match_history: pd.DataFrame | str | Path,
) -> float:
    """Return the average number of goals scored per match by both teams.

    ``match_history`` can be a DataFrame or a path to a CSV containing a
    ``total_goals`` column.
    """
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
    """Calculate per-team attacking and defensive strength ratios.

    ``league_avg`` is the average total goals per match (both teams combined).
    Dividing it by two gives the average goals per team per match, which is the
    baseline used for each strength ratio. A value above 1 means the team
    scores/concedes more than the league average.

    ``standings`` can be a DataFrame or a path to a CSV with the columns
    ``team``, ``played``, ``goals_for`` and ``goals_against``.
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

    # Teams with no matches played produce infinities; treat those as missing.
    strengths[["attacking_strength", "defensive_strength"]] = strengths[
        ["attacking_strength", "defensive_strength"]
    ].replace([float("inf"), float("-inf")], float("nan"))

    return strengths.sort_values(
        by="attacking_strength", ascending=False
    ).reset_index(drop=True)
