"""Pandas views over the results database.

Kept out of the Streamlit file on purpose: the dashboard is then a thin layer
of widgets, and every number it shows can be unit tested without a browser.
"""
from __future__ import annotations

import pandas as pd

from .storage.database import Database


def runs_frame(db: Database, limit: int = 200) -> pd.DataFrame:
    df = pd.DataFrame([dict(r) for r in db.runs(limit)])
    if df.empty:
        return df
    df["started_at"] = pd.to_datetime(df["started_at"], format="mixed", utc=True)
    df["label"] = "#" + df["id"].astype(str) + " " + df["model"]
    return df.sort_values("id")


def results_frame(db: Database, run_id: int) -> pd.DataFrame:
    df = pd.DataFrame([dict(r) for r in db.results(run_id)])
    if df.empty:
        return df
    df["passed"] = df["passed"].astype(bool)
    return df


def scores_frame(db: Database, run_id: int) -> pd.DataFrame:
    df = pd.DataFrame([dict(s) for s in db.scores(run_id)])
    if df.empty:
        return df
    df["passed"] = df["passed"].astype(bool)
    return df


def pass_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Pass rate per category (or per metric). Returns columns: <column>, pass_rate, n."""
    if df.empty:
        return pd.DataFrame(columns=[column, "pass_rate", "n"])
    out = (
        df.groupby(column)["passed"]
        .agg(pass_rate="mean", n="size")
        .reset_index()
        .sort_values("pass_rate")
    )
    return out


def history_frame(db: Database, limit: int = 200) -> pd.DataFrame:
    """Pass rate over successive runs, one line per model - the regression view."""
    df = runs_frame(db, limit)
    if df.empty:
        return df
    df = df.sort_values("id").copy()
    df["run_index"] = df.groupby("model").cumcount() + 1
    return df[["id", "run_index", "model", "dataset_version", "pass_rate", "avg_latency_ms"]]


def model_comparison(db: Database, limit: int = 200) -> pd.DataFrame:
    """Latest run of each model, side by side."""
    df = runs_frame(db, limit)
    if df.empty:
        return df
    latest = df.sort_values("id").groupby("model").tail(1)
    return latest[["model", "id", "dataset_version", "n_cases", "pass_rate",
                   "avg_latency_ms"]].reset_index(drop=True)


def failure_detail(db: Database, run_id: int) -> pd.DataFrame:
    """Every failing case of a run, with the checks that failed and why."""
    results = results_frame(db, run_id)
    if results.empty:
        return results
    failures = results[~results["passed"]]
    if failures.empty:
        # a perfect run: no rows to explain. Returning early matters - the
        # groupby().apply() below returns an empty DataFrame (not a Series) when
        # there is nothing to group, and .rename("failed_checks") then raises.
        # Found by running the dashboard on a run that scored 100%.
        return failures
    scores = scores_frame(db, run_id)
    failed = scores[~scores["passed"]] if not scores.empty else scores
    if failed.empty:
        return failures
    failed_checks = (
        failed
        .groupby("result_id")
        .apply(lambda g: " | ".join(
            f"{m}: {d}" for m, d in zip(g["metric"], g["detail"], strict=True)),
               include_groups=False)
        .rename("failed_checks")
    )
    return failures.join(failed_checks, on="id")
