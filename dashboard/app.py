"""Cupellum - model reliability dashboard.

    streamlit run dashboard/app.py

Thin on purpose: every number comes from cupellum.reporting, which is
unit tested. This file only arranges widgets.
"""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cupellum.config import settings  # noqa: E402
from cupellum.reporting import (  # noqa: E402
    failure_detail,
    history_frame,
    model_comparison,
    pass_rate_by,
    results_frame,
    scores_frame,
)
from cupellum.storage.database import Database  # noqa: E402

# categorical slots, fixed order, validated for colour-vision deficiency
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
INK = "#52514e"

st.set_page_config(page_title="Cupellum", page_icon="*", layout="wide")


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Cupellum")
db_path = st.sidebar.text_input("results database", value=str(settings.db_path))

if not Path(db_path).exists():
    st.title("Cupellum")
    st.warning(f"no database at `{db_path}`")
    st.code("cupellum run --model fake --benchmark benchmarks/smoke_tests.jsonl", language="bash")
    st.stop()

db = Database(db_path)
runs = history_frame(db)

if runs.empty:
    st.title("Cupellum")
    st.info("the database is empty - run an evaluation first.")
    st.code("cupellum run --model fake --benchmark benchmarks/smoke_tests.jsonl", language="bash")
    st.stop()

labels = {int(r.id): f"#{int(r.id)} · {r.model} · {r.pass_rate:.0%}" for r in runs.itertuples()}
run_id = st.sidebar.selectbox("run", options=sorted(labels, reverse=True),
                              format_func=lambda i: labels[i])
st.sidebar.caption(f"{len(runs)} runs · {runs['model'].nunique()} models")

run = runs[runs["id"] == run_id].iloc[0]
results = results_frame(db, run_id)
scores = scores_frame(db, run_id)

# ---------------------------------------------------------------- header
st.title("Model Reliability Dashboard")
st.caption(f"run #{run_id} · {run.model} · dataset `{run.dataset_version}`")

k1, k2, k3, k4 = st.columns(4)
k1.metric("pass rate", f"{run.pass_rate:.0%}")
k2.metric("cases", int(results.shape[0]))
k3.metric("failures", int((~results["passed"]).sum()))
k4.metric("avg latency", f"{run.avg_latency_ms:,.0f} ms")

st.divider()

# ---------------------------------------------------------------- charts
left, right = st.columns(2)

with left:
    st.subheader("Pass rate by category")
    by_cat = pass_rate_by(results, "category")
    chart = (
        alt.Chart(by_cat)
        .mark_bar(size=18, cornerRadiusEnd=4, color=SERIES[0])
        .encode(
            x=alt.X("pass_rate:Q", title="pass rate", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("category:N", title=None, sort="-x"),
            tooltip=[alt.Tooltip("category:N"), alt.Tooltip("pass_rate:Q", format=".0%"),
                     alt.Tooltip("n:Q", title="cases")],
        )
        .properties(height=28 * max(len(by_cat), 1) + 20)
    )
    labels_layer = chart.mark_text(align="left", dx=6, color=INK).encode(
        text=alt.Text("pass_rate:Q", format=".0%")
    )
    st.altair_chart(chart + labels_layer, width="stretch")

with right:
    st.subheader("Pass rate by check")
    by_metric = pass_rate_by(scores, "metric") if not scores.empty else pd.DataFrame()
    if by_metric.empty:
        st.info("no check recorded for this run")
    else:
        c = (
            alt.Chart(by_metric)
            .mark_bar(size=18, cornerRadiusEnd=4, color=SERIES[1])
            .encode(
                x=alt.X("pass_rate:Q", title="pass rate", axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("metric:N", title=None, sort="-x"),
                tooltip=[alt.Tooltip("metric:N"), alt.Tooltip("pass_rate:Q", format=".0%"),
                         alt.Tooltip("n:Q", title="checks")],
            )
            .properties(height=28 * max(len(by_metric), 1) + 20)
        )
        st.altair_chart(c + c.mark_text(align="left", dx=6, color=INK).encode(
            text=alt.Text("pass_rate:Q", format=".0%")), width="stretch")

st.divider()

# ---------------------------------------------------------------- history
st.subheader("Pass rate over runs")
st.caption("one line per model - a line going down is a regression")
models = sorted(runs["model"].unique())
hist = (
    alt.Chart(runs)
    .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60))
    .encode(
        x=alt.X("run_index:O", title="run"),
        y=alt.Y("pass_rate:Q", title="pass rate", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("model:N", title="model",
                        scale=alt.Scale(domain=models, range=SERIES[: len(models)])),
        tooltip=["model:N", alt.Tooltip("pass_rate:Q", format=".1%"),
                 "dataset_version:N", alt.Tooltip("id:Q", title="run id")],
    )
    .properties(height=300)
)
st.altair_chart(hist, width="stretch")

with st.expander("model comparison (latest run of each model)"):
    comp = model_comparison(db).copy()
    comp["pass_rate"] = comp["pass_rate"].map("{:.1%}".format)
    comp["avg_latency_ms"] = comp["avg_latency_ms"].map("{:,.0f} ms".format)
    st.dataframe(comp, width="stretch", hide_index=True)

st.divider()

# ---------------------------------------------------------------- failures
st.subheader("Failures")
failures = failure_detail(db, run_id)

if failures.empty:
    st.success("every case passed in this run")
else:
    st.caption(f"{len(failures)} failing case(s) - click one to inspect it")
    cats = ["(all)"] + sorted(failures["category"].unique())
    chosen = st.selectbox("category", cats)
    view = failures if chosen == "(all)" else failures[failures["category"] == chosen]

    for row in view.itertuples():
        with st.expander(f"{row.case_id}  ·  {row.category}  ·  {row.latency_ms:,.0f} ms"):
            st.markdown("**prompt**")
            st.code(row.prompt, language="text")
            a, b = st.columns(2)
            with a:
                st.markdown("**model response**")
                st.code(row.response or "(empty)", language="text")
            with b:
                st.markdown("**expected**")
                st.code(row.expected or "(no reference answer)", language="text")
            st.markdown("**why it failed**")
            st.error(getattr(row, "failed_checks", None) or row.error or "unknown")

with st.expander("all cases in this run"):
    table = results[["case_id", "category", "passed", "latency_ms", "response"]].copy()
    table["passed"] = table["passed"].map({True: "pass", False: "FAIL"})
    table["latency_ms"] = table["latency_ms"].map("{:,.0f}".format)
    st.dataframe(table, width="stretch", hide_index=True)

st.caption("Numbers come from real evaluation runs stored in SQLite - nothing here is simulated.")
