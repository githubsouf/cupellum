import pandas as pd

from cupellum.evaluation.runner import EvaluationRunner
from cupellum.models import FakeModel
from cupellum.reporting import (
    failure_detail,
    history_frame,
    model_comparison,
    pass_rate_by,
    results_frame,
    runs_frame,
)

GOOD = {"capital of france": "Paris", "give me json": '{"ok": true}'}


def _store(db, benchmark, scripted=GOOD, name="fake-v1"):
    summary = EvaluationRunner(FakeModel(name, scripted=scripted)).run(benchmark)
    return db.save_run(summary)


def test_empty_database_gives_empty_frames_not_a_crash(db):
    assert runs_frame(db).empty
    assert history_frame(db).empty
    assert pass_rate_by(pd.DataFrame(), "category").empty


def test_runs_frame_columns(db, tmp_benchmark):
    _store(db, tmp_benchmark)
    df = runs_frame(db)
    assert {"id", "model", "pass_rate", "label"} <= set(df.columns)
    assert len(df) == 1


def test_pass_rate_by_category(db, tmp_benchmark):
    run_id = _store(db, tmp_benchmark)
    out = pass_rate_by(results_frame(db, run_id), "category")
    rates = dict(zip(out["category"], out["pass_rate"], strict=True))
    assert rates["json_compliance"] == 1.0
    assert rates["correctness"] == 0.5


def test_history_has_one_increasing_index_per_model(db, tmp_benchmark):
    _store(db, tmp_benchmark, name="m-a")
    _store(db, tmp_benchmark, name="m-a")
    _store(db, tmp_benchmark, name="m-b")
    hist = history_frame(db)
    assert list(hist[hist["model"] == "fake:m-a"]["run_index"]) == [1, 2]
    assert list(hist[hist["model"] == "fake:m-b"]["run_index"]) == [1]


def test_model_comparison_keeps_only_the_latest_run_per_model(db, tmp_benchmark):
    _store(db, tmp_benchmark, name="m-a")
    last = _store(db, tmp_benchmark, name="m-a")
    comp = model_comparison(db)
    assert len(comp) == 1 and comp.iloc[0]["id"] == last


def test_failure_detail_explains_why(db, tmp_benchmark):
    run_id = _store(db, tmp_benchmark)
    det = failure_detail(db, run_id)
    assert list(det["case_id"]) == ["a3"]
    assert "contains" in det.iloc[0]["failed_checks"]


def test_failure_detail_on_a_perfect_run_returns_an_empty_frame(db, tmp_benchmark):
    # every case passes -> nothing to explain. This used to raise a TypeError
    # inside pandas, and only showed up when a real model scored 100%.
    perfect = tmp_benchmark.filter(limit=1)          # only the case the script answers
    run_id = _store(db, perfect)
    det = failure_detail(db, run_id)
    assert det.empty
