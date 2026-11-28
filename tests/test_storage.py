from cupellum.evaluation.runner import EvaluationRunner, summary_from_db
from cupellum.models import FakeModel


def _run(benchmark):
    return EvaluationRunner(FakeModel(scripted={"capital of france": "Paris"})).run(benchmark)


def test_save_then_list(db, tmp_benchmark):
    run_id = db.save_run(_run(tmp_benchmark), notes="unit test")
    (row,) = db.runs()
    assert row["id"] == run_id and row["notes"] == "unit test"
    assert row["dataset_version"] == tmp_benchmark.version


def test_results_and_scores_are_linked(db, tmp_benchmark):
    run_id = db.save_run(_run(tmp_benchmark))
    assert len(db.results(run_id)) == len(tmp_benchmark)
    assert {s["result_id"] for s in db.scores(run_id)} <= {r["id"] for r in db.results(run_id)}


def test_export_round_trip(db, tmp_benchmark, tmp_path):
    run_id = db.save_run(_run(tmp_benchmark))
    data = db.export_run(run_id)
    assert data["run"]["id"] == run_id
    assert all("metrics" in r for r in data["results"])
    path = db.export_json(run_id, tmp_path / "out.json")
    assert path.exists() and path.stat().st_size > 0


def test_summary_rebuilt_from_db_matches_the_original(db, tmp_benchmark):
    original = _run(tmp_benchmark)
    run_id = db.save_run(original)
    restored = summary_from_db(db, run_id)
    assert restored.pass_rate == original.pass_rate
    assert restored.by_category() == original.by_category()
    assert restored.model == original.model


def test_latest_run_lookup(db, tmp_benchmark):
    db.save_run(_run(tmp_benchmark))
    second = db.save_run(_run(tmp_benchmark))
    assert db.latest_run_for("fake:fake-v1")["id"] == second
