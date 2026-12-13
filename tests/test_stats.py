import sqlite3

import pytest

from cupellum.cli import main
from cupellum.evaluation.stats import (
    mcnemar_exact,
    paired_bootstrap_delta,
    repeat_stats,
    wilson_interval,
)
from cupellum.storage.database import Database

# -- Wilson interval ---------------------------------------------------------------

def test_wilson_matches_reference_values():
    lo, hi = wilson_interval(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    lo, hi = wilson_interval(81, 100)
    assert lo == pytest.approx(0.7222, abs=1e-4) and hi == pytest.approx(0.8749, abs=1e-4)


def test_wilson_is_not_degenerate_at_the_edges():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-4)  # normal approx would say [0, 0]
    lo, hi = wilson_interval(27, 27)
    assert hi == 1.0 and lo == pytest.approx(0.8754, abs=1e-4)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_wilson_narrows_with_more_cases():
    small = wilson_interval(8, 10)
    big = wilson_interval(800, 1000)
    assert (big[1] - big[0]) < (small[1] - small[0]) / 5


# -- McNemar -----------------------------------------------------------------------

def test_mcnemar_exact_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 0) == pytest.approx(2 / 32)  # 5 broke, 0 fixed: not < 0.05
    assert mcnemar_exact(9, 1) == pytest.approx(2 * 11 / 1024)
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(1, 9) == mcnemar_exact(9, 1)


# -- paired bootstrap ----------------------------------------------------------------

def test_bootstrap_is_reproducible_and_brackets_the_delta():
    base = [True] * 40 + [False] * 10
    cand = [True] * 30 + [False] * 20
    a = paired_bootstrap_delta(base, cand)
    assert a == paired_bootstrap_delta(base, cand)  # fixed seed
    assert a[0] <= -0.2 <= a[1] and a[1] < 0


def test_bootstrap_of_identical_runs_is_zero_width():
    runs = [True, False, True]
    assert paired_bootstrap_delta(runs, runs) == (0.0, 0.0)
    with pytest.raises(ValueError):
        paired_bootstrap_delta([True], [True, False])


# -- repeats ---------------------------------------------------------------------------

def test_repeat_stats_finds_flaky_cases_and_pass_at_k():
    runs = [{"a": True, "b": True, "c": False},
            {"a": True, "b": False, "c": False},
            {"a": True, "b": True, "c": False}]
    s = repeat_stats(runs)
    assert s.repeats == 3
    assert s.mean == pytest.approx((2 / 3 + 1 / 3 + 2 / 3) / 3)
    assert s.flaky == {"b": pytest.approx(2 / 3)}
    assert s.pass_at_k == pytest.approx(2 / 3)  # a and b passed at least once
    assert s.pass_hat_k == pytest.approx(1 / 3)  # only a passed every time
    assert "pass^3" in s.as_text() and "b 67%" in s.as_text()


def test_repeat_stats_refuses_different_case_sets():
    with pytest.raises(ValueError):
        repeat_stats([{"a": True}, {"b": True}])


# -- storage migration -------------------------------------------------------------------

def test_a_v1_database_is_migrated_in_place(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE runs (id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL,
            finished_at TEXT NOT NULL, model TEXT NOT NULL, dataset_version TEXT NOT NULL,
            n_cases INTEGER NOT NULL, pass_rate REAL NOT NULL, avg_latency_ms REAL NOT NULL,
            judge TEXT, git_commit TEXT, notes TEXT);
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        INSERT INTO meta VALUES ('schema_version', '1');
        INSERT INTO runs (started_at, finished_at, model, dataset_version, n_cases, pass_rate,
                          avg_latency_ms) VALUES ('t', 't', 'm', 'd@1', 1, 1.0, 1.0);
    """)
    con.commit()
    con.close()
    with Database(path) as db:
        assert db.run(1)["run_group"] is None  # old row kept, new column present
        version = db.conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        assert version[0] == "2"


# -- CLI -------------------------------------------------------------------------------------

def test_cli_repeats_then_variance(tmp_path, tmp_benchmark, capsys):
    db = str(tmp_path / "rep.db")
    assert main(["--db", db, "run", "--model", "fake", "--benchmark", str(tmp_benchmark.path),
                 "--repeats", "3"]) == 0
    out = capsys.readouterr().out
    assert "95% CI" in out and "pass^3" in out and "flaky cases: none" in out
    group = out.split("(group ")[1].split(")")[0]
    assert main(["--db", db, "variance", "--group", group]) == 0
    assert "runs #1, #2, #3" in capsys.readouterr().out
    assert main(["--db", db, "variance", "--group", "nope"]) == 2


def test_cli_repeats_respect_the_call_budget(tmp_path, tmp_benchmark, monkeypatch, capsys):
    from cupellum.config import settings

    monkeypatch.setattr(settings, "max_calls_per_run", 5)
    assert main(["--db", str(tmp_path / "b.db"), "run", "--model", "fake",
                 "--benchmark", str(tmp_benchmark.path), "--repeats", "2"]) == 2
    assert "2 repeats x 3 cases" in capsys.readouterr().err


def test_cli_compare_refuses_mismatched_runs(tmp_path, tmp_benchmark, capsys):
    db = str(tmp_path / "mm.db")
    bench = str(tmp_benchmark.path)
    main(["--db", db, "run", "--model", "fake", "--benchmark", bench])
    main(["--db", db, "run", "--model", "fake", "--benchmark", bench, "--limit", "2"])
    capsys.readouterr()
    assert main(["--db", db, "compare", "--baseline", "1", "--candidate", "2"]) == 2
    assert "dataset versions differ" in capsys.readouterr().err
    assert main(["--db", db, "compare", "--baseline", "1", "--candidate", "2",
                 "--allow-mismatch"]) == 0
    out = capsys.readouterr().out
    assert "excluded (only in baseline): 1 case(s): a3" in out and "McNemar" in out
