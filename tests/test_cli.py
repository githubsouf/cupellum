from cupellum.cli import main


def test_run_then_list_then_show(tmp_path, tmp_benchmark, capsys):
    db = str(tmp_path / "cli.db")
    assert main(["--db", db, "run", "--model", "fake",
                 "--benchmark", str(tmp_benchmark.path)]) == 0
    assert "pass rate" in capsys.readouterr().out

    assert main(["--db", db, "runs"]) == 0
    assert "fake:fake-v1" in capsys.readouterr().out

    assert main(["--db", db, "show", "--run", "1", "--failures-only"]) == 0


def test_fail_under_is_a_gate(tmp_path, tmp_benchmark):
    db = str(tmp_path / "gate.db")
    args = ["--db", db, "run", "--model", "fake", "--benchmark", str(tmp_benchmark.path)]
    assert main(args + ["--fail-under", "0.0"]) == 0
    assert main(args + ["--fail-under", "1.0"]) == 1


def test_compare_two_stored_runs(tmp_path, tmp_benchmark):
    db = str(tmp_path / "cmp.db")
    for _ in range(2):
        main(["--db", db, "run", "--model", "fake", "--benchmark", str(tmp_benchmark.path)])
    assert main(["--db", db, "compare", "--baseline", "1", "--candidate", "2"]) == 0


def test_export_writes_json(tmp_path, tmp_benchmark):
    db = str(tmp_path / "exp.db")
    main(["--db", db, "run", "--model", "fake", "--benchmark", str(tmp_benchmark.path)])
    out = tmp_path / "run.json"
    assert main(["--db", db, "export", "--run", "1", "--out", str(out)]) == 0
    assert out.exists()


def test_a_missing_benchmark_is_a_clean_error(tmp_path, capsys):
    assert main(["--db", str(tmp_path / "x.db"), "run", "--benchmark", "nope.jsonl"]) == 2
    assert "error" in capsys.readouterr().err
