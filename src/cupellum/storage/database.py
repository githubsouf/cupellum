"""SQLite storage. One file, no server, versioned by schema_version.

Three tables:
    runs          one row per evaluation run (model + dataset + totals)
    results       one row per test case inside a run
    metric_scores one row per check inside a result
That shape is what lets the dashboard answer "which check fails most often on
this model?" without re-running anything.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

SCHEMA_VERSION = 2  # 2: runs.run_group (repeated runs)

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at       TEXT NOT NULL,
    finished_at      TEXT NOT NULL,
    model            TEXT NOT NULL,
    dataset_version  TEXT NOT NULL,
    n_cases          INTEGER NOT NULL,
    pass_rate        REAL NOT NULL,
    avg_latency_ms   REAL NOT NULL,
    judge            TEXT,
    git_commit       TEXT,
    notes            TEXT,
    run_group        TEXT
);
CREATE TABLE IF NOT EXISTS results (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    case_id     TEXT NOT NULL,
    category    TEXT NOT NULL,
    prompt      TEXT NOT NULL,
    expected    TEXT,
    response    TEXT NOT NULL,
    latency_ms  REAL NOT NULL,
    passed      INTEGER NOT NULL,
    error       TEXT
);
CREATE TABLE IF NOT EXISTS metric_scores (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    result_id  INTEGER NOT NULL REFERENCES results(id) ON DELETE CASCADE,
    metric     TEXT NOT NULL,
    score      REAL NOT NULL,
    passed     INTEGER NOT NULL,
    detail     TEXT
);
CREATE INDEX IF NOT EXISTS idx_results_run ON results(run_id);
CREATE INDEX IF NOT EXISTS idx_scores_result ON metric_scores(result_id);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self._migrate()
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        self.conn.commit()

    def _migrate(self) -> None:
        """Bring a database written by an older Cupellum up to SCHEMA_VERSION, in place."""
        cols = {row["name"] for row in self.conn.execute("PRAGMA table_info(runs)")}
        if "run_group" not in cols:  # v1 -> v2
            self.conn.execute("ALTER TABLE runs ADD COLUMN run_group TEXT")

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- writing ----------------------------------------------------------
    def save_run(self, summary, judge: str | None = None, git_commit: str | None = None,
                 notes: str | None = None, run_group: str | None = None) -> int:
        cur = self.conn.execute(
            """INSERT INTO runs (started_at, finished_at, model, dataset_version, n_cases,
                                 pass_rate, avg_latency_ms, judge, git_commit, notes, run_group)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (summary.started_at, summary.finished_at, summary.model, summary.dataset_version,
             summary.n, summary.pass_rate, summary.avg_latency_ms, judge, git_commit, notes,
             run_group),
        )
        run_id = cur.lastrowid
        for r in summary.results:
            rcur = self.conn.execute(
                """INSERT INTO results (run_id, case_id, category, prompt, expected,
                                        response, latency_ms, passed, error)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (run_id, r.case.id, r.case.category, r.case.prompt, r.case.expected,
                 r.response, r.latency_ms, int(r.passed), r.error),
            )
            self.conn.executemany(
                "INSERT INTO metric_scores (result_id, metric, score, passed, detail) "
                "VALUES (?,?,?,?,?)",
                [(rcur.lastrowid, m.metric, m.score, int(m.passed), m.detail) for m in r.metrics],
            )
        self.conn.commit()
        summary.run_id = run_id
        return run_id

    # --- reading ----------------------------------------------------------
    def runs(self, limit: int = 100) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()

    def run(self, run_id: int) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()

    def latest_run_for(self, model: str, dataset_version: str | None = None):
        sql = "SELECT * FROM runs WHERE model = ?"
        args: list = [model]
        if dataset_version:
            sql += " AND dataset_version = ?"
            args.append(dataset_version)
        return self.conn.execute(sql + " ORDER BY id DESC LIMIT 1", args).fetchone()

    def runs_in_group(self, run_group: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM runs WHERE run_group = ? ORDER BY id", (run_group,)
        ).fetchall()

    def results(self, run_id: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM results WHERE run_id = ? ORDER BY id", (run_id,)
        ).fetchall()

    def scores(self, run_id: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            """SELECT s.*, r.case_id, r.category FROM metric_scores s
               JOIN results r ON r.id = s.result_id WHERE r.run_id = ? ORDER BY s.id""",
            (run_id,),
        ).fetchall()

    def export_run(self, run_id: int) -> dict:
        """Everything about one run as plain JSON-able data (for reports / CI artifacts)."""
        run = self.run(run_id)
        if run is None:
            raise ValueError(f"run {run_id} not found")
        scores_by_result: dict[int, list] = {}
        for s in self.scores(run_id):
            scores_by_result.setdefault(s["result_id"], []).append(dict(s))
        return {
            "run": dict(run),
            "results": [
                {**dict(r), "metrics": scores_by_result.get(r["id"], [])}
                for r in self.results(run_id)
            ],
        }

    def export_json(self, run_id: int, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.export_run(run_id), indent=2), encoding="utf-8")
        return path
