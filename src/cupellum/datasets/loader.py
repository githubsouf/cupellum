"""Benchmark loading + versioning.

A benchmark is a .jsonl file: one test case per line. It carries a content hash,
so a result row can always be traced back to the exact dataset that produced it.
Change one character in the file -> different hash -> you know the comparison is
not apples to apples.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TestCase:
    id: str
    prompt: str
    category: str = "general"
    system: str | None = None
    expected: str | None = None
    checks: list[dict] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    context: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> TestCase:
        missing = {"id", "prompt"} - d.keys()
        if missing:
            raise ValueError(f"test case is missing {sorted(missing)}: {d}")
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class Benchmark:
    name: str
    path: Path
    cases: list[TestCase]
    sha256: str

    @property
    def version(self) -> str:
        """Short, human-readable dataset version: name@hash."""
        return f"{self.name}@{self.sha256[:8]}"

    def __len__(self) -> int:
        return len(self.cases)

    def categories(self) -> list[str]:
        return sorted({c.category for c in self.cases})

    def filter(self, category: str | None = None, limit: int | None = None) -> Benchmark:
        cases = [c for c in self.cases if category is None or c.category == category]
        return Benchmark(self.name, self.path, cases[:limit], self.sha256)


def load_benchmark(path: str | Path) -> Benchmark:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"benchmark not found: {path}")
    raw = path.read_bytes()
    cases, seen = [], set()
    for n, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            case = TestCase.from_dict(json.loads(line))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"{path.name} line {n}: {exc}") from exc
        if case.id in seen:
            raise ValueError(f"{path.name} line {n}: duplicate case id {case.id!r}")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise ValueError(f"{path.name} contains no test case")
    return Benchmark(path.stem, path, cases, hashlib.sha256(raw).hexdigest())
