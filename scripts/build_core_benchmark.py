"""Build benchmarks/core.jsonl from pinned public sources plus generated cases.

    python scripts/build_core_benchmark.py            # write the file
    python scripts/build_core_benchmark.py --check    # exit 1 if the file is out of date

The two source files are pinned to an exact Hugging Face revision and verified by
SHA-256 before use, so the same command always produces the same bytes, and the
benchmark's content hash (its version) only changes when the recipe does.
Reading parquet needs pyarrow (``pip install pyarrow``).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cupellum.datasets.build import SEED, build_core, to_jsonl  # noqa: E402

SOURCES = {
    "gsm8k": {
        "url": "https://huggingface.co/datasets/openai/gsm8k/resolve/"
               "740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet",
        "sha256": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    },
    "mmlu": {
        "url": "https://huggingface.co/datasets/cais/mmlu/resolve/"
               "c30699e8356da336a370243923dbaf21066bb9fe/all/test-00000-of-00001.parquet",
        "sha256": "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
    },
}


def fetch(name: str, cache: Path) -> Path:
    src = SOURCES[name]
    path = cache / f"{name}_test.parquet"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name} ...", file=sys.stderr)
        with urllib.request.urlopen(src["url"], timeout=300) as resp:  # noqa: S310 - pinned https
            path.write_bytes(resp.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != src["sha256"]:
        raise SystemExit(f"{path}: sha256 {digest} does not match the pinned {src['sha256']}")
    return path


def read_rows(path: Path) -> list[dict]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("reading the sources needs pyarrow: pip install pyarrow") from exc
    return pq.read_table(path).to_pylist()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "core.jsonl")
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "sources")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--check", action="store_true", help="compare instead of writing")
    args = ap.parse_args()

    cases = build_core(read_rows(fetch("gsm8k", args.cache)),
                       read_rows(fetch("mmlu", args.cache)), args.seed)
    text = to_jsonl(cases)
    if args.check:
        current = args.out.read_text(encoding="utf-8") if args.out.exists() else ""
        if current != text:
            print(f"{args.out} is out of date: run scripts/build_core_benchmark.py")
            return 1
        print(f"{args.out} is up to date ({len(cases)} cases)")
        return 0
    args.out.write_text(text, encoding="utf-8", newline="\n")
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()[:8]
    print(f"wrote {len(cases)} cases to {args.out} (version {args.out.stem}@{sha})")
    for category, n in sorted(Counter(c["category"] for c in cases).items()):
        print(f"  {category:<22} {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
