"""Statistics for pass/fail evaluations, in the standard library only.

Why each one is here:

* ``wilson_interval`` - a pass rate from n cases is an estimate. The Wilson
  score interval stays sensible at small n and at 0% / 100%, where the textbook
  normal approximation collapses to a zero-width interval.
* ``mcnemar_exact`` - when two runs answer the *same* cases, the honest test of
  "did it get worse?" looks only at the cases that changed (pass->fail vs
  fail->pass). Comparing the two rates as if they were independent samples
  throws that pairing away and is much less sensitive.
* ``paired_bootstrap_delta`` - an interval for the change in pass rate that
  respects the pairing, by resampling cases (not results) with a fixed seed so
  the report is reproducible.
* ``repeat_stats`` - one run of a non-deterministic model is one draw. Repeats
  give a mean and spread, the cases that flip between repeats, pass@k (passes at
  least once in k tries) and pass^k (passes every time: the reliability number).
"""
from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

Z95 = 1.959963984540054


def wilson_interval(passed: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    p = passed / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if passed == 0 else max(0.0, centre - half)
    hi = 1.0 if passed == n else min(1.0, centre + half)  # exact edges, no 0.9999999999999998
    return lo, hi


def mcnemar_exact(broke: int, fixed: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pairs.

    broke = cases that passed in the baseline and fail in the candidate,
    fixed = the reverse. Under "no real change" each discordant case is a fair
    coin, so the p-value is a binomial tail. Concordant cases carry no
    information about the difference and are ignored, as they should be.
    """
    n = broke + fixed
    if n == 0:
        return 1.0
    k = min(broke, fixed)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap_delta(base: Sequence[bool], cand: Sequence[bool], iterations: int = 2000,
                           seed: int = 0, z: float = Z95) -> tuple[float, float]:
    """95% percentile interval for mean(cand) - mean(base) over the same cases."""
    if len(base) != len(cand):
        raise ValueError("paired bootstrap needs the same cases in both runs")
    n = len(base)
    if n == 0:
        return 0.0, 0.0
    diffs = [int(c) - int(b) for b, c in zip(base, cand, strict=True)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(iterations))
    alpha = (1 - math.erf(z / math.sqrt(2))) / 2  # 0.025 for z=1.96
    lo = means[int(alpha * iterations)]
    hi = means[min(iterations - 1, int((1 - alpha) * iterations))]
    return lo, hi


@dataclass
class RepeatStats:
    repeats: int
    rates: list[float]
    mean: float
    stdev: float
    pass_at_k: float  # share of cases that passed at least once
    pass_hat_k: float  # share of cases that passed every time
    flaky: dict[str, float]  # case id -> share of repeats it passed (only 0 < x < 1)

    def as_text(self) -> str:
        lines = [
            f"repeats  : {self.repeats}  ({', '.join(f'{r:.1%}' for r in self.rates)})",
            f"pass rate: {self.mean:.1%} +/- {self.stdev:.1%} (stdev across repeats)",
            f"pass@{self.repeats}   : {self.pass_at_k:.1%}  (passed at least once)",
            f"pass^{self.repeats}   : {self.pass_hat_k:.1%}  (passed every time)",
        ]
        if self.flaky:
            worst = sorted(self.flaky.items(), key=lambda kv: abs(kv[1] - 0.5))[:15]
            lines.append(f"flaky cases ({len(self.flaky)}): "
                         + ", ".join(f"{cid} {share:.0%}" for cid, share in worst))
        else:
            lines.append("flaky cases: none (every case gave the same verdict in every repeat)")
        return "\n".join(lines)


def repeat_stats(runs: Sequence[dict[str, bool]]) -> RepeatStats:
    """``runs`` = one {case_id: passed} map per repeat, all over the same cases."""
    if not runs:
        raise ValueError("no runs")
    ids = set(runs[0])
    if any(set(r) != ids for r in runs[1:]):
        raise ValueError("repeats must cover exactly the same cases")
    rates = [sum(r.values()) / len(r) if r else 0.0 for r in runs]
    share = {cid: sum(r[cid] for r in runs) / len(runs) for cid in ids}
    n = len(ids) or 1
    return RepeatStats(
        repeats=len(runs),
        rates=rates,
        mean=statistics.fmean(rates),
        stdev=statistics.stdev(rates) if len(rates) > 1 else 0.0,
        pass_at_k=sum(s > 0 for s in share.values()) / n,
        pass_hat_k=sum(s == 1 for s in share.values()) / n,
        flaky={cid: s for cid, s in sorted(share.items()) if 0 < s < 1},
    )
