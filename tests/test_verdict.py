"""Statistics used by the verdict, on hand-made runs with known answers."""

from hybrid_support.judge import cohen_kappa
from hybrid_support.verdict import mcnemar, paired_bootstrap


def run(passes: list[bool]) -> dict:
    return {"rows": [{"id": f"c{i}", "passes": p} for i, p in enumerate(passes)]}


def test_bootstrap_point_and_interval():
    s3 = [run([True] * 8 + [False] * 2) for _ in range(5)]
    other = run([True] * 4 + [False] * 6)
    out = paired_bootstrap(s3, other, n=500)
    assert out["diff"] == 0.4
    assert out["ci95"][0] > 0 and out["ci95"][0] <= 0.4 <= out["ci95"][1]


def test_bootstrap_identical_arms_is_zero():
    same = run([True, False] * 5)
    out = paired_bootstrap([same] * 5, same, n=200)
    assert out["diff"] == 0 and out["ci95"] == [0, 0]


def test_bootstrap_is_reproducible():
    s3 = [run([i % 3 == 0 for i in range(12)]) for _ in range(5)]
    other = run([i % 2 == 0 for i in range(12)])
    assert paired_bootstrap(s3, other, n=300) == paired_bootstrap(s3, other, n=300)


def test_mcnemar_counts_discordant_cases():
    s3 = [run([True, True, False, False])] * 5
    other = run([True, False, True, False])
    out = mcnemar(s3, other)
    assert (out["s3_only"], out["other_only"]) == (1, 1) and out["p_value"] == 1.0
    lopsided = mcnemar([run([True] * 6)] * 5, run([False] * 6))
    assert lopsided["s3_only"] == 6 and lopsided["p_value"] == round(2 / 2**6, 4)


def test_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0
