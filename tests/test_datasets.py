"""Data contracts: the three layers stay separate and the eval sets stay frozen."""

import json

import pytest

from hybrid_support import datasets as d
from hybrid_support.metrics import normalize


def test_data_contracts_hold():
    rep = d.validate()
    errors = [e for e in rep.errors if "eval.lock" not in e and "after freeze" not in e]
    assert not errors, errors


def test_eval_sets_match_eval_lock():
    """Fails when an eval file changes after the owner froze the sets at M1."""
    assert not d.lock_mismatches(), d.lock_mismatches()


def test_set_sizes_match_the_spec():
    assert len(d.load_cases("cases")) == 14
    assert len(d.load_cases("calibration")) == 8
    assert len(d.load_cases("stress")) == 40
    assert len(d.load_cases("counterfactual")) == 12
    assert len(d.load_everyday()) == 20
    assert len(d.load_benchmark()) == 100


def test_counterfactual_values_differ_from_the_real_policies():
    kb, cf = d.load_kb(), d.load_kb(d.EVAL_DIR / "counterfactual_kb")
    for case in d.load_cases("counterfactual"):
        src = case["expected_sources"][0]
        old, new = case["changed_value"]["policy"], case["changed_value"]["counterfactual"]
        assert normalize(old) in normalize(kb[src]), f"{case['id']}: old value not in real policy"
        assert normalize(new) in normalize(cf[src]), f"{case['id']}: new value not in counterfactual policy"
        assert normalize(new) not in normalize(kb[src]), f"{case['id']}: new value already in real policy"


def test_memorized_flag_matches_training_data():
    training = " ".join(r["answer"] + " " + r["context"] for r in d.load_training()).lower()
    for case in d.load_cases("counterfactual"):
        old_in_training = any(alt in training for t in case["stale_terms"] for alt in t.lower().split("|"))
        assert old_in_training == case["memorized"], case["id"]


def test_contamination_check_catches_a_paraphrased_training_question(tmp_path):
    training = [{"id": "t1", "question": "How long does express shipping normally take?", "answer": "x"}]
    sets = {"stress": [{"id": "s1", "question": "How long does express shipping usually take?"}]}
    assert d.contamination(sets, training)


def test_lock_detects_an_edit(monkeypatch, tmp_path):
    (tmp_path / "a.json").write_text("[]")
    monkeypatch.setattr(d, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(d, "LOCK_FILE", tmp_path / "eval.lock")
    d.write_lock()
    assert d.lock_mismatches() == []
    (tmp_path / "a.json").write_text(json.dumps([{"id": "new"}]))
    assert d.lock_mismatches() == ["changed after freeze: a.json"]


@pytest.mark.parametrize("name", ["calibration", "stress", "counterfactual"])
def test_every_new_case_has_a_reference_answer(name):
    assert all(c["reference_answer"] for c in d.load_cases(name))
