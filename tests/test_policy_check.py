"""A policy value change marks exactly the training rows that quote the old value."""

from hybrid_support.policy_check import check_sentence, stale_training_rows
from hybrid_support.retrieval_eval import counterfactual_kb


def test_current_policies_flag_nothing():
    assert stale_training_rows() == []


def test_changed_values_flag_the_rows_that_quote_them():
    ids = {r["id"] for r in stale_training_rows(counterfactual_kb())}
    assert {"train-refund-01", "train-refund-02", "train-subscription-02"} <= ids
    assert "train-security-01" not in ids  # its policy text did not change


def test_sentence_check():
    policy = [
        "Standard purchases are refundable within 45 calendar days when the customer provides the order ID."
    ]
    assert "value changed" in check_sentence(
        "Standard purchases are refundable within 30 calendar days.", policy
    )
    assert check_sentence("Standard purchases are refundable within 45 calendar days.", policy) is None
    assert check_sentence("Answer directly and cite the policy.", policy) is None  # style hint, not a rule
