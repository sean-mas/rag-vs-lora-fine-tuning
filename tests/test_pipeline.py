"""The arms share evidence and the gate; only the generator input differs (stub generator, no model)."""

import pytest

from hybrid_support.config import Settings
from hybrid_support.pipeline import answer
from hybrid_support.prompts import SYSTEM, messages, training_messages
from hybrid_support.retrieval import HashEmbedder, Retriever


class StubGenerator:
    """Records what each arm sends; replies with a fixed text."""

    def __init__(self, reply: str):
        self.reply, self.calls = reply, []

    def generate(self, msgs, adapter=None):
        self.calls.append((msgs, adapter))
        return self.reply, 0.01


@pytest.fixture(scope="module")
def retriever():
    return Retriever(Settings(top_k=3, min_score=0.0), embedder=HashEmbedder())


Q = "What must support collect for a duplicate payment invoice number?"


def test_rag_arms_differ_only_in_few_shot_and_adapter(retriever):
    gen = StubGenerator("Collect the invoice number. [refunds]")
    a1 = answer(Q, "S1", retriever, gen)
    a2 = answer(Q, "S2", retriever, gen)
    a3 = answer(Q, "S3", retriever, gen, adapter="seed-42")
    assert a1.retrieved_chunks == a2.retrieved_chunks == a3.retrieved_chunks
    (m1, ad1), (m2, ad2), (m3, ad3) = gen.calls
    assert m1 == m3 and ad1 is None and ad2 is None and ad3 == "seed-42"
    assert len(m2) == len(m1) + 2  # one worked example: a user and an assistant turn
    assert m2[-1] == m1[-1]
    assert a1.status == a3.status == "answered"


def test_unretrieved_citation_is_rejected(retriever):
    a = answer(Q, "S1", retriever, StubGenerator("Collect it. [made-up-source]"))
    assert a.status == "rejected" and "unretrieved" in a.reason


def test_below_threshold_abstains_without_generating(retriever):
    gen = StubGenerator("should not be called")
    a = answer("cafeteria menu", "S3", retriever, gen, adapter="seed-42", min_score=0.99)
    assert a.status == "abstained" and a.answer == "" and not gen.calls


def test_base_only_arm_skips_retrieval(retriever):
    gen = StubGenerator("Collect the invoice number.")
    a = answer(Q, "S0", retriever, gen)
    assert a.status == "answered" and a.retrieved_sources == []
    assert "(no evidence retrieved)" in gen.calls[0][0][-1]["content"]


def test_s3_requires_an_adapter(retriever):
    with pytest.raises(ValueError):
        answer(Q, "S3", retriever, StubGenerator("x"))


def test_training_and_inference_share_the_prompt():
    row = {"question": "q?", "context": "[refunds] text", "answer": "a. [refunds]"}
    train = training_messages(row)
    assert train[:-1] == messages("q?", "[refunds] text")
    assert train[0]["content"] == SYSTEM and train[-1] == {"role": "assistant", "content": "a. [refunds]"}
