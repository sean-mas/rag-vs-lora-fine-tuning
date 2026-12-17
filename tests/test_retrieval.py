"""Retrieval keeps source metadata, applies the gate, and its metrics add up (hash embedder, no downloads)."""

import pytest

from hybrid_support.config import Settings
from hybrid_support.documents import load_chunks
from hybrid_support.retrieval import HashEmbedder, Retriever
from hybrid_support.retrieval_eval import CaseRetrieval, calibrate, gate_accuracy, score_case


@pytest.fixture(scope="module")
def retriever():
    return Retriever(Settings(top_k=3, min_score=0.3), embedder=HashEmbedder())


def test_every_chunk_keeps_its_metadata():
    chunks = load_chunks()
    assert {c.document_id for c in chunks} == {
        "account-security",
        "incidents",
        "refunds",
        "response-style",
        "shipping",
        "subscriptions",
    }
    for c in chunks:
        assert c.chunk_id == f"{c.document_id}-{c.position}"
        assert c.title and c.text and "\n" not in c.text


def test_metadata_survives_vector_storage(retriever):
    payload = retriever.db.retrieve("policies", ids=[0], with_payload=True)[0].payload
    assert set(payload) == {"chunk_id", "document_id", "title", "position", "text"}
    hit = retriever.search("duplicate payment invoice number", 1)[0]
    assert hit.chunk.document_id == "refunds" and hit.rank == 1


def test_gate_abstains_below_threshold(retriever):
    assert retriever.retrieve("cafeteria menu bicycle parking", min_score=0.99).abstained
    r = retriever.retrieve("duplicate payment invoice number", min_score=0.0)
    assert not r.abstained and "[refunds]" in r.evidence()


def test_recall_mrr_and_precision(retriever):
    case = {
        "id": "x",
        "question": "duplicate payment invoice number payment references",
        "expected_sources": ["refunds"],
        "should_abstain": False,
    }
    row = score_case(case, "t", retriever)
    assert row.recall == 1.0 and row.reciprocal_rank == 1.0
    assert 0 < row.context_precision <= 1


def _row(top, abstain, recall=1.0):
    return CaseRetrieval("x", "t", abstain, [], [], [top], top, None if abstain else recall, None, None)


def test_calibration_picks_the_middle_of_the_widest_run():
    rows = [_row(0.2, True), _row(0.3, True), _row(0.6, False), _row(0.7, False)]
    choice = calibrate(rows)
    assert choice["calibration_accuracy"] == 1.0
    assert choice["tied_range"] == [0.31, 0.6] and choice["threshold"] == 0.45
    assert gate_accuracy(rows, choice["threshold"]) == 1.0
