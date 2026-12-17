"""The compared systems behind one interface.

| Arm | Retrieval | Few-shot example | Adapter |
|-----|-----------|------------------|---------|
| S0  | no        | no               | no      |
| S1  | yes       | no               | no      |
| S2  | yes       | yes              | no      |
| S3  | yes       | no               | yes     |

Every retrieval arm gets the same evidence, prompt skeleton and threshold, and passes
the same citation gate. S0 has no evidence to cite, so its answers skip the citation
requirement; its faithfulness is not comparable and the report says so.
"""

from dataclasses import asdict, dataclass

from .generation import Generator
from .metrics import ABSTAINED, ANSWERED, citations, decide_status, is_no_answer
from .prompts import messages
from .retrieval import Retriever

ARMS = {
    "S0": {"retrieval": False, "few_shot": False, "adapter": False, "label": "base model, no retrieval"},
    "S1": {"retrieval": True, "few_shot": False, "adapter": False, "label": "baseline RAG"},
    "S2": {"retrieval": True, "few_shot": True, "adapter": False, "label": "RAG + one few-shot example"},
    "S3": {"retrieval": True, "few_shot": False, "adapter": True, "label": "RAG + LoRA adapter"},
}


@dataclass
class Answer:
    arm: str
    adapter: str | None
    question: str
    status: str  # answered | abstained | rejected
    reason: str
    answer: str  # raw model text ("" when retrieval abstained before generation)
    citations: list[str]
    retrieved_sources: list[str]
    retrieved_chunks: list[str]
    top_score: float | None
    seconds: float

    def as_dict(self) -> dict:
        return asdict(self)


def answer(
    question: str,
    arm: str,
    retriever: Retriever | None,
    generator: Generator,
    adapter: str | None = None,
    min_score: float | None = None,
) -> Answer:
    spec = ARMS[arm]
    if spec["adapter"] and not adapter:
        raise ValueError(f"{arm} needs an adapter name")
    adapter = adapter if spec["adapter"] else None
    if not spec["retrieval"]:
        text, secs = generator.generate(messages(question, ""), None)
        status = ABSTAINED if is_no_answer(text) else ANSWERED
        reason = "model declined" if status == ABSTAINED else "no retrieval, no citation gate"
        return Answer(arm, None, question, status, reason, text, citations(text), [], [], None, secs)

    ret = retriever.retrieve(question, min_score)
    sources = ret.source_ids
    chunks = [h.chunk.chunk_id for h in ret.hits]
    if ret.abstained:
        return Answer(
            arm, adapter, question, ABSTAINED, "below threshold", "", [], sources, chunks, ret.top_score, 0.0
        )
    text, secs = generator.generate(messages(question, ret.evidence(), spec["few_shot"]), adapter)
    status, reason = decide_status(text, sources, False)
    return Answer(
        arm, adapter, question, status, reason, text, citations(text), sources, chunks, ret.top_score, secs
    )
