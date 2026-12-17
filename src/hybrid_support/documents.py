"""Load the Markdown policies and cut them into citable chunks.

The policies are short (50-75 words per paragraph), so one paragraph is one chunk:
it keeps each condition with its consequence. Every chunk carries the metadata the
brief requires: document ID, title, chunk position and source text.
"""

import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import KB_DIR


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # f"{document_id}-{position}"
    document_id: str  # file stem, the ID answers cite in square brackets
    title: str  # the H1 heading
    position: int  # 0-based order inside the document
    text: str

    @property
    def embed_text(self) -> str:
        """Text sent to the embedder: the title adds topic words to short paragraphs."""
        return f"{self.title}. {self.text}"

    def as_dict(self) -> dict:
        return asdict(self)


def load_chunks(kb_dir: Path = KB_DIR) -> list[Chunk]:
    chunks = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        match = re.search(r"^#\s+(.+)$", raw, flags=re.MULTILINE)
        title = match.group(1).strip() if match else path.stem
        body = re.sub(r"^#\s+.+$", "", raw, count=1, flags=re.MULTILINE)
        paragraphs = [" ".join(b.split()) for b in re.split(r"\n\s*\n", body) if b.strip()]
        chunks += [Chunk(f"{path.stem}-{i}", path.stem, title, i, p) for i, p in enumerate(paragraphs)]
    if not chunks:
        raise FileNotFoundError(f"No Markdown policies in {kb_dir}")
    return chunks
