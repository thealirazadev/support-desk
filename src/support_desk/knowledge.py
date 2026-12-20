"""The help-center index: markdown pages split by heading, searched with BM25.

BM25 is enough for a help center of a few hundred pages, needs no embedding service, and gives a
score we can threshold: when nothing scores well, the ticket goes to a person instead of the model
being asked to answer from nothing.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "our",
        "the",
        "to",
        "we",
        "what",
        "when",
        "where",
        "which",
        "will",
        "with",
        "you",
        "your",
    ]
)


def tokens(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    text: str
    source: str


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


def split_markdown(source: str, text: str) -> list[Passage]:
    """One passage per ``#``/``##`` section, keyed ``<file stem>#<n>``."""
    stem = Path(source).stem
    passages: list[Passage] = []
    title = stem.replace("-", " ").title()
    lines: list[str] = []

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            passages.append(Passage(f"{stem}#{len(passages) + 1}", title, body, source))

    for line in text.splitlines():
        if line.startswith(("# ", "## ")):
            flush()
            title, lines = line.lstrip("#").strip(), []
        else:
            lines.append(line)
    flush()
    return passages


class KnowledgeBase:
    def __init__(self, passages: list[Passage], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.passages = passages
        self.k1, self.b = k1, b
        self._docs = [Counter(tokens(f"{p.title} {p.title} {p.text}")) for p in passages]
        self._lengths = [sum(d.values()) for d in self._docs]
        self._avg = sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        df: Counter[str] = Counter()
        for doc in self._docs:
            df.update(doc.keys())
        n = len(passages)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self._by_id = {p.id: p for p in passages}

    @classmethod
    def from_dir(cls, path: str | Path) -> KnowledgeBase:
        passages: list[Passage] = []
        for file in sorted(Path(path).glob("*.md")):
            passages += split_markdown(file.name, file.read_text(encoding="utf-8"))
        if not passages:
            raise ValueError(f"no help-center pages found in {path}")
        return cls(passages)

    def get(self, passage_id: str) -> Passage | None:
        return self._by_id.get(passage_id)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        terms = set(tokens(query))
        scored = []
        for passage, doc, length in zip(self.passages, self._docs, self._lengths, strict=True):
            score = 0.0
            for term in terms:
                tf = doc.get(term, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / self._avg)
                    score += self._idf[term] * tf * (self.k1 + 1) / norm
            if score > 0:
                scored.append(Hit(passage, round(score, 4)))
        scored.sort(key=lambda h: (-h.score, h.passage.id))
        return scored[:k]
