"""BM25 retrieval implemented with the standard library only."""
import math
import re
from collections import Counter

from .chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9äöüß]+")
_STOP = {
    "the", "a", "an", "is", "are", "of", "to", "in", "for", "and", "or", "how", "do", "i",
    "what", "when", "can", "it", "be", "by", "on", "at", "with", "my", "does", "many",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self._tokens = [tokenize(c.title + " " + c.text) for c in chunks]
        self._tf = [Counter(t) for t in self._tokens]
        self._avg = sum(len(t) for t in self._tokens) / max(len(self._tokens), 1)
        df: Counter = Counter()
        for toks in self._tokens:
            df.update(set(toks))
        n = len(chunks)
        self._idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = tokenize(query)
        scored = []
        for i, chunk in enumerate(self.chunks):
            tf, length = self._tf[i], len(self._tokens[i])
            score = 0.0
            for w in q:
                if w not in tf:
                    continue
                f = tf[w]
                denom = f + self.k1 * (1 - self.b + self.b * length / (self._avg or 1))
                score += self._idf.get(w, 0.0) * f * (self.k1 + 1) / denom
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]
