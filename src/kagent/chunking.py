"""Split markdown documents into paragraph-based chunks that keep their source and title."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    title: str
    text: str


def chunk_markdown(source: str, text: str) -> list[Chunk]:
    """One chunk per non-empty paragraph. The first '# ' heading becomes the title."""
    title = source
    paragraphs = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        if block.startswith("# "):
            title = block[2:].strip()
            rest = block.split("\n", 1)
            if len(rest) == 1:
                continue
            block = rest[1].strip()
        paragraphs.append(block)
    return [
        Chunk(chunk_id=f"{source}#{i}", source=source, title=title, text=p)
        for i, p in enumerate(paragraphs)
    ]


def load_directory(path: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for file in sorted(Path(path).glob("*.md")):
        chunks.extend(chunk_markdown(file.name, file.read_text(encoding="utf-8")))
    return chunks
