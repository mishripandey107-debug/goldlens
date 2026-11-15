"""Heading-aware chunking for markdown / text documents."""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class Chunk:
    id: int
    text: str
    source: str   # file name
    heading: str  # nearest markdown heading


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, body) sections."""
    sections: list[tuple[str, list[str]]] = [("Introduction", [])]
    for line in text.splitlines():
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            sections.append((m.group(2).strip(), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(b).strip()) for h, b in sections if "\n".join(b).strip()]


def _window(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if len(words) <= size:
        return [words]
    step = max(size - overlap, 1)
    return [words[i : i + size] for i in range(0, len(words), step) if words[i : i + size]]


def chunk_text(text: str, source: str, size: int = 140, overlap: int = 30, start_id: int = 0) -> list[Chunk]:
    chunks: list[Chunk] = []
    cid = start_id
    for heading, body in _split_sections(text):
        words = body.split()
        for piece in _window(words, size, overlap):
            # Prefix the heading so the chunk is self-describing for retrieval.
            chunks.append(Chunk(cid, f"{heading}: {' '.join(piece)}", source, heading))
            cid += 1
    return chunks


def load_corpus(folder: Path, size: int = 140, overlap: int = 30) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8")
        chunks.extend(chunk_text(text, path.name, size, overlap, start_id=len(chunks)))
    return chunks


def to_dicts(chunks: list[Chunk]) -> list[dict]:
    return [asdict(c) for c in chunks]
