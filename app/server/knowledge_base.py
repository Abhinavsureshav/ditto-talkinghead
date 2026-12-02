"""Lightweight BM25/TF-IDF + keyword Knowledge Base for grounded avatar responses."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import threading
from typing import Any


_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "is", "are", "was", "were", "the", "a", "an", "and", "or", "of", "in",
    "to", "for", "on", "with", "about", "from", "by", "as", "at", "that",
    "this", "these", "those", "it", "its", "can", "you", "tell", "me", "please",
    "explain", "define", "describe", "give", "between", "did", "do", "does",
}


def _normalize_token(tok: str) -> str:
    if tok.startswith("palaeo"):
        tok = "paleo" + tok[6:]
    if tok in {"asoka", "asokan", "ashokan"}:
        tok = "ashoka"
    return tok


def _tokenize(text: str) -> list[str]:
    return [
        _normalize_token(t)
        for t in _TOKEN_RE.findall(text.lower())
        if t not in _STOPWORDS
    ]


@dataclass
class KBChunk:
    chunk_id: str
    chapter: str
    title: str
    keywords: str
    content: str
    tokens: list[str]


class KnowledgeBase:
    """Thread-safe in-memory + disk-persisted RAG knowledge base."""

    def __init__(self, default_json_path: Path, custom_dir: Path) -> None:
        self.default_json_path = default_json_path
        self.custom_dir = custom_dir
        self.custom_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.title: str = "Knowledge Base"
        self.sources: list[dict[str, Any]] = []
        self.chunks: list[KBChunk] = []
        self._idf: dict[str, float] = {}
        self.reload()

    def reload(self) -> None:
        with self._lock:
            self.chunks.clear()
            self.sources.clear()
            if self.default_json_path.is_file():
                data = json.loads(self.default_json_path.read_text(encoding="utf-8"))
                self.title = data.get("title", "Default Knowledge Base")
                raw_chunks = data.get("chunks", [])
                for c in raw_chunks:
                    self._add_chunk_locked(
                        chunk_id=str(c.get("id", len(self.chunks))),
                        chapter=str(c.get("chapter", "")),
                        title=str(c.get("title", "")),
                        keywords=str(c.get("keywords", "")),
                        content=str(c.get("content", "")),
                    )
                self.sources.append(
                    {"name": self.title, "type": "builtin", "chunks": len(raw_chunks)}
                )

            for p in sorted(self.custom_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in {".txt", ".md", ".json"}:
                    added = self._ingest_file_locked(p)
                    self.sources.append({"name": p.name, "type": "uploaded", "chunks": added})

            self._rebuild_idf_locked()

    def _add_chunk_locked(
        self, chunk_id: str, chapter: str, title: str, keywords: str, content: str
    ) -> None:
        full_text = f"{chapter} {title} {keywords} {content}"
        self.chunks.append(
            KBChunk(
                chunk_id=chunk_id,
                chapter=chapter,
                title=title,
                keywords=keywords,
                content=content.strip(),
                tokens=_tokenize(full_text),
            )
        )

    def _rebuild_idf_locked(self) -> None:
        n_docs = max(1, len(self.chunks))
        df: dict[str, int] = {}
        for ch in self.chunks:
            for tok in set(ch.tokens):
                df[tok] = df.get(tok, 0) + 1
        self._idf = {
            tok: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for tok, freq in df.items()
        }

    def _chunk_text(self, text: str, max_chars: int = 850) -> list[str]:
        paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
        out: list[str] = []
        cur = ""
        for p in paras:
            if len(cur) + len(p) + 1 <= max_chars:
                cur = f"{cur}\n{p}".strip()
            else:
                if cur:
                    out.append(cur)
                if len(p) <= max_chars:
                    cur = p
                else:
                    for i in range(0, len(p), max_chars):
                        out.append(p[i : i + max_chars].strip())
                    cur = ""
        if cur:
            out.append(cur)
        return out

    def _ingest_file_locked(self, path: Path) -> int:
        raw = path.read_text(encoding="utf-8", errors="replace")
        pieces = self._chunk_text(raw)
        for idx, piece in enumerate(pieces):
            self._add_chunk_locked(
                chunk_id=f"{path.stem}_{idx}",
                chapter=path.name,
                title=f"{path.stem} (part {idx + 1})",
                keywords="",
                content=piece,
            )
        return len(pieces)

    def add_text(self, title: str, text: str) -> int:
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(title).name or "custom_notes.txt")
        if not safe_name.endswith((".txt", ".md")):
            safe_name += ".txt"
        target = self.custom_dir / safe_name
        target.write_text(text.strip(), encoding="utf-8")
        self.reload()
        return len(self._chunk_text(text))

    def add_file_bytes(self, filename: str, data: bytes) -> int:
        ext = Path(filename).suffix.lower()
        if ext == ".pdf":
            import io
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(data))
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            extracted = "\n\n".join(p for p in pages if p)
            if not extracted:
                raise ValueError("Could not extract readable text from PDF.")
            return self.add_text(Path(filename).stem + ".txt", extracted)
        if ext in {".txt", ".md", ".csv", ".json"}:
            return self.add_text(Path(filename).stem + ".txt", data.decode("utf-8", errors="replace"))
        raise ValueError(f"Unsupported knowledge base format: {filename}")

    def clear_custom(self) -> int:
        with self._lock:
            before = len(self.chunks)
            for p in self.custom_dir.iterdir():
                if p.is_file():
                    p.unlink()
        self.reload()
        with self._lock:
            return max(0, before - len(self.chunks))

    def status(self) -> dict[str, Any]:
        with self._lock:
            builtin_chunks = sum(
                int(s.get("chunks", 0)) for s in self.sources if s.get("type") == "builtin"
            )
            custom_chunks = sum(
                int(s.get("chunks", 0)) for s in self.sources if s.get("type") != "builtin"
            )
            return {
                "title": self.title,
                "total_chunks": len(self.chunks),
                "builtin_chunks": builtin_chunks,
                "custom_chunks": custom_chunks,
                "sources": list(self.sources),
            }

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        q_set = set(q_tokens)

        with self._lock:
            avg_dl = sum(len(c.tokens) for c in self.chunks) / max(1, len(self.chunks))
            k1 = 1.5
            b = 0.75
            scored: list[tuple[float, KBChunk]] = []
            for ch in self.chunks:
                dl = max(1, len(ch.tokens))
                tf_map: dict[str, int] = {}
                for tok in ch.tokens:
                    tf_map[tok] = tf_map.get(tok, 0) + 1
                score = 0.0
                for qt in q_set:
                    tf = tf_map.get(qt, 0)
                    if tf == 0:
                        continue
                    idf = self._idf.get(qt, 0.5)
                    score += idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avg_dl)))
                # Boost exact normalized title / keyword hits proportional to term specificity (IDF)
                title_tokens = set(_tokenize(f"{ch.title} {ch.keywords}"))
                for qt in q_set:
                    if qt in title_tokens:
                        score += 2.5 * self._idf.get(qt, 0.5)
                if score > 0:
                    scored.append((score, ch))

            scored.sort(key=lambda item: item[0], reverse=True)
            return [
                {
                    "id": ch.chunk_id,
                    "chapter": ch.chapter,
                    "title": ch.title,
                    "score": round(sc, 3),
                    "content": ch.content,
                }
                for sc, ch in scored[:top_k]
            ]

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        raw = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        merged: list[str] = []
        for piece in raw:
            if merged and re.search(r"\b[A-Z]\.$", merged[-1]):
                merged[-1] = f"{merged[-1]} {piece}"
            else:
                merged.append(piece)
        return merged

    def concise_fallback_answer(self, query: str, max_chars: int = 380) -> str | None:
        """Return a detailed, natural 2-3 sentence spoken answer from the best matching KB chunk."""
        hits = self.search(query, top_k=3)
        if not hits or hits[0]["score"] < 1.5:
            return None

        q_tokens = set(_tokenize(query))
        best_chunk_sentences: list[str] = []
        best_sent_idx = 0
        best_sent_score = -1.0

        for h_idx, hit in enumerate(hits):
            sentences = self._split_sentences(hit["content"])
            title_tokens = set(_tokenize(hit.get("title", "")))
            title_idf = sum(self._idf.get(t, 0.5) for t in (q_tokens & title_tokens))
            chunk_bonus = max(0.0, 1.5 - h_idx * 0.6) + (hit["score"] * 0.15) + (title_idf * 2.0)
            for s_idx, sent in enumerate(sentences):
                s_tokens = set(_tokenize(sent))
                overlap_idf = sum(self._idf.get(t, 0.5) for t in (q_tokens & s_tokens))
                score = (overlap_idf * 2.0) + chunk_bonus - (s_idx * 0.04)
                if score > best_sent_score:
                    best_sent_score = score
                    best_sent_idx = s_idx
                    best_chunk_sentences = sentences

        if not best_chunk_sentences:
            return None

        # Start with the highest-scoring sentence, prefer continuing forward, then backward only if short
        selected = [best_sent_idx]
        total_len = len(best_chunk_sentences[best_sent_idx])
        for idx in range(best_sent_idx + 1, len(best_chunk_sentences)):
            s_len = len(best_chunk_sentences[idx])
            if total_len + 1 + s_len <= max_chars:
                selected.append(idx)
                total_len += 1 + s_len
                if len(selected) >= 3 and total_len >= 220:
                    break
        if total_len < 180:
            for idx in range(best_sent_idx - 1, -1, -1):
                s_len = len(best_chunk_sentences[idx])
                if total_len + 1 + s_len <= max_chars:
                    selected.append(idx)
                    total_len += 1 + s_len
                    if total_len >= 200:
                        break

        selected.sort()
        return " ".join(best_chunk_sentences[i] for i in selected)
