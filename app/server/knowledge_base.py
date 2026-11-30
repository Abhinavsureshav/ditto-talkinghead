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


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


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
                # Boost exact title / keyword hits
                title_low = f"{ch.title} {ch.keywords}".lower()
                for qt in q_set:
                    if qt in title_low:
                        score += 1.25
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

    def concise_fallback_answer(self, query: str) -> str | None:
        """Return a crisp ~4-5s spoken answer (<=115 chars) from the top matching KB passage."""
        hits = self.search(query, top_k=2)
        if not hits or hits[0]["score"] < 1.5:
            return None
        top = hits[0]
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", top["content"]) if s.strip()]
        if not sentences:
            return None

        q_tokens = set(_tokenize(query))
        ranked = sorted(
            enumerate(sentences),
            key=lambda item: (len(q_tokens & set(_tokenize(item[1]))), -item[0]),
            reverse=True,
        )
        ans = ranked[0][1]
        if len(ans) > 115:
            # Strip parenthetical notes first so core spoken statement stays crisp
            compact = re.sub(r"\s*\([^)]*\)", "", ans).strip()
            compact = re.sub(r"\s{2,}", " ", compact)
            if 35 <= len(compact) <= 125:
                return compact
            # Otherwise trim at the first clause boundary after 45 chars
            for sep in ("; ", ", "):
                idx = compact.find(sep, 45)
                if 45 <= idx <= 115:
                    return compact[:idx].rstrip(",;") + "."
            ans = compact
        elif len(ranked) > 1 and len(ans) + 1 + len(ranked[1][1]) <= 115:
            chosen = sorted([ranked[0][0], ranked[1][0]])
            return " ".join(sentences[i] for i in chosen)
        return ans
