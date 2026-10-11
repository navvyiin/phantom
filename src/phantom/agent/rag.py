"""Small auditable lexical RAG index over Markdown/text knowledge notes."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
from collections import Counter


@dataclass(frozen=True)
class KnowledgeChunk:
    source: str
    chunk_id: str
    text: str


class LexicalKnowledgeBase:
    """Deterministic token-retrieval baseline with source paths on every result."""
    def __init__(self, chunks: list[KnowledgeChunk]) -> None:
        if not chunks: raise ValueError("Knowledge base needs at least one chunk")
        self.chunks = chunks
        self.tokens = [self._tokens(c.text) for c in chunks]
        self.doc_freq: Counter[str] = Counter()
        for words in self.tokens: self.doc_freq.update(set(words))

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    @classmethod
    def from_directory(cls, path: str | Path, *, chunk_chars: int = 1400, overlap_chars: int = 150) -> "LexicalKnowledgeBase":
        if chunk_chars < 100 or not 0 <= overlap_chars < chunk_chars: raise ValueError("Invalid chunk size/overlap")
        chunks=[]; base=Path(path)
        for file in sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in {".md",".txt"}):
            content=file.read_text(encoding="utf-8",errors="replace")
            start=0; part=0
            while start < len(content):
                end=min(start+chunk_chars,len(content)); text=content[start:end].strip()
                if text: chunks.append(KnowledgeChunk(str(file.relative_to(base)),f"{file.stem}:{part}",text))
                if end==len(content): break
                start=end-overlap_chars; part+=1
        return cls(chunks)

    def search(self, query: str, *, top_k: int = 5) -> list[dict[str, str | float]]:
        q=set(self._tokens(query))
        if not q or top_k < 1: return []
        n=len(self.chunks); ranked=[]
        for chunk, words in zip(self.chunks,self.tokens,strict=True):
            tf=Counter(words); score=0.0
            for term in q:
                if tf[term]:
                    idf=1.0+__import__("math").log((n+1)/(self.doc_freq[term]+1))
                    score += idf * tf[term]/(tf[term]+1.2)
            if score>0: ranked.append({"source":chunk.source,"chunk_id":chunk.chunk_id,"text":chunk.text,"score":score})
        return sorted(ranked,key=lambda row:float(row["score"]),reverse=True)[:top_k]


def run_tool_agent_with_rag(
    *, question: str, knowledge_base: LexicalKnowledgeBase, top_k: int = 5, **agent_kwargs: object,
) -> dict[str, object]:
    """Retrieve versioned method notes, then pass them to the tool-grounded agent.

    This wraps the retrieval and inference steps so RAG cannot be accidentally
    omitted by the caller. The database tools remain the source of quantitative
    scene facts; retrieved documents provide method and product context only.
    ``agent_kwargs`` are the remaining arguments accepted by ``run_tool_agent``.
    """
    if "retrieved_context" in agent_kwargs:
        raise ValueError("retrieved_context is assembled by this RAG wrapper")
    from phantom.agent.runner import run_tool_agent

    hits = knowledge_base.search(question, top_k=top_k)
    context_parts = [
        f"[Knowledge source: {hit['source']} | chunk: {hit['chunk_id']}]\n{hit['text']}"
        for hit in hits
    ]
    context = "\n\n".join(context_parts)
    result = run_tool_agent(
        question=question, retrieved_context=context, **agent_kwargs,  # type: ignore[arg-type]
    )
    result["rag_sources"] = [
        {"source": hit["source"], "chunk_id": hit["chunk_id"], "score": hit["score"]}
        for hit in hits
    ]
    result["rag_chunks_retrieved"] = len(hits)
    return result
