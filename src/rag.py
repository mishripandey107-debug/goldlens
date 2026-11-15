"""The RAG pipeline: retrieve -> build grounded prompt -> generate -> return answer + sources."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config, llm
from .chunker import load_corpus, to_dicts
from .retriever import Hit, Retriever

SYSTEM_PROMPT = """You are AurumIQ, an educational assistant about gold-backed tokens, blockchain \
and the BINGOLD / BIGOD project.

Rules:
1. Answer ONLY from the numbered CONTEXT passages. If the context does not contain the answer, say you \
don't have that information and suggest checking the official website (bingold.to). Never invent figures, \
dates, prices, partnerships or promises.
2. Cite the passages you used with bracketed numbers like [1] or [2][3].
3. Explain simply. Assume the reader is new to blockchain unless they show otherwise. Define jargon in one line.
4. You do not give investment, tax or legal advice and you never predict prices. If asked "should I buy", \
explain the considerations and the risks instead, and note that this is not financial advice.
5. Stay on topic: gold tokens, blockchain, crypto basics, and BINGOLD/BIGOD. Politely decline anything else.
6. Keep answers concise: short paragraphs, or a short list when listing items."""

OFF_TOPIC_REPLY = (
    "I couldn't find that in my knowledge base. I can help with what BINGOLD and the BIGOD token are, "
    "how gold-backed tokens and blockchains work, and the risks to understand. For anything else about the "
    "project, please check the official website: bingold.to."
)


@dataclass
class Answer:
    text: str
    sources: list[Hit] = field(default_factory=list)
    grounded: bool = True


class RAGBot:
    def __init__(self):
        self.retriever = self._load_or_build()

    @staticmethod
    def _load_or_build() -> Retriever:
        if (config.INDEX_DIR / "meta.json").exists():
            return Retriever.load(config.INDEX_DIR)
        chunks = to_dicts(load_corpus(config.KNOWLEDGE_DIR, config.CHUNK_WORDS, config.CHUNK_OVERLAP))
        r = Retriever()
        r.build(chunks)
        r.save(config.INDEX_DIR)
        return r

    @staticmethod
    def _format_context(hits: list[Hit]) -> str:
        return "\n\n".join(f"[{i}] (source: {h.source})\n{h.text}" for i, h in enumerate(hits, 1))

    def _retrieval_query(self, question: str, history: list[dict]) -> str:
        """Fold the previous user turn in so follow-ups like 'and how many exist?' still retrieve well."""
        prev = [m["content"] for m in history if m["role"] == "user"]
        return f"{prev[-1]} {question}" if prev else question

    def ask(self, question: str, history: list[dict] | None = None) -> Answer:
        history = history or []
        hits = self.retriever.search(self._retrieval_query(question, history))
        hits = [h for h in hits if h.score >= config.MIN_SCORE]
        if not hits:
            return Answer(OFF_TOPIC_REPLY, [], grounded=False)

        if config.LLM_PROVIDER == "none":
            # Retrieval-only demo mode: show the best passage verbatim.
            return Answer(f"(Retrieval-only mode, no LLM key set)\n\n{hits[0].text}", hits)

        user_msg = f"CONTEXT:\n{self._format_context(hits)}\n\nQUESTION: {question}"
        messages = [*history[-6:], {"role": "user", "content": user_msg}]
        try:
            text = llm.generate(SYSTEM_PROMPT, messages)
        except Exception as exc:
            return Answer(f"The language model is unavailable right now ({type(exc).__name__}). "
                          f"Closest passage from the knowledge base:\n\n{hits[0].text}", hits)
        return Answer(text, hits)
