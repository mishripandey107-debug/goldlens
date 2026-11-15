# 🪙 AurumIQ: a RAG chatbot for gold-backed tokens and blockchain

AurumIQ answers questions about **gold-backed tokens, blockchain basics and the BINGOLD / BIGOD project**.
It is a Retrieval-Augmented Generation (RAG) system: it searches a curated knowledge base, then asks an LLM to
answer *only* from what it found, with numbered citations. If the answer is not in the knowledge base, it says so
instead of guessing, which matters for anything touching finance.

## Architecture

```
 question ──► retriever (embeddings + cosine similarity) ──► top-k chunks
                                                                │
 chat history ─────────────────────────────────────────────────┤
                                                                ▼
                              grounded prompt (rules + numbered context)
                                                                │
                                                                ▼
                                   LLM (Claude / any OpenAI-compatible)
                                                                │
                                                                ▼
                               answer with [1][2] citations + source panel
```

| Component | File | Notes |
|---|---|---|
| Ingestion | `scripts/scrape_site.py`, `scripts/ingest.py` | Polite same-domain crawler (robots.txt aware) -> markdown -> index |
| Chunking | `src/chunker.py` | Heading-aware, ~140 words with overlap; heading prefixed to each chunk |
| Retrieval | `src/retriever.py` | `sentence-transformers` (all-MiniLM-L6-v2) + numpy cosine search; TF-IDF fallback |
| Generation | `src/llm.py`, `src/rag.py` | Provider-agnostic (Anthropic or any OpenAI-compatible API); grounded system prompt |
| Guardrails | `src/rag.py` | Relevance threshold -> "I don't know"; no price predictions or investment advice; stays on topic |
| UI | `app.py` | Streamlit chat with suggested questions and expandable source passages |
| Evaluation | `scripts/eval_retrieval.py` | hit@k on a hand-written question set |

## Run it (Windows PowerShell)

```powershell
cd aurumiq
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

copy .env.example .env        # add your API key (or set LLM_PROVIDER=none for retrieval-only demo)
python scripts/ingest.py      # build the index
streamlit run app.py
```

Mac/Linux: `source .venv/bin/activate` and `cp .env.example .env`.

## Add the official website content

```powershell
python scripts/scrape_site.py https://bingold.to --max-pages 25
python scripts/ingest.py
```

Pages are saved as markdown in `data/knowledge/`. Review them, then re-ingest. You can also drop any `.md` or
`.txt` file into that folder.

## Evaluate retrieval

```powershell
python scripts/eval_retrieval.py
```

## Design decisions

- **No vector DB.** The corpus is a few hundred chunks, so a numpy matrix is simpler, faster and has zero services to run.
- **Grounding over fluency.** The model is told to refuse when context is missing and to cite passages, so every claim can be checked.
- **Provider-agnostic LLM layer.** Switch between Claude and an OpenAI-compatible API (e.g. Groq's free tier) with one env variable.
- **Follow-up handling.** The previous user turn is folded into the retrieval query so questions like "and how many exist?" still retrieve the right passages.

## Limitations and next steps

- Knowledge base is a snapshot of public information; re-run the scraper to refresh it.
- Add hybrid search (BM25 + embeddings) and a re-ranker for larger corpora.
- Stream tokens in the UI and add multilingual support (Hindi) since the audience includes India.
- Add an LLM-as-judge faithfulness check on generated answers.

*Educational information only. Not financial advice.*
