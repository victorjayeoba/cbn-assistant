# cbn-assistant

Ask questions about Nigerian CBN regulations. Every answer carries citations, or
refuses.

Built on the standard stack. Measured by
[rag-bench](https://github.com/victorjayeoba/rag-bench) — the retrieval harness next door.

**[OVERVIEW.md](OVERVIEW.md)** — start here. Both repos, the full pipeline, and
what catches which failure.
**[ARCHITECTURE.md](ARCHITECTURE.md)** — the retrieval flow, why there are two
retrievers, and why the refusal signal cannot come from the ensemble.
**[EMBEDDING.md](EMBEDDING.md)** — what a vector is, the two places embedding
happens, and why two different tier rules score 0.80 similar.
**[CHUNKING.md](CHUNKING.md)** — loading, the separator cascade, and why a chunk
can never cross a page break here.

## Stack

| layer | tool |
|---|---|
| loaders | `PyPDFLoader` (keeps `source` + `page` for citations) |
| splitter | `RecursiveCharacterTextSplitter` |
| embeddings | OpenAI `text-embedding-3-small` |
| vector store | Chroma, persisted locally |
| retrieval | `EnsembleRetriever` — BM25 + vector |
| generation | `gpt-4o-mini`, temperature 0 |
| retrieval eval | rag-bench — free, deterministic, sweeps configs |
| response eval | Ragas — faithfulness, answer relevancy *(not wired yet)* |

## Run

The PDFs are not committed. Clone [rag-bench](https://github.com/victorjayeoba/rag-bench)
next to this repo and download the 8 public CBN PDFs listed in its
`raw-pdfs/SOURCES.txt` into `rag-bench/raw-pdfs/`.

```bash
export OPENAI_API_KEY=...        # Windows: $env:OPENAI_API_KEY="..."
pip install -r requirements.txt
python ingest.py --pdfs ../rag-bench/raw-pdfs
python ask.py "what are the tiered KYC requirements for a PSB account?"
python ask.py                    # interactive
```

## Two decisions, both taken from measurements

**Hybrid retrieval for ranking.** In the rag-bench ablation (40 labelled queries,
local MiniLM embedder), hybrid lifted answer@3 on paraphrased questions from 0.556
with BM25 alone to 0.889. Dense alone scored 1.000 there, but that corpus is 10
short documents. BM25 stays in for exact regulatory terms such as tier names and
naira amounts; that part is not yet measured on CBN-labelled queries.

**The refusal signal does NOT come from the ensemble.** `EnsembleRetriever`
fuses by reciprocal rank, which throws away score magnitude. rag-bench measured
every RRF config scoring ~0.032 on answerable *and* unanswerable queries alike —
it cannot tell "found it" from "found nothing". So confidence comes from a
separate vector-similarity call, and the ensemble is used only for ordering.

Rank fusion is good at ranking and useless at confidence. That is not in any
tutorial; it came out of the benchmark.

## Why this domain is strict

The corpus spans 2009–2023 and some documents supersede others, so the prompt
is told to surface disagreement rather than pick a winner.

Extraction matters more than usual here. On these PDFs, pypdf and pymupdf
produce orphaned table cells like `N500,000 – Tier 1`, while pdfplumber keeps
the governing clause: *"A minimum penalty on the OFI as follows … N500,000 –
Tier 1 Unit MFBs"*. Those are **penalties**, not transaction limits. A system
retrieving the orphaned fragment will present one as the other, fluently, with
a citation attached. Hence rule 5 in the system prompt.

## Not built yet

Reranking · Ragas · observability · agents. In that order.

## Dependency notes

- `langchain-community` prints a sunset warning on import. `PyPDFLoader` and
  `BM25Retriever` still live there; both will need moving to standalone
  packages eventually.
- `EnsembleRetriever` moved to `langchain_classic.retrievers` in LangChain 1.x.
