# Architecture

A question in. A cited answer out, or a refusal.

Three retrievers and a fourth call that isn't retrieval at all. That fourth call
is the part worth understanding.

---

## The flow

```mermaid
flowchart TD
    Q["question"]
    GATE{"top relevance<br/>&ge; threshold?"}
    REFUSE["<b>These documents do<br/>not cover that.</b><br/><i>no LLM call made</i>"]

    SIM["similarity_search_with_relevance_scores k=1<br/><i>vector store alone &mdash; returns a SCORE</i>"]

    subgraph ENS ["EnsembleRetriever &mdash; decides WHAT to show"]
        direction TB
        BM25["BM25Retriever<br/><i>exact words, rare words weighted<br/>finds 'Tier 1 Unit MFB', 'N500,000'</i>"]
        VEC["Chroma retriever<br/><i>meaning, via embeddings<br/>finds paraphrases</i>"]
        RRF["reciprocal rank fusion<br/><i>1/(60+rank), summed<br/><b>ranks only, no magnitude</b></i>"]
        BM25 --> RRF
        VEC --> RRF
    end

    CTX["format each chunk as<br/>[source, page N]"]
    LLM["ChatOpenAI temperature=0<br/><i>answer ONLY from excerpts</i>"]
    OUT["cited answer"]

    STORE[("Chroma<br/><i>persisted on disk</i>")]
    MEM["BM25 index<br/><i>rebuilt in memory<br/>at every startup</i>"]

    Q --> SIM --> GATE
    GATE -->|no| REFUSE
    GATE -->|yes| ENS
    STORE -.->|store.get&#40;&#41; pulls ALL text back out| MEM
    MEM -.-> BM25
    STORE -.-> VEC
    STORE -.-> SIM
    RRF --> CTX --> LLM --> OUT

    classDef gate fill:#fdf1dd,stroke:#a35b00,color:#1b1f2a
    classDef stage fill:#e3eaff,stroke:#1f4fd8,color:#1b1f2a
    classDef warn fill:#fbe4e8,stroke:#a3283c,color:#1b1f2a
    classDef store fill:#ffffff,stroke:#5b6277,color:#1b1f2a

    class GATE,SIM gate
    class BM25,VEC,RRF,CTX,LLM stage
    class REFUSE warn
    class STORE,MEM,Q,OUT store
```

**The split that matters:** the ensemble decides **what** to show the model. The
similarity call decides **whether** to answer at all. They are separate because
the ensemble cannot answer the second question — see below.

---

## Why two retrievers

They fail in opposite directions.

| | good at | blind to |
|---|---|---|
| **BM25** | exact strings — `Tier 1 Unit MFB`, `N500,000`, `KYC`, acronyms, legal phrasing | *"how much can I keep in a basic account"* when the document says *"maximum balance"*. No shared words, no match. |
| **Vector** | paraphrase, synonyms, plain-English questions | exact identifiers. `Tier 1` and `Tier 2` embed almost identically — and in a regulation, that distinction **is** the answer. |

rag-bench measured exactly this: every config scored **1.000** on keyword
queries and **0.44–0.56** on paraphrases. Different query types, different
winners. A compliance corpus gets both — people ask in plain English, but the
answer hinges on an exact tier name or figure.

---

## Why the refusal signal can't come from the ensemble

RRF fuses by **rank**, discarding score. Worked example, two retrievers each
returning three chunks:

```
BM25 ranked:     1. chunkA     2. chunkB     3. chunkC
Vector ranked:   1. chunkB     2. chunkD     3. chunkA

RRF, score = sum of 1/(60 + rank):

  chunkB  =  1/62 + 1/61  =  0.016129 + 0.016393  =  0.032522   <- wins
  chunkA  =  1/61 + 1/63  =  0.016393 + 0.015873  =  0.032266
  chunkD  =         1/62  =                          0.016129
  chunkC  =         1/63  =                          0.015873
```

Now notice what those numbers do **not** depend on: whether anything matched.

`1/61` is `1/61` whether the top hit was a perfect quote of the answer or
complete noise. The ranks exist either way — something is always first.

So every query, answerable or not, produces a top score around **0.032**. That
is not an estimate: rag-bench measured every RRF config at ~0.032 for answerable
**and** unanswerable queries alike, and only BM25 — which keeps its magnitude —
could separate them (5.37 vs 2.14).

**Rank fusion is good at ordering and useless at confidence.** Nobody mentions
this; it came out of the benchmark.

Hence the separate `similarity_search_with_relevance_scores` call, which returns
a real cosine-derived score, and hence the refusal gate sitting *before* the
ensemble rather than after it.

*(`weights=[0.5, 0.5]` scales each list's contribution. It changes the numbers,
not the point — there is still no magnitude in them.)*

---

## The awkward part

```python
all_docs = store.get()                     # pull EVERYTHING back out of Chroma
corpus = [type("D", (), {...})() for ...]  # rebuild doc-shaped objects
bm25 = BM25Retriever.from_texts(...)       # build a second index, in memory
```

BM25 needs raw text in memory. Chroma has it in a database. So every startup
pulls the whole corpus out and builds a second index beside the first.

Fine at a few thousand chunks — about a second. It stops being fine at a hundred
thousand, where startup drags and memory bites.

**The fix when it matters:** a retriever that lives *in* the database rather than
beside it — Elasticsearch, or Qdrant / Weaviate / Pinecone, which do hybrid
natively. Not before it matters.

---

## The prompt is part of the architecture

Five rules, in priority order, in `ask.py`. Two exist because of things measured
upstream:

**Rule 3 — surface disagreement.** The corpus spans 2009 to 2023 and some
documents supersede others. Two chunks can both be retrieved and contradict each
other. The model is told to give both with sources rather than pick a winner.

**Rule 5 — a figure without its governing clause is unclear, not an answer.**
In the rag-bench extractor comparison, pypdf and pymupdf produced orphaned table
cells like `N500,000 – Tier 1`. Those are **penalties**, not transaction limits.
Retrieved alone, a model will present one as the other — fluently, with a real
citation attached. That is a hallucination manufactured at ingestion time,
before chunking, before embedding.

---

## Not built yet

Reranking · Ragas response evaluation · observability · agents. In that order.
