# The whole thing

Two repositories, one pipeline, and one organising idea.

**The idea:** every layer can fail, and each failure is *invisible from the layer
above it*. So you measure at the layer where the failure happens, and you measure
bottom-up — because each layer caps the one above.

---

## Two artifacts

| | what it is | has an LLM? | lines |
|---|---|---|---|
| **[rag-bench](https://github.com/victorjayeoba/rag-bench)** | the **instrument** — measures retrieval | no | 653 |
| **cbn-assistant** | the **product** — answers questions | yes | 159 |

The instrument is four times the size of the product. That ratio is not an
accident: building a RAG chatbot is easy, which is why everyone has one. Knowing
whether it works is the hard part.

`cbn-assistant` is what you demo. `rag-bench` is what says it's any good.

---

## The pipeline, and what breaks at each layer

```mermaid
flowchart TB
    PDF["PDFs"]
    EX["<b>extract</b><br/><i>pypdf / pymupdf / pdfplumber</i>"]
    CH["<b>chunk</b><br/><i>separator cascade, 900/300</i>"]
    EM["<b>embed</b><br/><i>text-embedding-3-small</i>"]
    ST[("<b>store</b><br/><i>Chroma</i>")]
    RE["<b>retrieve</b><br/><i>BM25 + vector, RRF</i>"]
    GATE{"<b>gate</b><br/><i>confidence threshold</i>"}
    GEN["<b>generate</b><br/><i>LLM + citations</i>"]
    ANS["cited answer"]
    NO["refusal"]

    PDF --> EX --> CH --> EM --> ST --> RE --> GATE
    GATE -->|pass| GEN --> ANS
    GATE -->|fail| NO

    F1["orphaned table cells<br/><i>N500,000 &ndash; Tier 1</i>"]
    F2["answer split by a<br/>chunk or page boundary"]
    F3["Tier 1 and Tier 2<br/>score 0.80 similar"]
    F4["wrong chunk retrieved"]
    F5["answers what it<br/>cannot know"]
    F6["hallucination"]

    EX -.-> F1
    CH -.-> F2
    EM -.-> F3
    RE -.-> F4
    GATE -.-> F5
    GEN -.-> F6

    classDef stage fill:#e3eaff,stroke:#1f4fd8,color:#1b1f2a
    classDef fail fill:#fbe4e8,stroke:#a3283c,color:#1b1f2a
    classDef gate fill:#fdf1dd,stroke:#a35b00,color:#1b1f2a
    class EX,CH,EM,RE,GEN stage
    class F1,F2,F3,F4,F5,F6 fail
    class GATE gate
```

---

## What catches what

The useful table. Each failure is caught by exactly one thing, and nothing above
it can see it.

| layer | failure | caught by | status |
|---|---|---|---|
| extract | orphaned table cells — a penalty read as a limit | eyeballing + `answer@k` across extractors | **measured** |
| chunk | answer split by a boundary | **`answer@k`** — document recall is blind to it | **measured** |
| chunk | answer split by a **page** break | nothing yet — the loader decided it | **open** |
| embed | `Tier 1` and `Tier 2` at 0.80 cosine | BM25 leg of hybrid retrieval | **measured** |
| retrieve | wrong chunk ranked first | `recall@k`, `MRR`, head-to-head | **measured** |
| gate | answers a question the corpus can't support | **negative queries** — nothing else reveals it | **measured** |
| generate | fluent, well-cited, wrong | Ragas `faithfulness` | **not built** |

Read the middle column top to bottom. That's the mental model.

---

## The ceiling principle

Each layer caps everything above it.

> If the right chunk never reaches the context window, no model and no prompt
> recovers it. If extraction destroyed the governing clause, no chunking strategy
> puts it back.

Which is why the measuring runs **bottom-up**, and why `rag-bench` has no LLM in
it at all. Retrieval recall is the ceiling on answer accuracy. Measure the
ceiling before tuning anything beneath it.

It is also why `recall@3` of 0.60 means answer accuracy **cannot** exceed 60%,
no matter how good the model is. People spend weeks on prompts against a
retrieval ceiling nobody measured.

---

## Two loops

**The ask loop** — what a user does. Milliseconds, costs a fraction of a cent.

```
question -> embed -> retrieve -> gate -> generate -> cited answer
```

**The build loop** — what you do. Minutes, and the only reason the first loop
gets better.

```
change one thing -> re-ingest -> run eval -> compare to the last number -> keep or revert
```

The second loop is the whole job. Everything in `rag-bench` exists to make one
turn of it cheap enough to do often. Change one variable at a time or you cannot
attribute the result to anything.

---

## Where the intelligence is

Walk the pipeline and notice there is almost nowhere a model could hide.
Extraction is parsing. Chunking is string slicing. BM25 is counting. Indexing is
a matrix multiply. The metrics are arithmetic.

Two places have a model: **embedding** (one API call per chunk) and
**generation** (one per question).

Everything that decides whether the system is *good* — `relevant_ids`, the
`answer` spans, the negative queries — is **hand-written by you**. The ground
truth is human-supplied, which is why the harness runs with zero models, and why
the labels are the bottleneck and the moat.

653 lines of code took an afternoon. The labels are judgement.

---

## Where it stands

**Built and measured:** extraction comparison · chunking with `answer@k` ·
hybrid retrieval · refusal with negative queries · the RAG chatbot with
citations.

**Built, not yet pointed at this corpus:** the whole of `rag-bench`. Its 40
labelled queries are about the sample policy corpus, not CBN.

**Not built:** reranking · Ragas · observability · agents. In that order.

**The one blocker:** ~20 labelled queries against the CBN documents. Every
number this project will ever quote comes from that file, and it does not exist
yet.

---

## The documents

- **[README](README.md)** — stack and how to run it
- **[ARCHITECTURE](ARCHITECTURE.md)** — retrieval flow; why the refusal signal
  cannot come from the ensemble
- **[EMBEDDING](EMBEDDING.md)** — the two places embedding happens; the Tier blur
- **[CHUNKING](CHUNKING.md)** — loading, the separator cascade, the page-break trap
- **[rag-bench/LAYERS](https://github.com/victorjayeoba/rag-bench/blob/main/LAYERS.md)** — the harness, layer by layer,
  with a break-it exercise for each
