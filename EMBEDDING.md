# Embedding

Text in. A list of numbers out. Similar text lands near similar numbers.

That's the whole idea. The rest is where it happens, what it costs, and the one
way it quietly fails on regulatory documents.

---

## It happens twice, in two very different places

This is the part people get confused about.

```mermaid
flowchart TB
    subgraph INGEST ["INGEST TIME — once, per corpus change"]
        direction TB
        P["8 PDFs"] --> C["~1,300 chunks"]
        C --> EA["embed ALL chunks<br/><i>1,300 API calls' worth of text</i>"]
        EA --> DB[("Chroma<br/><i>1,300 vectors on disk<br/>1536 numbers each</i>")]
    end

    subgraph QUERY ["QUERY TIME — once per question asked"]
        direction TB
        Q["one question"] --> EQ["embed ONE string<br/><i>tiny, milliseconds</i>"]
        EQ --> CMP["compare against all<br/>stored vectors"]
        CMP --> TOP["top k chunks"]
    end

    DB -.->|already on disk, no re-embedding| CMP

    classDef big fill:#fdf1dd,stroke:#a35b00,color:#1b1f2a
    classDef small fill:#e3eaff,stroke:#1f4fd8,color:#1b1f2a
    classDef store fill:#ffffff,stroke:#5b6277,color:#1b1f2a
    class EA big
    class EQ,CMP small
    class DB store
```

**`ingest.py` does the expensive half, once.** Every chunk gets embedded and the
vectors are written to `chroma/`. Change the documents or the chunk size and you
pay again.

**`ask.py` does the cheap half, every question.** One short string embedded, then
compared against vectors already sitting on disk. The corpus is never re-embedded.

This is why `ingest.py` takes minutes and `ask.py` feels instant.

---

## What a vector actually looks like

Run this — it needs no API key, it uses the hashed embedder from rag-bench:

```bash
cd ../rag-bench
python -c "
from ragbench import HashEmbedder
import numpy as np
e = HashEmbedder(dim=256)
V = e(['Tier 1 accounts have a maximum balance of N300,000'])
print(V.shape)
print(np.round(V[0][:8], 4))
print(np.linalg.norm(V[0]))
"
```

```
(1, 256)
[0.  0.  0.  0.  0.  0.  0.  0.3162]
1.0
```

One row per text. 256 numbers in rag-bench's toy embedder; **1536** with OpenAI's
`text-embedding-3-small`.

**The norm is exactly 1.0, and that matters.** Once every vector is scaled to
length 1, the dot product *is* the cosine of the angle between them. That's why
`DenseIndex.search` is a single matrix multiply — no division, no angle
calculation. Similarity collapses into arithmetic.

---

## The failure that matters here

Measured with the hashed embedder, four strings:

| pair                                                                                       | cosine           |
| ------------------------------------------------------------------------------------------ | ---------------- |
| *"Tier 1 … maximum balance of N300,000"* vs *"Tier 2 … maximum balance of N500,000"* | **0.8000** |
| *"Tier 1 …"* vs *"how much can I keep in a basic account"*                            | 0.1054           |
| *"Tier 1 …"* vs *"bananas grow in warm climates"*                                     | 0.0000           |

Read the first row again. **Two rules with different tiers and different
figures score 0.80 similar.** Here's exactly why:

```
tier 1 text -> ['tier', '1', 'accounts', 'have', 'a', 'maximum', 'balance', 'of', 'n300', '000']
tier 2 text -> ['tier', '2', 'accounts', 'have', 'a', 'maximum', 'balance', 'of', 'n500', '000']
                         ^                                                      ^
                    8 of 10 tokens identical
```

The two tokens that carry the entire legal meaning — which tier, which amount —
are 20% of the signal. Everything else is shared boilerplate.

**This is the central risk for a regulatory corpus.** Documents here are written
to a template: the same sentence repeated with one number changed. Embeddings
measure overall resemblance, and by that measure these two chunks are nearly the
same thing. Retrieve the wrong one and you give a confident, well-cited, wrong
figure.

**Real embedders do not fix this — they make it worse.** They add *semantic*
similarity on top of surface similarity, so "Tier 1" and "Tier 2" become even
closer, not further apart. They are trained to know those are the same kind of
thing.

**What does fix it: BM25.** Exact-token matching gives `1` and `2` the same
weight as every other token, and `idf` makes rare tokens like `n300` count for
more. This is not a theoretical argument for hybrid retrieval — it is *the*
argument, in this domain.

---

## What a real embedder buys you

Row two above is the hashed embedder's own weakness: the question a real user
would actually type scores **0.1054** against the chunk that answers it. Bag of
words, no semantics — *"how much can I keep in a basic account"* and *"maximum
balance"* share almost nothing.

That single number explains rag-bench's results: every config scored **1.000**
on keyword queries and **0.44–0.56** on paraphrases.

A real embedder closes that gap. That is what you are paying for — paraphrase,
not exact matching.

**Verify both claims yourself** once your key is set:

```bash
python -c "
from langchain_openai import OpenAIEmbeddings
import numpy as np
e = OpenAIEmbeddings(model='text-embedding-3-small')
v = np.array(e.embed_documents([
  'Tier 1 accounts have a maximum balance of N300,000',
  'Tier 2 accounts have a maximum balance of N500,000',
  'how much can I keep in a basic account',
]))
print('dims', v.shape[1])
print('tier1 vs tier2     ', v[0] @ v[1] / (np.linalg.norm(v[0])*np.linalg.norm(v[1])))
print('tier1 vs paraphrase', v[0] @ v[2] / (np.linalg.norm(v[0])*np.linalg.norm(v[2])))
"
```

Two predictions, both untested on your setup — go falsify them:

1. **paraphrase goes up a lot** from 0.1054. That's the value.
2. **tier1 vs tier2 stays high, probably higher than 0.80.** That's the danger.

If prediction 2 holds, you have a measured argument for hybrid retrieval that
almost nobody writing about RAG has bothered to produce.

---

## Cost and caching

`ingest.py` embeds every chunk once. Re-run it after changing chunk size and you
pay again — chunking and embedding are coupled, which is easy to forget.

rag-bench caches embeddings to `.embcache.json`, keyed on model plus exact text,
because sweeping 9 configs means re-embedding the corpus 9 times. Chroma
persists to disk, which gives `cbn-assistant` the same protection for free: once
ingested, questions cost one tiny embedding each.

**Changing the embedding model invalidates everything.** Vectors from two
different models are not comparable — different dimensions, different geometry.
Switch models and you re-ingest from scratch.
