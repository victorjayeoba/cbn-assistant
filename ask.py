#!/usr/bin/env python
"""Ask the CBN corpus a question. Answers carry citations, or refuse.

    python ask.py "what are the tiered KYC requirements for a PSB account?"
    python ask.py                      # interactive

Two decisions worth knowing about, both taken from rag-bench measurements:

1. Hybrid retrieval (BM25 + vector) for RANKING, because neither alone won on
   both keyword and paraphrase queries.

2. The refusal signal is taken from a SEPARATE vector-similarity call, not from
   the ensemble. EnsembleRetriever fuses by reciprocal rank, which discards
   score magnitude -- rag-bench measured every RRF config scoring ~0.032 on
   answerable and unanswerable queries alike, so it cannot tell "found it" from
   "found nothing". Rank fusion is good at ordering and useless at confidence.
"""
import argparse
import sys

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

SYSTEM = """You answer questions about Nigerian CBN regulations using ONLY the \
excerpts provided.

Rules, in order of importance:

1. If the excerpts do not contain the answer, say exactly: "These documents do \
not cover that." Do not reason from general knowledge. A wrong answer about \
financial regulation can cause real harm.
2. Cite every factual claim inline as [source, page N], using the labels given \
with each excerpt.
3. These documents span 2009 to 2023 and some supersede others. If excerpts \
disagree, say so and give both with their sources, rather than picking one.
4. Quote figures, thresholds and deadlines exactly as written. Never round, \
convert or paraphrase a number.
5. If an excerpt gives a figure without saying what it governs, say the context \
is unclear instead of guessing. A penalty is not a transaction limit.

Be brief. No preamble."""

ap = argparse.ArgumentParser()
ap.add_argument("question", nargs="*")
ap.add_argument("--store", default="chroma")
ap.add_argument("-k", type=int, default=5)
ap.add_argument("--model", default="gpt-4o-mini")
ap.add_argument("--threshold", type=float, default=0.25,
                help="below this top relevance score, refuse without calling the LLM")
a = ap.parse_args()

store = Chroma(persist_directory=a.store,
               embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"))
if not store.get(limit=1)["ids"]:
    raise SystemExit(f"{a.store}/ is empty -- run ingest.py first")

all_docs = store.get()
corpus = [
    type("D", (), {"page_content": t, "metadata": m})()
    for t, m in zip(all_docs["documents"], all_docs["metadatas"])
]
bm25 = BM25Retriever.from_texts(
    [d.page_content for d in corpus], metadatas=[d.metadata for d in corpus])
bm25.k = a.k
retriever = EnsembleRetriever(
    retrievers=[bm25, store.as_retriever(search_kwargs={"k": a.k})], weights=[0.5, 0.5])
llm = ChatOpenAI(model=a.model, temperature=0)


def cite(d) -> str:
    return f"{d.metadata.get('source', '?')}, page {d.metadata.get('page', '?')}"


def answer(q: str) -> None:
    # Confidence comes from raw vector similarity, NOT from the ensemble -- see
    # the module docstring. Refusing here also saves an LLM call.
    scored = store.similarity_search_with_relevance_scores(q, k=1)
    top = scored[0][1] if scored else 0.0
    if top < a.threshold:
        print(f"\nThese documents do not cover that.  (top relevance {top:.3f} "
              f"< threshold {a.threshold})")
        return

    docs = retriever.invoke(q)[: a.k]
    context = "\n\n".join(f"[{cite(d)}]\n{d.page_content}" for d in docs)
    msg = llm.invoke([("system", SYSTEM),
                      ("human", f"Excerpts:\n\n{context}\n\nQuestion: {q}")])
    print(f"\n{msg.content}\n")
    print(f"--- retrieved (top relevance {top:.3f}) ---")
    for d in docs:
        print(f"  {cite(d)}")


if a.question:
    answer(" ".join(a.question))
else:
    print("Ask about the CBN documents. Ctrl-C to quit.\n")
    try:
        while True:
            q = input("> ").strip()
            if q:
                answer(q)
    except (KeyboardInterrupt, EOFError):
        sys.exit(0)
