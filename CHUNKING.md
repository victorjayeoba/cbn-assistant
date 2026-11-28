# Loading and chunking

PDFs in. ~984 retrievable units out, each carrying the document name and page
number that make a citation possible.

Measured on the 8 CBN PDFs: **350 pages → 984 chunks**, median 846 characters.

---

## The flow

```mermaid
flowchart TB
    PDF["8 CBN PDFs"]
    LOAD["PyPDFLoader<br/><i>one Document PER PAGE</i>"]
    META["attach metadata<br/><b>source</b> = file name<br/><b>page</b> = 1-indexed"]
    SPLIT["RecursiveCharacterTextSplitter<br/>chunk_size 900 · overlap 300"]
    OUT["984 chunks<br/><i>each keeps source + page</i>"]
    CITE["[CBN_CDD_2023.pdf, page 27]"]

    PDF --> LOAD --> META --> SPLIT --> OUT --> CITE

    classDef stage fill:#e3eaff,stroke:#1f4fd8,color:#1b1f2a
    classDef label fill:#fdf1dd,stroke:#a35b00,color:#1b1f2a
    class LOAD,SPLIT stage
    class META,CITE label
```

---

## Loading: PyPDFLoader

`PyPDFLoader(path).load()` returns **one Document per page**, not one per file.
That's the choice everything else inherits.

It gives you `page_content` plus `metadata`. We overwrite two fields in
`ingest.py`:

```python
d.metadata["source"] = pdf.name              # the full path is noise in a citation
d.metadata["page"] = d.metadata.get("page", 0) + 1   # humans count from 1, pypdf from 0
```

Without that metadata there are no citations, and in a compliance domain an
answer you cannot check is worse than no answer.

### The consequence nobody mentions

`split_documents(pages)` splits **each page independently**. So:

> **A chunk can never span a page break, and `chunk_overlap` does not reach
> across one either.**

Verified: all 984 chunks carry exactly one integer page number. A real seam from
the corpus:

```
--- end of CBN_Customer_Due_diligence p14 ---
    ... measures for specific customers and businesses
        External and non-resident non-Nigerian accounts
        Tipping off
--- start of p15 ---
    B 498 (3) FIs shall obtain the following documentation
        for external accounts — (a) applicant's letter of reque...
```

The heading *"External and non-resident non-Nigerian accounts"* sits at the
bottom of page 14. The rule it introduces starts on page 15. **They can never be
retrieved together**, no matter what overlap is set to, because they are in
different Documents before the splitter ever runs.

This is failure mode 1 — a boundary through an answer — except the boundary was
decided by the *loader*, not the splitter, and overlap cannot repair it.

**If that matters, the fix is to join pages before splitting**: concatenate a
file's pages into one Document and track page offsets yourself. You trade exact
page citations for chunks that flow across page breaks. Measure it before
choosing — that is what rag-bench is for.

---

## Splitting: why "Recursive"

`RecursiveCharacterTextSplitter` is **not** a blind character window. It tries a
list of separators in order and only falls through when a piece is still too big:

```
separators = ["\n\n", "\n", ". ", " ", ""]

  split on "\n\n"  (paragraphs)
      │
      ├── piece ≤ 900 chars?  keep it
      └── still too big?  split THAT piece on "\n"   (lines)
              │
              ├── ≤ 900?  keep
              └── too big?  split on ". "            (sentences)
                      │
                      ├── ≤ 900?  keep
                      └── too big?  split on " "     (words)
                              │
                              └── still too big?  "" (hard character cut)
```

That cascade is the "recursive" part. It means a chunk boundary lands on a
paragraph break where possible, a line break next, a sentence after that — and
only cuts mid-word as a last resort.

`chunk_overlap=300` then carries the last 300 characters of each chunk into the
start of the next, so a phrase sitting on a boundary still survives whole
somewhere.

---

## This is NOT the same algorithm rag-bench measured

Worth being blunt about, because it is an easy way to fool yourself.

|                     | rag-bench `chunk_doc`                               | cbn-assistant                                     |
| ------------------- | ----------------------------------------------------- | ------------------------------------------------- |
| algorithm           | blind fixed window, snapped forward to the next space | separator cascade, structure-aware                |
| respects paragraphs | no                                                    | yes                                               |
| crosses page breaks | yes — it never sees pages                            | **no**                                      |
| boundaries land on  | whitespace                                            | paragraph &rarr; line &rarr; sentence &rarr; word |

So the `overlap-300 beats overlap-0 by +3.1 pts` result from rag-bench was
measured on a **different chunker, over a different corpus**. It is a reasonable
starting guess and nothing more. The `chunk_size=900 / overlap=300` defaults in
`ingest.py` are placeholders until re-measured on these documents.

**Trusting a number produced by a different implementation is exactly the
mistake the harness exists to prevent.**

---

## What the distribution actually looks like

```
350 pages -> 984 chunks
chunk chars:  min 5   p25 702   median 846   max 900
chunks under 50 chars:  2  (0.2%)
```

- **max is exactly 900** — the splitter packs to the limit, as intended.
- **median 846** — most chunks are near-full, so the separator cascade is finding
  clean breaks rather than cutting arbitrarily.
- **2 tiny chunks** out of 984: `'B 486'` and `'11  Classified as Confidential'`.
  Page furniture on near-empty pages. At 0.2% this is noise, not a problem worth
  filtering. (I flagged this as a concern on first inspection of a single
  document; across the whole corpus it is negligible.)

---

## What to tune, and in what order

1. **chunk_size** — bigger chunks keep more context per retrieval but dilute the
   embedding, since one vector has to represent more text. Smaller chunks give
   sharper matching but sever more answers.
2. **chunk_overlap** — cheap insurance against boundary loss. Costs index size:
   overlap 300 on size 900 means roughly a third of the corpus is stored twice.
3. **The page-join question** above — the only one here that overlap cannot fix.

All three are measurable with rag-bench's `answer@k`, which is the metric that
can see chunking at all. Document-level recall cannot: a bigger chunk is simply
more likely to belong to the right document, so it rewards exactly the wrong
thing.

**Re-ingest is required after any change** — chunking and embedding are coupled,
and the vectors on disk describe the old chunks.
