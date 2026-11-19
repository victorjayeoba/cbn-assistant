#!/usr/bin/env python
"""Load CBN PDFs into a Chroma vector store, one chunk per retrievable unit.

    python ingest.py --pdfs ../rag-bench/raw-pdfs

PyPDFLoader keeps `source` and `page` in each chunk's metadata, which is what
makes citations possible later. Without that an answer cannot be checked, and
in a compliance domain an answer you cannot check is worse than no answer.
"""
import argparse
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ap = argparse.ArgumentParser()
ap.add_argument("--pdfs", type=Path, default=Path("../rag-bench/raw-pdfs"))
ap.add_argument("--store", type=Path, default=Path("chroma"))
# Defaults come from the rag-bench ablation on the sample corpus, where
# overlap 300 beat overlap 0 by +3.1 pts of answer@3. That corpus was policy
# text, not CBN regulation -- re-run the benchmark on these documents and
# update these two numbers rather than trusting them.
ap.add_argument("--chunk", type=int, default=900)
ap.add_argument("--overlap", type=int, default=300)
a = ap.parse_args()

pdfs = sorted(p for p in a.pdfs.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
if not pdfs:
    raise SystemExit(f"no PDFs under {a.pdfs}")

docs = []
for pdf in pdfs:
    pages = PyPDFLoader(str(pdf)).load()
    for d in pages:
        d.metadata["source"] = pdf.name          # full path is noise in a citation
        d.metadata["page"] = d.metadata.get("page", 0) + 1   # humans count from 1
    docs += pages
    print(f"  {pdf.name[:58]:60} {len(pages):4} pages")

chunks = RecursiveCharacterTextSplitter(
    chunk_size=a.chunk, chunk_overlap=a.overlap,
    separators=["\n\n", "\n", ". ", " ", ""],
).split_documents(docs)

print(f"\n{len(pdfs)} PDFs -> {len(docs)} pages -> {len(chunks)} chunks")

Chroma.from_documents(
    chunks, OpenAIEmbeddings(model="text-embedding-3-small"),
    persist_directory=str(a.store),
)
print(f"embedded and persisted to {a.store}/")
