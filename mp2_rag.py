"""MP2 · Mini-RAG — Ask Your Documents
====================================
End-to-end RAG pipeline over five Sherlock Holmes story summaries, built
directly on the OpenAI and Qdrant client libraries (no LangChain / LlamaIndex).

Pipeline:
    corpus/*.txt  →  chunks  →  embeddings  →  Qdrant
                                                  ↓
                              question  →  retrieve  →  answer + citations

Run sequence:
    pip install -r requirements.txt
    source .env                 # exports your OpenAI + Qdrant credentials
    python mp2_rag.py ingest    # builds the collection (run once)
    python mp2_rag.py ask       # interactive Q&A loop
    python mp2_rag.py validate  # runs against data/*.jsonl question files
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# ─── Configuration ──────────────────────────────────────────────────────

CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 500   # characters
CHUNK_OVERLAP     = 80    # characters
MAX_PARAGRAPH_SIZE = int(TARGET_CHUNK_SIZE * 1.3)  # longer paragraphs get split
HEADER_MAX_LEN    = 80    # a heading is a short single line...
HEADER_BAD_ENDINGS = (".", "!", "?", '"', "”", ":", ";", ",")  # ...with no sentence ending
EMBED_BATCH_SIZE  = 100

openai = OpenAI()
qdrant = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ.get("QDRANT_API_KEY"),
)


# ─── Step 1: Load the corpus ────────────────────────────────────────────

def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Read every .txt file in corpus_dir.

    Returns dicts with: source (filename), title (first non-empty line), text.
    """
    docs = []
    for path in sorted(corpus_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        title = next(line.strip() for line in text.splitlines() if line.strip())
        docs.append({"source": path.name, "title": title, "text": text})
    return docs


# ─── Step 2: Chunk each document ────────────────────────────────────────

def _is_header(paragraph: str) -> bool:
    """Heuristic: a section header is a short, single-line paragraph with no sentence ending."""
    return (
        "\n" not in paragraph
        and len(paragraph) <= HEADER_MAX_LEN
        and not paragraph.endswith(HEADER_BAD_ENDINGS)
    )


def _group_by_section(paragraphs: list[str]) -> list[tuple[str, list[str]]]:
    """Group body paragraphs under the most recent header ("Introduction" before the first)."""
    sections: list[tuple[str, list[str]]] = []
    name, current = "Introduction", []
    for paragraph in paragraphs:
        if _is_header(paragraph):
            if current:
                sections.append((name, current))
            name, current = paragraph, []
        else:
            current.append(paragraph)
    if current:
        sections.append((name, current))
    return sections


def _split_long_paragraph(paragraph: str) -> list[str]:
    """Split an oversized paragraph on sentence boundaries into <= TARGET_CHUNK_SIZE pieces."""
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        if current and len(current) + len(sentence) + 1 > TARGET_CHUNK_SIZE:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _pack_paragraphs(paragraphs: list[str]) -> list[str]:
    """Pack whole paragraphs into chunks of up to ~TARGET_CHUNK_SIZE characters."""
    pieces: list[str] = []
    for paragraph in paragraphs:
        pieces.extend([paragraph] if len(paragraph) <= MAX_PARAGRAPH_SIZE
                      else _split_long_paragraph(paragraph))

    packed, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > TARGET_CHUNK_SIZE:
            packed.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        packed.append(current)
    return packed


def _overlap_tail(text: str) -> str:
    """Last ~CHUNK_OVERLAP characters of text, trimmed to start on a word boundary."""
    tail = text[-CHUNK_OVERLAP:]
    return tail.split(" ", 1)[1] if " " in tail else tail


def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a document into section-aware chunks.

    Paragraphs are grouped under their section header, packed up to
    TARGET_CHUNK_SIZE characters, and each chunk after the first in a section
    starts with a short overlap from the previous one. Chunks never cross
    section boundaries, so every chunk has one unambiguous section label.

    Each chunk is a dict with: source, title, section, text, chunk_index.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc["text"]) if p.strip()]
    body = paragraphs[1:]  # paragraphs[0] is the story title

    chunks = []
    for section, section_paragraphs in _group_by_section(body):
        previous = ""
        for text in _pack_paragraphs(section_paragraphs):
            chunk_text = f"…{_overlap_tail(previous)} {text}" if previous else text
            chunks.append({
                "source": doc["source"],
                "title": doc["title"],
                "section": section,
                "text": chunk_text,
                "chunk_index": len(chunks),
            })
            previous = text
    return chunks


# ─── Step 3: Embed text ─────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed texts with OpenAI; returns one vector per input, in order."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        response = openai.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts[start:start + EMBED_BATCH_SIZE],
        )
        vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
    return vectors


# ─── Step 4: Set up the Qdrant collection ───────────────────────────────

def setup_collection() -> None:
    """Create the Qdrant collection, dropping any previous version."""
    if qdrant.collection_exists(COLLECTION_NAME):
        qdrant.delete_collection(COLLECTION_NAME)
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )


# ─── Step 5: Ingest chunks into Qdrant ──────────────────────────────────

def _embedding_input(chunk: dict[str, Any]) -> str:
    """Text that gets embedded: the chunk prefixed with its story and section for context."""
    return f"{chunk['title']} — {chunk['section']}\n{chunk['text']}"


def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    """Embed every chunk and upsert it into Qdrant with its metadata as payload."""
    vectors = embed_texts([_embedding_input(chunk) for chunk in chunks])
    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk['source']}#{chunk['chunk_index']}")),
            vector=vector,
            payload=chunk,
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)


# ─── Step 6: Retrieve ───────────────────────────────────────────────────

def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Return the top-k chunks for a query, best first, each with its similarity score."""
    query_vector = embed_texts([query])[0]
    response = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=k,
        with_payload=True,
    )
    return [{**point.payload, "score": point.score} for point in response.points]


# ─── Step 7: Generate the answer ────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a small
collection of Sherlock Holmes stories. You will be given the user's question and
several relevant excerpts. Use ONLY the provided excerpts to answer. If the
excerpts don't contain the answer, say so plainly. Cite the source (story title
+ section) in your answer, in the form (Story title — Section)."""


def _format_context(chunks: list[dict[str, Any]]) -> str:
    """Render retrieved chunks as a context block, each tagged with its source."""
    return "\n\n".join(
        f"[Source: {chunk['title']} — {chunk['section']}]\n{chunk['text']}"
        for chunk in chunks
    )


def _unique_citations(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One citation per (source, section), keeping the best-scoring chunk's score."""
    seen, citations = set(), []
    for chunk in chunks:  # already sorted best-first
        key = (chunk["source"], chunk["section"])
        if key not in seen:
            seen.add(key)
            citations.append({k: chunk[k] for k in ("source", "title", "section", "score")})
    return citations


def answer(question: str, k: int = 3) -> dict[str, Any]:
    """End-to-end: retrieve, build context, call the LLM, return answer + citations."""
    start = time.perf_counter()
    chunks = retrieve(question, k=k)

    response = openai.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"Question: {question}\n\nExcerpts:\n{_format_context(chunks)}"},
        ],
    )
    return {
        "question": question,
        "answer": response.choices[0].message.content,
        "citations": _unique_citations(chunks),
        "latency_ms": int((time.perf_counter() - start) * 1000),
    }


# ─── Validation harness (provided — do not modify) ──────────────────────

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=3)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# ─── CLI (provided — do not modify) ─────────────────────────────────────

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=3)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")


def cmd_validate() -> None:
    validate_against(DATA_DIR / "predefined_questions.jsonl")
    learner_path = DATA_DIR / "learner_questions.jsonl"
    if learner_path.exists():
        first = json.loads(learner_path.read_text().splitlines()[0])
        if not first["question"].startswith("Replace this"):
            validate_against(learner_path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
