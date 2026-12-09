# MP2 · Mini-RAG — Ask Your Documents

**IMPORTANT FILES:**
a. sherlock_rag_project.zip: Complete project in case of accessibility issues(If any)
b. Google collab link( executions and workspace): https://colab.research.google.com/drive/1GXOl6vMVD6jqoAhebly_oBh7Yissja1B#scrollTo=0ddb9361

RAG over five Sherlock Holmes story summaries, built with the `openai` and
`qdrant-client` libraries directly (no LangChain / LlamaIndex).

Pipeline: corpus → section-aware chunks → `text-embedding-3-small` → Qdrant → top-k retrieval → `gpt-4o-mini` answer with story + section citations.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in OPENAI_API_KEY, QDRANT_URL, QDRANT_API_KEY
source .env
python mp2_rag.py ingest
python mp2_rag.py validate | tee mp2_validation.txt
python mp2_rag.py ask
```

## Files
- `mp2_rag.py` — pipeline
- `data/predefined_questions.jsonl` — 2 given questions; `data/learner_questions.jsonl` — my 3 questions
- `mp2_reflection.md` — reflection; `mp2_validation.txt` — validate output
