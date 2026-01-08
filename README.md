# Mini RAG

A minimal RAG system built from scratch. No dependencies on vector databases or frameworks—just NumPy, OpenAI API, and ~1000 lines of Python.

**Requirements:** Python 3.11+ and an OpenAI API key

## What is this?

RAG = retrieval-augmented generation. Instead of asking an LLM to answer from memory, you give it relevant chunks from your documents as context. This grounds responses in your actual data and reduces hallucinations.

## Architecture

```
┌─────────────┐
│  Documents  │ (.txt, .md files)
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│ Ingest & Chunk  │ (Paragraph-aware splitting with overlap)
└────────┬────────┘
         │
         ▼
┌──────────────────┐
│ Generate         │ (OpenAI API)
│ Embeddings       │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Store Vectors    │ (NumPy .npy + JSONL metadata)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Query Time:      │
│ 1. Embed query   │
│ 2. Cosine sim    │ (Pure NumPy—no FAISS)
│ 3. Top-K chunks  │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Build Prompt     │ (Context + citations)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ LLM Generate     │ (OpenAI GPT-4o-mini)
│ with Citations   │
└──────────────────┘
```

## Features

- Loads .txt and .md files recursively
- Chunks text with paragraph awareness and overlap
- Stores vectors as .npy files + metadata as JSONL (human-readable)
- Cosine similarity search in pure NumPy (no FAISS)
- Citations in answers: `(filename.md#chunk_003)`
- Eval harness with retrieval metrics + groundedness scoring
- CLI with three commands: ingest, ask, eval
- Easy to swap providers (just implement the interface)

## Installation

```bash
cd mini-rag
pip install -e .
```

## Setup

**You need an OpenAI API key.** Get one at https://platform.openai.com/api-keys (costs ~$0.10 to run the examples).

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Edit `.env` and add your actual API key:

```env
OPENAI_API_KEY=sk-proj-your-actual-key-here
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4o-mini
```

## Quick Start

### 1. Ingest Documents

```bash
rag ingest sample_docs
```

This loads all .txt and .md files, chunks them (default 2000 chars with 200 char overlap), generates embeddings, and saves everything to `./data/index/`.

Output:
```
Found 4 document(s) to ingest...
  ✓ Ingested: machine_learning.md
  ✓ Ingested: python_programming.md
  ✓ Ingested: software_architecture.txt
  ✓ Ingested: vector_databases.md
Successfully ingested 4 document(s)

Chunking 4 document(s)...
  Created 23 chunks

Generating embeddings...
Embedding chunks: 100%|████████████| 23/23

Saving index...
  Saved 23 vectors to ./data/index/vectors.npy
  Saved metadata to ./data/index/metadata.jsonl
  Saved manifest to ./data/index/manifest.json

✓ Successfully indexed 23 chunks
```

### 2. Ask Questions

```bash
rag ask "What is supervised learning?"
```
```
Retrieving relevant chunks...
Generating answer...

╭─ Answer ─────────────────────────────────────────────╮
│ Supervised learning involves training a model on     │
│ labeled data, where the algorithm learns to map      │
│ inputs to outputs based on example input-output      │
│ pairs (machine_learning.md#chunk_001). Common tasks  │
│ include classification and regression.               │
╰──────────────────────────────────────────────────────╯

Sources (5):
  [1] machine_learning.md#chunk_001 (score: 0.847)
      Machine learning is a subset of artificial...
  [2] machine_learning.md#chunk_002 (score: 0.712)
      Supervised learning involves training a model...
  ...

Citations found in answer: machine_learning.md#chunk_001
```

### 3. Run Evaluation

```bash
rag eval --data eval/qa.jsonl --groundedness
```

Tests the system on 15 questions. Measures whether it retrieves the right docs (hit rate) and whether answers are actually supported by the retrieved context (groundedness).

Output:
```
Running evaluation on 15 items...

[1/15] What is supervised learning?
[2/15] What are the main advantages of Python?
...

╭─ Evaluation Summary ─────────────╮
│ Metric                │ Score    │
│ Retrieval Hit Rate@k  │ 93.33%   │
│ Avg Groundedness (1-5)│ 4.60     │
╰──────────────────────────────────╯

╭─ Detailed Results ───────────────────────────────────╮
│ #  │ Question          │ Hit │ Ground. │ Citations │
│ 1  │ What is super...  │ ✓   │ 5       │ machine...│
│ 2  │ What are the...   │ ✓   │ 5       │ python... │
...
╰──────────────────────────────────────────────────────╯
```

## CLI Reference

**Ingest:**
```bash
rag ingest <path> [--chunk-size 2000] [--overlap 200] [--index-path ./data/index]
```

**Ask:**
```bash
rag ask "question" [--topk 5] [--index-path ./data/index]
```

**Eval:**
```bash
rag eval --data qa.jsonl [--topk 5] [--groundedness] [--output results.json]
```

## Running Tests

```bash
pytest tests/
```

Tests chunking logic (overlap, boundaries) and retrieval math (cosine similarity, top-k).

## Project Structure

```
mini-rag/
├── README.md
├── pyproject.toml
├── .env.example
├── rag/
│   ├── __init__.py
│   ├── cli.py           # CLI entrypoint
│   ├── ingest.py        # Document loading
│   ├── chunking.py      # Text chunking with overlap
│   ├── embed.py         # Embedding providers
│   ├── store.py         # Vector storage (NumPy + JSONL)
│   ├── retrieve.py      # Cosine similarity search
│   ├── prompt.py        # RAG prompt building
│   ├── llm.py           # LLM providers
│   ├── eval.py          # Evaluation harness
│   └── utils.py         # Data models
├── sample_docs/         # Example documents
│   ├── machine_learning.md
│   ├── python_programming.md
│   ├── vector_databases.md
│   └── software_architecture.txt
├── eval/
│   └── qa.jsonl         # Evaluation questions
└── tests/
    ├── test_chunking.py
    └── test_retrieve.py
```

## Design Decisions & Tradeoffs

### Why NumPy instead of FAISS?

For <100k chunks, NumPy is fast enough (sub-second for thousands of vectors) and you can actually read the code. If you're doing millions of vectors in production, use FAISS or a real vector DB.

### Chunking Strategy

Paragraph-aware chunking with overlap. Tries to split on `\n\n` boundaries when possible. Overlap means chunks share 200 chars so you don't lose context at edges. You can tune size to trade off precision vs. context.

Could also do semantic chunking (split on topic changes) or sentence-level, but paragraphs work well enough.

### Storage Format

JSONL + NPY. You can open the files and see what's in them. Easy to version control and backup. Downside: re-ingesting rebuilds the whole index. For production with frequent updates, use SQLite or a proper vector DB.

### Provider Abstraction

Embedding and LLM providers use ABCs. Want to use Claude instead of OpenAI? Just implement `LLMProvider`. Want local models? Implement the interface for Ollama or llama.cpp.

## Limitations

**Long documents**: Chunking breaks on files >10MB. Preprocess them first.

**No incremental updates**: Re-ingesting rebuilds the entire index from scratch.

**No hybrid search**: Pure vector search. Misses exact keyword matches. Add BM25 if you need it.

**Citation parsing**: Uses regex. Breaks if the LLM decides to cite differently.

**Cold start**: First query loads the index from disk.

### When RAG doesn't work

If your docs don't contain the answer, RAG can't help. If the answer needs reasoning across many chunks, it'll struggle. If the question is ambiguous, results will be random.

Fixes: better chunking, metadata filtering, query rewriting, multi-hop retrieval, or fine-tuning.

## Extending

**Add a provider:**
```python
class MyEmbedding(EmbeddingProvider):
    def embed_text(self, text: str) -> np.ndarray:
        # your code
        pass
```

**Add reranking:**
```python
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
scores = reranker.predict([(query, chunk.text) for chunk in retrieved])
```

**Add metadata filtering:**
```python
filtered = [c for c in chunks if c.metadata['category'] == 'technical']
```

## Performance

M1 MacBook Pro:
- Ingest 4 docs (23 chunks): ~5s
- Query: ~0.3s
- Eval (15 questions): ~45s

Most time is API calls. Local models are faster but worse quality.

## License

MIT

## Contributing

Fork it and hack on it. Some ideas:

- PDF support
- FAISS indexing
- Streamlit UI
- Multimodal (images)
- Query rewriting
- Async ingestion
