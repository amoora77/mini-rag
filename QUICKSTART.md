# Quick Start Guide

Get started with Mini RAG in 5 minutes.

## Installation

```bash
git clone https://github.com/amoora77/mini-rag
cd mini-rag
pip install -e .
```

Or with requirements.txt:
```bash
pip install -r requirements.txt
```

## Setup API Key

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:
```
OPENAI_API_KEY=sk-your-key-here
```

## Try It Out

### 1. Index the sample documents

```bash
rag ingest sample_docs
```

You should see:
```
Found 4 document(s) to ingest...
  ✓ Ingested: machine_learning.md
  ✓ Ingested: python_programming.md
  ✓ Ingested: software_architecture.txt
  ✓ Ingested: vector_databases.md

Chunking 4 document(s)...
  Created 23 chunks

Generating embeddings...
  Generated 23 embeddings

Saving index...
✓ Successfully indexed 23 chunks
```

### 2. Ask your first question

```bash
rag ask "What is RAG?"
```

Expected output includes the answer with citations like `(vector_databases.md#chunk_003)`.

### 3. Try more questions

```bash
rag ask "What are the advantages of Python?"
rag ask "Explain supervised learning"
rag ask "What is microservices architecture?"
```

### 4. Run evaluation

```bash
rag eval --data eval/qa.jsonl
```

This tests the system on 15 questions and shows retrieval accuracy.

### 5. Run tests

```bash
pytest tests/
```

All 15 tests should pass.

## Next Steps

- Add your own documents to a folder and run `rag ingest <folder>`
- Adjust chunk size: `rag ingest docs --chunk-size 1500 --overlap 150`
- Retrieve more chunks: `rag ask "question" --topk 10`
- Create your own evaluation sets in JSONL format

## Understanding the Code

Start reading from:
1. `rag/cli.py` - Main entry point
2. `rag/ingest.py` - Document loading
3. `rag/chunking.py` - Chunking logic
4. `rag/retrieve.py` - Cosine similarity implementation
5. `rag/prompt.py` - Prompt construction

## Troubleshooting

**"No index found" error**: Run `rag ingest` first to create the index.

**API errors**: Check your `.env` file has a valid `OPENAI_API_KEY`.

**Import errors**: Make sure you ran `pip install -e .` from the project root.

**Tests failing**: Ensure you have pytest installed: `pip install pytest`
