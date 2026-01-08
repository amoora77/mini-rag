# Vector Databases and Embeddings

Vector databases are specialized systems designed to store and query high-dimensional vector embeddings efficiently. They've become essential infrastructure for modern AI applications, especially those involving semantic search and retrieval-augmented generation (RAG).

## What are Vector Embeddings?

Vector embeddings are numerical representations of data in high-dimensional space. They capture semantic meaning, allowing computers to understand similarity between items. Common types include:

- Text embeddings: Represent words, sentences, or documents as vectors
- Image embeddings: Represent visual content as vectors
- Audio embeddings: Represent sound or speech as vectors

Modern embedding models like OpenAI's text-embedding-3-small or sentence transformers can convert text into dense vectors (typically 384 to 3072 dimensions) that preserve semantic relationships.

## Why Vector Databases?

Traditional databases struggle with high-dimensional vector similarity search. Vector databases solve this with specialized indexing structures like:

- HNSW (Hierarchical Navigable Small World): Graph-based approximate nearest neighbor search
- IVF (Inverted File Index): Partitions vectors into clusters
- Product Quantization: Compresses vectors while preserving similarity

These techniques enable fast approximate nearest neighbor (ANN) search over millions or billions of vectors.

## Popular Vector Databases

Several vector database solutions have emerged:

- Pinecone: Fully managed, cloud-native vector database
- Weaviate: Open-source with GraphQL API and hybrid search
- Qdrant: High-performance with filtering capabilities
- Milvus: Open-source, scalable for billion-scale datasets
- Chroma: Lightweight, designed for embeddings and LLM apps
- FAISS: Facebook's library for efficient similarity search

Each has trade-offs in performance, features, ease of use, and cost.

## RAG (Retrieval-Augmented Generation)

RAG combines information retrieval with language model generation. The process:

1. User asks a question
2. Question is converted to an embedding
3. Vector database retrieves similar document chunks
4. Retrieved chunks are added to LLM prompt as context
5. LLM generates an answer based on the context

This approach grounds LLM responses in actual documents, reducing hallucinations and enabling answers about proprietary or recent data not in the model's training set.

## Chunking Strategies

Before storing documents in a vector database, they're typically split into chunks. Effective chunking strategies include:

- Fixed-size chunking: Split text every N characters or tokens
- Sentence-based chunking: Preserve sentence boundaries
- Paragraph-based chunking: Keep paragraphs intact
- Semantic chunking: Split based on topic changes
- Overlapping chunks: Include overlap between chunks to preserve context

The right chunk size depends on your use case. Smaller chunks (200-500 tokens) provide precise retrieval but may lack context. Larger chunks (1000-2000 tokens) provide more context but may be less precise.

## Similarity Metrics

Vector databases use distance or similarity metrics to find relevant vectors:

- Cosine similarity: Measures angle between vectors (common for normalized embeddings)
- Euclidean distance: Straight-line distance in vector space
- Dot product: Similar to cosine for normalized vectors but faster

Cosine similarity is most common for text embeddings as it's invariant to vector magnitude and focuses on direction.

## Hybrid Search

Modern vector databases often support hybrid search combining:

- Vector similarity search (semantic)
- Keyword/BM25 search (lexical)

Results are merged using algorithms like Reciprocal Rank Fusion (RRF). This combines the best of both worlds - semantic understanding from vectors and exact keyword matching from traditional search.
