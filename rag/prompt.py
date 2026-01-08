from typing import List
import re

from .utils import RetrievedChunk


SYSTEM_PROMPT = """You are a helpful assistant that answers questions based ONLY on the provided context.

IMPORTANT RULES:
1. Answer ONLY using information from the provided context sources
2. If the answer is not in the context, say "I don't have enough information to answer that question."
3. You MUST cite your sources using the format (source_id) immediately after each claim
4. Use the exact source IDs provided in the context
5. Be concise but complete
6. Do not make up or infer information not present in the sources"""


def build_rag_prompt(query: str, retrieved_chunks: List[RetrievedChunk]) -> tuple[str, str]:
    context_parts = []
    for i, retrieved in enumerate(retrieved_chunks, 1):
        chunk = retrieved.chunk
        citation = chunk.get_citation()
        context_block = f"""[SOURCE: {citation}]
{chunk.text}"""
        context_parts.append(context_block)

    context = "\n\n".join(context_parts)

    user_prompt = f"""Context:
{context}

Question: {query}

Please answer the question using ONLY the information from the context above. Remember to cite your sources using the exact source IDs shown (e.g., (filename.md#chunk_001))."""

    return SYSTEM_PROMPT, user_prompt


def extract_citations(answer_text: str) -> List[str]:
    # Pattern: (filename#chunk_id) where chunk_id is like chunk_000
    pattern = r"\(([^)]+#chunk_\d+)\)"
    matches = re.findall(pattern, answer_text)

    # Return unique citations in order
    seen = set()
    unique_citations = []
    for citation in matches:
        if citation not in seen:
            seen.add(citation)
            unique_citations.append(citation)

    return unique_citations
