from typing import List
import re

from .utils import Chunk, Document


class TextChunker:
    def __init__(self, max_chars: int = 2000, overlap: int = 200):
        if overlap >= max_chars:
            raise ValueError("Overlap must be less than max_chars")
        self.max_chars = max_chars
        self.overlap = overlap

    def chunk_document(self, document: Document) -> List[Chunk]:
        chunks = self.chunk_text(document.text)
        chunk_objects = []
        for i, (text, start, end) in enumerate(chunks):
            chunk_id = f"chunk_{i:03d}"
            chunk_objects.append(
                Chunk(
                    doc_id=document.doc_id,
                    chunk_id=chunk_id,
                    text=text,
                    start_char=start,
                    end_char=end,
                )
            )
        return chunk_objects

    def chunk_text(self, text: str) -> List[tuple[str, int, int]]:
        if not text.strip():
            return []

        paragraphs = self._split_into_paragraphs(text)
        chunks = []
        current_chunk = []
        current_length = 0
        current_start = 0

        for para_text, para_start, para_end in paragraphs:
            para_length = len(para_text)

            if para_length > self.max_chars:
                if current_chunk:
                    chunk_text = "".join(current_chunk)
                    chunks.append((chunk_text, current_start, current_start + len(chunk_text)))
                    current_chunk = []
                    current_length = 0

                hard_chunks = self._hard_split_text(para_text, para_start)
                chunks.extend(hard_chunks)
                current_start = para_end
                continue

            if current_length + para_length > self.max_chars and current_chunk:
                chunk_text = "".join(current_chunk)
                chunks.append((chunk_text, current_start, current_start + len(chunk_text)))
                current_chunk, current_start = self._create_overlap_chunk(chunk_text, current_start)
                current_length = sum(len(p) for p in current_chunk)

            if not current_chunk:
                current_start = para_start

            current_chunk.append(para_text)
            current_length += para_length

        if current_chunk:
            chunk_text = "".join(current_chunk)
            chunks.append((chunk_text, current_start, current_start + len(chunk_text)))

        return chunks

    def _split_into_paragraphs(self, text: str) -> List[tuple[str, int, int]]:
        paragraphs = []
        parts = re.split(r"(\n\n+)", text)
        current_pos = 0
        for part in parts:
            if part.strip():
                start = current_pos
                end = current_pos + len(part)
                paragraphs.append((part, start, end))
            current_pos += len(part)
        return paragraphs

    def _hard_split_text(self, text: str, start_offset: int) -> List[tuple[str, int, int]]:
        chunks = []
        pos = 0
        while pos < len(text):
            end = min(pos + self.max_chars, len(text))
            chunk_text = text[pos:end]
            chunks.append((chunk_text, start_offset + pos, start_offset + end))
            if end < len(text):
                pos = end - self.overlap
            else:
                break
        return chunks

    def _create_overlap_chunk(self, prev_chunk_text: str, prev_start: int) -> tuple[List[str], int]:
        if len(prev_chunk_text) <= self.overlap:
            return [prev_chunk_text], prev_start
        overlap_text = prev_chunk_text[-self.overlap:]
        overlap_start = prev_start + len(prev_chunk_text) - self.overlap
        return [overlap_text], overlap_start
