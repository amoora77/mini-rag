from pathlib import Path
from typing import List, Optional
import json
from datetime import datetime

import numpy as np
from rich.console import Console

from .utils import Chunk, ensure_directory

console = Console()


class VectorStore:
    def __init__(self, index_path: Path):
        self.index_path = Path(index_path)
        self.vectors_file = self.index_path / "vectors.npy"
        self.metadata_file = self.index_path / "metadata.jsonl"
        self.manifest_file = self.index_path / "manifest.json"
        self.vectors: Optional[np.ndarray] = None
        self.chunks: List[Chunk] = []
        self.manifest: dict = {}

    def save(self, chunks: List[Chunk], vectors: np.ndarray, embedding_model: str, embedding_dim: int) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"Number of chunks ({len(chunks)}) must match number of vectors ({len(vectors)})")

        ensure_directory(self.index_path)

        np.save(self.vectors_file, vectors)
        console.print(f"  Saved {len(vectors)} vectors to {self.vectors_file}")

        with open(self.metadata_file, "w", encoding="utf-8") as f:
            for chunk in chunks:
                record = {
                    "doc_id": chunk.doc_id,
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        console.print(f"  Saved metadata to {self.metadata_file}")

        manifest = {
            "created_at": datetime.now().isoformat(),
            "embedding_model": embedding_model,
            "embedding_dim": embedding_dim,
            "num_chunks": len(chunks),
            "num_vectors": len(vectors),
        }
        with open(self.manifest_file, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        console.print(f"  Saved manifest to {self.manifest_file}")

        self.vectors = vectors
        self.chunks = chunks
        self.manifest = manifest

    def load(self) -> bool:
        if not self.index_path.exists():
            return False
        if not self.vectors_file.exists() or not self.metadata_file.exists():
            return False

        self.vectors = np.load(self.vectors_file)

        self.chunks = []
        with open(self.metadata_file, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                chunk = Chunk(
                    doc_id=record["doc_id"],
                    chunk_id=record["chunk_id"],
                    text=record["text"],
                    start_char=record["start_char"],
                    end_char=record["end_char"],
                )
                self.chunks.append(chunk)

        if self.manifest_file.exists():
            with open(self.manifest_file, "r", encoding="utf-8") as f:
                self.manifest = json.load(f)

        console.print(f"[green]Loaded index with {len(self.chunks)} chunks[/green]")
        return True

    def get_vectors(self) -> np.ndarray:
        if self.vectors is None:
            raise RuntimeError("Vectors not loaded. Call load() first.")
        return self.vectors

    def get_chunks(self) -> List[Chunk]:
        return self.chunks

    def get_chunk_by_index(self, index: int) -> Chunk:
        return self.chunks[index]

    def get_manifest(self) -> dict:
        return self.manifest

    def exists(self) -> bool:
        return (
            self.index_path.exists()
            and self.vectors_file.exists()
            and self.metadata_file.exists()
        )
