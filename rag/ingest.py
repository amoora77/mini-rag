from pathlib import Path
from typing import List
from rich.console import Console

from .utils import Document, normalize_text, load_text_file

console = Console()


class DocumentIngester:
    SUPPORTED_EXTENSIONS = {".txt", ".md"}

    def __init__(self, base_path: Path):
        self.base_path = base_path.resolve()

    def ingest_directory(self, directory: Path) -> List[Document]:
        directory = directory.resolve()
        documents = []

        files = []
        for ext in self.SUPPORTED_EXTENSIONS:
            files.extend(directory.rglob(f"*{ext}"))

        if not files:
            console.print(f"[yellow]Warning: No supported files found in {directory}[/yellow]")
            return documents

        console.print(f"Found {len(files)} document(s) to ingest...")

        for file_path in sorted(files):
            try:
                doc = self._ingest_file(file_path)
                documents.append(doc)
                console.print(f"  ✓ Ingested: {doc.doc_id}")
            except Exception as e:
                console.print(f"  ✗ Failed to ingest {file_path}: {e}", style="red")

        console.print(f"[green]Successfully ingested {len(documents)} document(s)[/green]")
        return documents

    def _ingest_file(self, file_path: Path) -> Document:
        try:
            doc_id = str(file_path.relative_to(self.base_path))
        except ValueError:
            doc_id = file_path.name

        raw_text = load_text_file(file_path)
        normalized_text = normalize_text(raw_text)

        metadata = {
            "source_path": str(file_path),
            "file_size": file_path.stat().st_size,
            "extension": file_path.suffix,
        }

        return Document(doc_id=doc_id, text=normalized_text, metadata=metadata)
