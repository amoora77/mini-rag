import argparse
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

from .ingest import DocumentIngester
from .chunking import TextChunker
from .embed import get_embedding_provider
from .store import VectorStore
from .retrieve import VectorRetriever
from .llm import get_llm_provider
from .prompt import build_rag_prompt, extract_citations
from .utils import RAGResponse
from .eval import RAGEvaluator, load_eval_data, save_eval_results

console = Console()

load_dotenv()


class MiniRAG:
    def __init__(self, index_path: str = "./data/index"):
        self.index_path = Path(index_path)
        self.store = VectorStore(self.index_path)
        self.embedding_provider = None
        self.llm_provider = None
        self.retriever = None

    def ingest(self, docs_path: str, max_chars: int = 2000, overlap: int = 200):
        docs_dir = Path(docs_path)
        if not docs_dir.exists():
            console.print(f"[red]Error: Directory {docs_path} does not exist[/red]")
            return

        console.print(f"[bold]Ingesting documents from {docs_path}...[/bold]\n")

        ingester = DocumentIngester(docs_dir)
        documents = ingester.ingest_directory(docs_dir)

        if not documents:
            console.print("[yellow]No documents to process[/yellow]")
            return

        console.print(f"\n[bold]Chunking {len(documents)} document(s)...[/bold]")
        chunker = TextChunker(max_chars=max_chars, overlap=overlap)
        all_chunks = []
        for doc in documents:
            chunks = chunker.chunk_document(doc)
            all_chunks.extend(chunks)
        console.print(f"  Created {len(all_chunks)} chunks")

        console.print("\n[bold]Generating embeddings...[/bold]")
        self.embedding_provider = get_embedding_provider("openai")
        chunk_texts = [chunk.text for chunk in all_chunks]

        from tqdm import tqdm
        vectors = self.embedding_provider.embed_batch(
            tqdm(chunk_texts, desc="Embedding chunks")
        )
        console.print(f"  Generated {len(vectors)} embeddings")

        console.print("\n[bold]Saving index...[/bold]")
        self.store.save(
            chunks=all_chunks,
            vectors=vectors,
            embedding_model=self.embedding_provider.get_model_name(),
            embedding_dim=self.embedding_provider.get_dimension(),
        )

        console.print(f"\n[green]✓ Successfully indexed {len(all_chunks)} chunks[/green]")

    def ask(self, question: str, top_k: int = 5) -> RAGResponse:
        if not self.store.load():
            console.print("[red]Error: No index found. Run 'rag ingest' first.[/red]")
            sys.exit(1)

        if not self.embedding_provider:
            self.embedding_provider = get_embedding_provider("openai")
        if not self.llm_provider:
            self.llm_provider = get_llm_provider("openai")

        self.retriever = VectorRetriever(self.store, self.embedding_provider)

        console.print(f"\n[bold]Retrieving relevant chunks...[/bold]")
        retrieved_chunks = self.retriever.retrieve(question, top_k=top_k)

        console.print(f"[bold]Generating answer...[/bold]")
        system_prompt, user_prompt = build_rag_prompt(question, retrieved_chunks)
        answer = self.llm_provider.generate(system_prompt, user_prompt)

        citations = extract_citations(answer)

        return RAGResponse(
            answer=answer,
            retrieved_chunks=retrieved_chunks,
            citations=citations,
        )


def cmd_ingest(args):
    rag = MiniRAG(index_path=args.index_path)
    rag.ingest(args.path, max_chars=args.chunk_size, overlap=args.overlap)


def cmd_ask(args):
    rag = MiniRAG(index_path=args.index_path)
    response = rag.ask(args.question, top_k=args.topk)

    console.print(Panel(Markdown(response.answer), title="[bold green]Answer[/bold green]", expand=False))

    console.print(f"\n[bold]Sources ({len(response.retrieved_chunks)}):[/bold]")
    for i, rc in enumerate(response.retrieved_chunks, 1):
        citation = rc.chunk.get_citation()
        score = rc.score
        preview = rc.chunk.text[:100].replace("\n", " ")
        console.print(f"  [{i}] {citation} (score: {score:.3f})")
        console.print(f"      {preview}...")

    if response.citations:
        console.print(f"\n[bold]Citations found in answer:[/bold] {', '.join(response.citations)}")


def cmd_eval(args):
    console.print(f"[bold]Loading evaluation data from {args.data}...[/bold]")
    eval_items = load_eval_data(Path(args.data))
    console.print(f"Loaded {len(eval_items)} evaluation items")

    rag = MiniRAG(index_path=args.index_path)

    llm_for_judge = get_llm_provider("openai") if args.groundedness else None
    evaluator = RAGEvaluator(llm_provider=llm_for_judge)

    results = evaluator.run_evaluation(
        eval_items=eval_items,
        rag_system=rag,
        top_k=args.topk,
        check_groundedness=args.groundedness,
    )

    evaluator.print_results(results)

    if args.output:
        save_eval_results(results, Path(args.output))


def main():
    parser = argparse.ArgumentParser(
        description="Mini RAG: A minimal retrieval-augmented generation system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--index-path",
        default=os.getenv("RAG_INDEX_PATH", "./data/index"),
        help="Path to the index directory (default: ./data/index)",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents and build index")
    ingest_parser.add_argument("path", help="Path to documents directory")
    ingest_parser.add_argument("--chunk-size", type=int, default=2000, help="Max chunk size in characters")
    ingest_parser.add_argument("--overlap", type=int, default=200, help="Overlap between chunks")
    ingest_parser.set_defaults(func=cmd_ingest)

    ask_parser = subparsers.add_parser("ask", help="Ask a question")
    ask_parser.add_argument("question", help="Question to ask")
    ask_parser.add_argument("--topk", type=int, default=5, help="Number of chunks to retrieve")
    ask_parser.set_defaults(func=cmd_ask)

    eval_parser = subparsers.add_parser("eval", help="Run evaluation")
    eval_parser.add_argument("--data", required=True, help="Path to evaluation JSONL file")
    eval_parser.add_argument("--topk", type=int, default=5, help="Number of chunks to retrieve")
    eval_parser.add_argument("--groundedness", action="store_true", help="Evaluate groundedness using LLM judge")
    eval_parser.add_argument("--output", help="Path to save results JSON")
    eval_parser.set_defaults(func=cmd_eval)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
