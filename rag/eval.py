from pathlib import Path
from typing import List, Dict, Any
import json

from rich.console import Console
from rich.table import Table

from .llm import LLMProvider
from .utils import RetrievedChunk

console = Console()


class EvalItem:
    def __init__(self, question: str, gold_answer: str | None = None, gold_sources: List[str] | None = None):
        self.question = question
        self.gold_answer = gold_answer
        self.gold_sources = gold_sources or []


class EvalResult:
    def __init__(self, question: str, answer: str, retrieved_chunks: List[RetrievedChunk],
                 citations: List[str], hit_rate: float, groundedness_score: float | None = None):
        self.question = question
        self.answer = answer
        self.retrieved_chunks = retrieved_chunks
        self.citations = citations
        self.hit_rate = hit_rate
        self.groundedness_score = groundedness_score

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": self.citations,
            "retrieved_sources": [
                {"doc_id": rc.chunk.doc_id, "chunk_id": rc.chunk.chunk_id, "score": rc.score}
                for rc in self.retrieved_chunks
            ],
            "hit_rate": self.hit_rate,
            "groundedness_score": self.groundedness_score,
        }


class RAGEvaluator:
    def __init__(self, llm_provider: LLMProvider | None = None):
        self.llm_provider = llm_provider

    def evaluate_retrieval_hit_rate(self, retrieved_chunks: List[RetrievedChunk], gold_sources: List[str]) -> float:
        if not gold_sources:
            return 1.0

        retrieved_ids = set()
        for rc in retrieved_chunks:
            retrieved_ids.add(rc.chunk.get_citation())
            retrieved_ids.add(rc.chunk.doc_id)

        for gold in gold_sources:
            if gold in retrieved_ids:
                return 1.0

        return 0.0

    def evaluate_groundedness(self, question: str, answer: str, context_chunks: List[RetrievedChunk]) -> float:
        if not self.llm_provider:
            return None

        context_parts = []
        for rc in context_chunks:
            context_parts.append(f"[{rc.chunk.get_citation()}]\n{rc.chunk.text}")
        context = "\n\n".join(context_parts)

        system_prompt = """You are an expert evaluator assessing whether an answer is grounded in the provided context.

Rate the groundedness on a scale of 1-5:
5 = Fully supported - all claims are directly supported by the context
4 = Mostly supported - main claims supported, minor details may not be
3 = Partially supported - some claims supported, some not
2 = Minimally supported - few claims supported
1 = Not supported - claims contradict or are absent from context

Respond with ONLY a single number (1-5) and nothing else."""

        user_prompt = f"""Context:
{context}

Question: {question}

Answer: {answer}

Rate the groundedness (1-5):"""

        try:
            response = self.llm_provider.generate(system_prompt, user_prompt, max_tokens=10)
            score = int(response.strip())
            return max(1, min(5, score))
        except Exception as e:
            console.print(f"[yellow]Warning: Groundedness evaluation failed: {e}[/yellow]")
            return None

    def run_evaluation(self, eval_items: List[EvalItem], rag_system, top_k: int = 5,
                       check_groundedness: bool = True) -> List[EvalResult]:
        results = []
        console.print(f"\n[bold]Running evaluation on {len(eval_items)} items...[/bold]\n")

        for i, item in enumerate(eval_items, 1):
            console.print(f"[{i}/{len(eval_items)}] {item.question}")

            response = rag_system.ask(item.question, top_k=top_k)

            hit_rate = self.evaluate_retrieval_hit_rate(response.retrieved_chunks, item.gold_sources)

            groundedness = None
            if check_groundedness and self.llm_provider:
                groundedness = self.evaluate_groundedness(item.question, response.answer, response.retrieved_chunks)

            result = EvalResult(
                question=item.question,
                answer=response.answer,
                retrieved_chunks=response.retrieved_chunks,
                citations=response.citations,
                hit_rate=hit_rate,
                groundedness_score=groundedness,
            )
            results.append(result)

        return results

    def print_results(self, results: List[EvalResult]) -> None:
        avg_hit_rate = sum(r.hit_rate for r in results) / len(results)
        groundedness_scores = [r.groundedness_score for r in results if r.groundedness_score]
        avg_groundedness = sum(groundedness_scores) / len(groundedness_scores) if groundedness_scores else None

        console.print("\n[bold]Evaluation Summary[/bold]")
        summary_table = Table(show_header=True)
        summary_table.add_column("Metric", style="cyan")
        summary_table.add_column("Score", style="green")
        summary_table.add_row("Retrieval Hit Rate@k", f"{avg_hit_rate:.2%}")
        if avg_groundedness:
            summary_table.add_row("Avg Groundedness (1-5)", f"{avg_groundedness:.2f}")
        console.print(summary_table)

        console.print("\n[bold]Detailed Results[/bold]")
        detailed_table = Table(show_header=True)
        detailed_table.add_column("#", style="dim")
        detailed_table.add_column("Question", style="cyan", max_width=40)
        detailed_table.add_column("Hit", style="green")
        if groundedness_scores:
            detailed_table.add_column("Ground.", style="yellow")
        detailed_table.add_column("Citations", style="magenta", max_width=30)

        for i, result in enumerate(results, 1):
            row = [
                str(i),
                result.question[:60] + "..." if len(result.question) > 60 else result.question,
                "✓" if result.hit_rate > 0 else "✗",
            ]
            if groundedness_scores:
                ground_str = str(result.groundedness_score) if result.groundedness_score else "N/A"
                row.append(ground_str)

            citations_str = ", ".join(result.citations) if result.citations else "None"
            row.append(citations_str[:40] + "..." if len(citations_str) > 40 else citations_str)
            detailed_table.add_row(*row)

        console.print(detailed_table)


def load_eval_data(file_path: Path) -> List[EvalItem]:
    items = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            items.append(EvalItem(
                question=data["question"],
                gold_answer=data.get("gold_answer"),
                gold_sources=data.get("gold_sources", []),
            ))
    return items


def save_eval_results(results: List[EvalResult], output_path: Path) -> None:
    output_data = {
        "results": [r.to_dict() for r in results],
        "summary": {
            "num_questions": len(results),
            "avg_hit_rate": sum(r.hit_rate for r in results) / len(results),
            "avg_groundedness": (
                sum(r.groundedness_score for r in results if r.groundedness_score)
                / len([r for r in results if r.groundedness_score])
                if any(r.groundedness_score for r in results)
                else None
            ),
        },
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    console.print(f"\n[green]Results saved to {output_path}[/green]")
