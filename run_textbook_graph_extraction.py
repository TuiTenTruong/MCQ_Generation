from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from trainmcq_pipeline.qa_graph_alignment import stable_id


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run graph extraction on selected textbook passages. "
            "The input contexts can have empty qas because this route is for user textbooks, not SFT alignment."
        )
    )
    parser.add_argument("--contexts-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("local_run_outputs/textbook_graph_extraction"))
    parser.add_argument("--max-contexts", type=positive_int, default=None)
    parser.add_argument("--mcq-limit", type=positive_int, default=3)
    parser.add_argument("--with-mcq", action="store_true", help="Also generate MCQs after graph extraction.")
    parser.add_argument("--with-rebel", action="store_true", help="Enable REBEL OpenIE. Slower, but can improve graph recall.")
    parser.add_argument("--use-fastcoref", action="store_true", help="Enable FastCoref preprocessing when available.")
    parser.add_argument(
        "--allow-model-downloads",
        action="store_true",
        help="Allow HF/model downloads. By default only local cache/lightweight fallbacks are used.",
    )
    parser.add_argument("--resume-checkpoint", action="store_true")
    parser.add_argument("--stop-after-seconds", type=float, default=None)
    parser.add_argument("--continue-on-context-error", action="store_true")
    return parser.parse_args()


def normalize_space(value: Any) -> str:
    return " ".join(str(value or "").replace("\u00a0", " ").split())


def load_contexts_jsonl(path: Path) -> list[dict[str, Any]]:
    contexts = []
    with Path(path).open(encoding="utf-8") as file:
        for position, line in enumerate(file):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Context row {position} is not a JSON object.")
            text = normalize_space(row.get("text", "") or row.get("context", ""))
            if not text:
                raise ValueError(f"Context row {position} has empty text.")
            context = dict(row)
            context["text"] = text
            context.setdefault("context_id", stable_id(text, prefix="context"))
            context.setdefault("text_id", position)
            context.setdefault("source", "textbook")
            context.setdefault("squad_index", -1)
            context.setdefault("squad_indices", [])
            context.setdefault("title", context.get("context_id", f"textbook_passage_{position}"))
            qas = context.get("qas") or []
            if not isinstance(qas, list):
                qas = []
            context["qas"] = qas
            context["qa_count"] = len(qas)
            contexts.append(context)
    if not contexts:
        raise ValueError(f"No contexts loaded from {path}")
    return contexts


def configure_runtime(args: argparse.Namespace) -> None:
    os.environ["TRAINMCQ_USE_REBEL"] = "1" if args.with_rebel else "0"
    os.environ["TRAINMCQ_USE_FASTCOREF"] = "1" if args.use_fastcoref else "0"
    if args.allow_model_downloads:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        os.environ.pop("TRAINMCQ_FORCE_HASHING_EMBEDDING", None)
        os.environ.pop("TRAINMCQ_FORCE_SIMPLE_KEYWORD", None)
    else:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TRAINMCQ_FORCE_HASHING_EMBEDDING", "1")
        os.environ.setdefault("TRAINMCQ_FORCE_SIMPLE_KEYWORD", "1")


def load_checkpoint(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, list):
        raise ValueError(f"Checkpoint must be a JSON list: {path}")
    return payload


def summarize_results(results: list[dict[str, Any]], *, selected_contexts: int) -> dict[str, Any]:
    errors = [result for result in results if result.get("pipeline_error")]
    return {
        "selected_contexts": selected_contexts,
        "result_contexts": len(results),
        "error_contexts": len(errors),
        "total_nodes": sum(int(result.get("nodes_count") or 0) for result in results),
        "total_edges": sum(int(result.get("edges_count") or 0) for result in results),
        "total_mcqs": sum(len(result.get("mcqs", []) or []) for result in results),
        "graphable_contexts": sum(
            1
            for result in results
            if int(result.get("nodes_count") or 0) > 0 and int(result.get("edges_count") or 0) > 0
        ),
    }


def main() -> int:
    args = parse_args()
    configure_runtime(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    contexts = load_contexts_jsonl(args.contexts_jsonl)
    if args.max_contexts is not None:
        contexts = contexts[: args.max_contexts]

    checkpoint_path = args.output_dir / "textbook_graph_checkpoint.json"
    initial_results = load_checkpoint(checkpoint_path) if args.resume_checkpoint else []

    from trainmcq_pipeline.pipeline import run_squad_experiment, save_squad_baseline_outputs

    results = run_squad_experiment(
        contexts,
        mcq_limit_per_text=args.mcq_limit,
        max_texts=len(contexts),
        checkpoint_every=1,
        generate_mcq_questions=args.with_mcq,
        checkpoint_path=checkpoint_path,
        initial_results=initial_results,
        stop_after_seconds=args.stop_after_seconds,
        continue_on_error=args.continue_on_context_error,
    )
    output_info = save_squad_baseline_outputs(
        results,
        baseline_json_path=args.output_dir / "textbook_graph_results.json",
        baseline_csv_path=args.output_dir / "textbook_mcq_review.csv",
        export_question_training=False,
    )
    summary = {
        **summarize_results(results, selected_contexts=len(contexts)),
        "contexts_jsonl": str(args.contexts_jsonl),
        "with_mcq": bool(args.with_mcq),
        "with_rebel": bool(args.with_rebel),
        "use_fastcoref": bool(args.use_fastcoref),
        "output_info": output_info,
    }
    summary_path = args.output_dir / "textbook_graph_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Textbook graph extraction summary:")
    print(f"  contexts:   {summary['result_contexts']} / {summary['selected_contexts']}")
    print(f"  graphable:  {summary['graphable_contexts']}")
    print(f"  nodes:      {summary['total_nodes']}")
    print(f"  edges:      {summary['total_edges']}")
    print(f"  errors:     {summary['error_contexts']}")
    print(f"  results:    {args.output_dir / 'textbook_graph_results.json'}")
    print(f"  summary:    {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
