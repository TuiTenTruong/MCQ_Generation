from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from trainmcq_pipeline.textbook_passage_selection import (
    PassageSelectionConfig,
    TextPage,
    passage_to_context,
    read_pages_jsonl,
    read_pdf_pages,
    read_text_pages,
    scored_passage_to_dict,
    select_passages,
)


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select high-value textbook passages and export graph-extraction contexts. "
            "Use this before running expensive graph extraction on a long textbook."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pdf-file", type=Path, help="PDF textbook. Text is extracted page by page with pypdf.")
    source.add_argument("--text-file", type=Path, help="UTF-8 textbook text. Form-feed characters split pages.")
    source.add_argument("--pages-jsonl", type=Path, help="JSONL pages with text/page_number/title fields.")
    source.add_argument("--stdin", action="store_true", help="Read textbook text from stdin.")

    parser.add_argument("--book-title", default="", help="Human title stored in exported context metadata.")
    parser.add_argument("--source-id", default="", help="Stable source identifier, usually file stem or upload id.")
    parser.add_argument("--output-dir", type=Path, default=Path("local_run_outputs/textbook_passage_selection"))
    parser.add_argument("--max-passages", type=positive_int, default=40)
    parser.add_argument("--min-chars", type=positive_int, default=350)
    parser.add_argument("--target-chars", type=positive_int, default=900)
    parser.add_argument("--max-chars", type=positive_int, default=1400)
    parser.add_argument("--overlap-units", type=non_negative_int, default=1)
    parser.add_argument(
        "--max-per-page",
        type=non_negative_int,
        default=2,
        help="0 disables page quota. Only applies when page numbers are known.",
    )
    parser.add_argument("--min-score", type=float, default=0.32)
    parser.add_argument("--diversity-threshold", type=float, default=0.72)
    parser.add_argument(
        "--keep-visual-blocks",
        action="store_true",
        help="Keep figure/table/caption sentences. Default drops them because images are not processed yet.",
    )
    return parser.parse_args()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def write_review_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    fieldnames = [
        "rank",
        "score",
        "page_start",
        "char_count",
        "sentence_count",
        "selection_reasons",
        "cue_counts",
        "score_breakdown",
        "text_preview",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "rank": row.get("rank"),
                "score": row.get("score"),
                "page_start": row.get("page_start"),
                "char_count": row.get("char_count"),
                "sentence_count": row.get("sentence_count"),
                "selection_reasons": ";".join(row.get("selection_reasons", [])),
                "cue_counts": json.dumps(row.get("cue_counts", {}), ensure_ascii=False, sort_keys=True),
                "score_breakdown": json.dumps(row.get("score_breakdown", {}), ensure_ascii=False, sort_keys=True),
                "text_preview": str(row.get("text", ""))[:260],
            })
    return path


def read_stdin_pages(book_title: str) -> list[TextPage]:
    text = sys.stdin.read()
    has_page_breaks = "\f" in text
    raw_pages = text.split("\f") if has_page_breaks else [text]
    pages = []
    for index, page_text in enumerate(raw_pages, start=1):
        page_text = str(page_text or "").strip()
        if page_text:
            pages.append(TextPage(text=page_text, page_number=index if has_page_breaks else None, title=book_title))
    return pages


def load_pages(args: argparse.Namespace) -> tuple[list[TextPage], str, str]:
    if args.pdf_file:
        book_title = args.book_title or args.pdf_file.stem
        source_id = args.source_id or args.pdf_file.stem
        return read_pdf_pages(args.pdf_file, title=book_title), book_title, source_id
    if args.text_file:
        book_title = args.book_title or args.text_file.stem
        source_id = args.source_id or args.text_file.stem
        return read_text_pages(args.text_file, title=book_title), book_title, source_id
    if args.pages_jsonl:
        book_title = args.book_title or args.pages_jsonl.stem
        source_id = args.source_id or args.pages_jsonl.stem
        return read_pages_jsonl(args.pages_jsonl, default_title=book_title), book_title, source_id
    book_title = args.book_title or "stdin_textbook"
    source_id = args.source_id or "stdin_textbook"
    return read_stdin_pages(book_title), book_title, source_id


def main() -> int:
    args = parse_args()
    if args.min_chars > args.target_chars or args.target_chars > args.max_chars:
        raise ValueError("--min-chars <= --target-chars <= --max-chars is required.")

    pages, book_title, source_id = load_pages(args)
    if not pages:
        raise ValueError("No readable textbook pages were loaded.")

    config = PassageSelectionConfig(
        max_passages=args.max_passages,
        min_chars=args.min_chars,
        target_chars=args.target_chars,
        max_chars=args.max_chars,
        overlap_units=args.overlap_units,
        max_per_page=args.max_per_page,
        min_score=args.min_score,
        diversity_threshold=args.diversity_threshold,
        drop_visual_blocks=not args.keep_visual_blocks,
    )
    selected, scored_candidates, summary = select_passages(pages, config)

    selected_rows = [
        scored_passage_to_dict(item, rank=index)
        for index, item in enumerate(selected, start=1)
    ]
    candidate_rows = [
        scored_passage_to_dict(item, rank=index)
        for index, item in enumerate(scored_candidates, start=1)
    ]
    context_rows = [
        passage_to_context(item, text_id=index - 1, book_title=book_title, source_id=source_id)
        for index, item in enumerate(selected, start=1)
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected_contexts_path = write_jsonl(args.output_dir / "selected_contexts.jsonl", context_rows)
    selected_passages_path = write_jsonl(args.output_dir / "selected_passages.jsonl", selected_rows)
    candidates_path = write_jsonl(args.output_dir / "passage_candidates.jsonl", candidate_rows)
    review_path = write_review_csv(args.output_dir / "selected_passages_review.csv", selected_rows)
    summary.update({
        "book_title": book_title,
        "source_id": source_id,
        "selected_contexts_jsonl": str(selected_contexts_path),
        "selected_passages_jsonl": str(selected_passages_path),
        "passage_candidates_jsonl": str(candidates_path),
        "selected_passages_review_csv": str(review_path),
    })
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Prepared textbook graph contexts:")
    print(f"  pages:      {summary['page_count']}")
    print(f"  candidates: {summary['candidate_count']}")
    print(f"  selected:   {summary['selected_count']}")
    print(f"  score avg:  {summary['score_avg']}")
    print(f"  contexts:   {selected_contexts_path}")
    print(f"  review:     {review_path}")
    print(f"  summary:    {summary_path}")
    print()
    print("Next graph-extraction command:")
    print(
        "python run_textbook_graph_extraction.py "
        f"--contexts-jsonl {selected_contexts_path} "
        "--output-dir local_run_outputs/textbook_graph_extraction"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
