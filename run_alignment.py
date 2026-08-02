from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose QA alignment against raw graph artifacts."
    )
    parser.add_argument("--raw-graphs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("raw_graph_eval", "oracle_diagnostic"),
        default="raw_graph_eval",
    )
    parser.add_argument("--only-failed", action="store_true")
    parser.add_argument("--include-warnings", action="store_true")
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8-sig") as handle:
        lines = [line.strip() for line in handle if line.strip()]
        for line_number, line in enumerate(lines, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if line_number == len(lines):
                    print(f"Warning: ignoring corrupt final JSONL line {line_number}: {path}", flush=True)
                    break
                raise
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object.")
            yield row


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
            count += 1
    return count


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def raw_alignment_rows(results: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from trainmcq_pipeline.qa_graph_alignment import align_qas_to_graph_result

    all_rows = []
    failed_contexts = []
    for result in results:
        if result.get("pipeline_error"):
            failed_contexts.append(
                {
                    "context_id": result.get("context_id", ""),
                    "title": result.get("title", ""),
                    "pipeline_error": result.get("pipeline_error", {}),
                }
            )
            continue
        for alignment in align_qas_to_graph_result(result):
            row = dict(alignment)
            row["stage"] = "raw_graph_eval"
            all_rows.append(row)
    return all_rows, failed_contexts


def oracle_diagnostic_rows(
    results: list[dict[str, Any]],
    *,
    only_failed: bool,
    include_warnings: bool,
) -> list[dict[str, Any]]:
    from trainmcq_pipeline.qa_graph_alignment import (
        align_qas_to_graph_result,
        make_oracle_graph_payload,
    )

    diagnostics = []
    for result in results:
        if result.get("pipeline_error"):
            continue
        qas = list(result.get("qas", []) or [])
        raw_alignments = align_qas_to_graph_result(result, qas=qas)
        candidate_indexes = []
        for index, alignment in enumerate(raw_alignments):
            status = alignment.get("status", "")
            if not only_failed:
                candidate_indexes.append(index)
            elif status in {"failed", "partial"} or (include_warnings and status == "aligned_with_warnings"):
                candidate_indexes.append(index)
        if not candidate_indexes:
            continue
        oracle_graph = make_oracle_graph_payload(
            result.get("graph", {}),
            raw_alignments,
            context_text=result.get("text", ""),
        )
        selected_qas = [qas[index] for index in candidate_indexes if index < len(qas)]
        oracle_alignments = align_qas_to_graph_result({**result, "graph": oracle_graph}, qas=selected_qas)
        for raw_index, oracle_alignment in zip(candidate_indexes, oracle_alignments):
            raw_alignment = raw_alignments[raw_index]
            diagnostics.append(
                {
                    "context_id": result.get("context_id", ""),
                    "question_id": raw_alignment.get("id", ""),
                    "raw_status": raw_alignment.get("status", ""),
                    "oracle_status": oracle_alignment.get("status", ""),
                    "raw_failure_reasons": raw_alignment.get("failure_reasons", []),
                    "oracle_failure_reasons": oracle_alignment.get("failure_reasons", []),
                    "raw_target_relation": raw_alignment.get("target_relation", ""),
                    "oracle_target_relation": oracle_alignment.get("target_relation", ""),
                    "oracle_repaired": oracle_alignment.get("status") == "aligned"
                    and raw_alignment.get("status") != "aligned",
                    "raw_alignment": raw_alignment,
                    "oracle_alignment": oracle_alignment,
                }
            )
    return diagnostics


def metrics_for(rows: list[dict[str, Any]], failed_contexts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    statuses = collections.Counter(row.get("status", "unknown") for row in rows)
    reasons = collections.Counter(reason for row in rows for reason in row.get("failure_reasons", []) or [])
    aligned = statuses.get("aligned", 0) + statuses.get("aligned_with_warnings", 0)
    total = len(rows)
    return {
        "qa_total": total,
        "qa_aligned": aligned,
        "alignment_rate": round(aligned / max(total, 1), 4),
        "status_counts": dict(sorted(statuses.items())),
        "failure_reason_counts": dict(sorted(reasons.items())),
        "failed_contexts": len(failed_contexts or []),
    }


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = list(iter_jsonl(args.raw_graphs))

    if args.mode == "raw_graph_eval":
        rows, failed_contexts = raw_alignment_rows(results)
        write_jsonl(args.output_dir / "raw_alignments.jsonl", rows)
        write_jsonl(args.output_dir / "failed_contexts.jsonl", failed_contexts)
        metrics = metrics_for(rows, failed_contexts)
        metrics["mode"] = args.mode
        write_json(args.output_dir / "metrics.json", metrics)
        print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
        return 0

    rows = oracle_diagnostic_rows(
        results,
        only_failed=args.only_failed,
        include_warnings=args.include_warnings,
    )
    write_jsonl(args.output_dir / "oracle_diagnostics.jsonl", rows)
    metrics = {
        "mode": args.mode,
        "diagnostic_rows": len(rows),
        "raw_status_counts": dict(collections.Counter(row.get("raw_status", "") for row in rows)),
        "oracle_status_counts": dict(collections.Counter(row.get("oracle_status", "") for row in rows)),
        "oracle_repaired_count": sum(bool(row.get("oracle_repaired")) for row in rows),
    }
    write_json(args.output_dir / "metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
