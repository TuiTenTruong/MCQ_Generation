from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any


def normalize_for_eval(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"\s+", " ", value)
    return re.sub(r"^[\"'`]+|[\"'`]+$", "", value)


def eval_tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize_for_eval(value))


def ngram_counts(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[index : index + n]) for index in range(max(0, len(tokens) - n + 1)))


def sentence_bleu_4(prediction: str, target: str) -> float:
    pred_tokens = eval_tokens(prediction)
    target_tokens = eval_tokens(target)
    if not pred_tokens or not target_tokens:
        return 0.0
    precisions: list[float] = []
    for n in range(1, 5):
        pred_ngrams = ngram_counts(pred_tokens, n)
        target_ngrams = ngram_counts(target_tokens, n)
        total = sum(pred_ngrams.values())
        if total == 0:
            precisions.append(1.0)
            continue
        overlap = sum(min(count, target_ngrams[gram]) for gram, count in pred_ngrams.items())
        precisions.append((overlap + 1.0) / (total + 1.0))
    brevity_penalty = 1.0
    if len(pred_tokens) < len(target_tokens):
        brevity_penalty = math.exp(1.0 - (len(target_tokens) / max(1, len(pred_tokens))))
    return brevity_penalty * math.exp(sum(math.log(value) for value in precisions) / 4.0)


def corpus_bleu_4(records: list[dict[str, Any]]) -> float:
    clipped = [0, 0, 0, 0]
    totals = [0, 0, 0, 0]
    pred_len = 0
    target_len = 0
    for record in records:
        pred_tokens = eval_tokens(str(record.get("generated_question", "")))
        target_tokens = eval_tokens(str(record.get("target_question", "")))
        pred_len += len(pred_tokens)
        target_len += len(target_tokens)
        for n in range(1, 5):
            pred_ngrams = ngram_counts(pred_tokens, n)
            target_ngrams = ngram_counts(target_tokens, n)
            totals[n - 1] += sum(pred_ngrams.values())
            clipped[n - 1] += sum(min(count, target_ngrams[gram]) for gram, count in pred_ngrams.items())
    if pred_len == 0 or target_len == 0:
        return 0.0
    precisions = [(clipped[index] / totals[index]) if totals[index] else 1e-9 for index in range(4)]
    precisions = [max(value, 1e-9) for value in precisions]
    brevity_penalty = 1.0 if pred_len > target_len else math.exp(1.0 - (target_len / max(1, pred_len)))
    return brevity_penalty * math.exp(sum(math.log(value) for value in precisions) / 4.0)


def lcs_length(left: list[str], right: list[str]) -> int:
    if not left or not right:
        return 0
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def rouge_l_f1(prediction: str, target: str) -> float:
    pred_tokens = eval_tokens(prediction)
    target_tokens = eval_tokens(target)
    if not pred_tokens and not target_tokens:
        return 1.0
    if not pred_tokens or not target_tokens:
        return 0.0
    overlap = lcs_length(pred_tokens, target_tokens)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(target_tokens)
    return 2 * precision * recall / (precision + recall)


def meteor_exact(prediction: str, target: str) -> float:
    pred_tokens = eval_tokens(prediction)
    target_tokens = eval_tokens(target)
    if not pred_tokens or not target_tokens:
        return 0.0
    target_positions: dict[str, list[int]] = {}
    for index, token in enumerate(target_tokens):
        target_positions.setdefault(token, []).append(index)
    used_positions: set[int] = set()
    aligned_positions: list[int] = []
    for token in pred_tokens:
        for position in target_positions.get(token, []):
            if position not in used_positions:
                used_positions.add(position)
                aligned_positions.append(position)
                break
    matches = len(aligned_positions)
    if matches == 0:
        return 0.0
    precision = matches / len(pred_tokens)
    recall = matches / len(target_tokens)
    f_mean = (10 * precision * recall) / (recall + 9 * precision) if precision and recall else 0.0
    chunks = 1
    for previous, current in zip(aligned_positions, aligned_positions[1:]):
        if current != previous + 1:
            chunks += 1
    penalty = 0.5 * (chunks / matches) ** 3
    return f_mean * (1.0 - penalty)


def generation_metrics(record: dict[str, Any]) -> dict[str, Any]:
    generated = str(record.get("generated_question", "")).strip()
    target = str(record.get("target_question", "")).strip()
    existing = record.get("metrics") if isinstance(record.get("metrics"), dict) else {}
    metrics = {
        "bleu_4": sentence_bleu_4(generated, target),
        "rouge_l_f1": rouge_l_f1(generated, target),
        "meteor": meteor_exact(generated, target),
    }
    if isinstance(existing.get("bert_f1"), (int, float)):
        metrics["bert_f1"] = float(existing["bert_f1"])
    return metrics


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_generation_records(run_dir: Path, eval_jsonl: Path | None) -> tuple[list[dict[str, Any]], str]:
    candidates = []
    if eval_jsonl is not None:
        candidates.append(eval_jsonl)
    candidates.extend(
        [
            run_dir / "generation_eval_trained_after_sft.jsonl",
            run_dir / "generation_eval_after_sft.jsonl",
            run_dir / "generation_eval.jsonl",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return load_jsonl(candidate), str(candidate)

    summary_path = run_dir / "trainmcq_modal_run_summary.json"
    if summary_path.is_file():
        raw_summary = summary_path.read_text(encoding="utf-8").strip()
        if not raw_summary:
            return [], ""
        summary = json.loads(raw_summary)
        previews = summary.get("previews", [])
        rows = [
            {
                "id": f"preview_{index}",
                "difficulty": item.get("difficulty", ""),
                "target_question": item.get("target_question", ""),
                "generated_question": item.get("generated_question", ""),
            }
            for index, item in enumerate(previews)
            if item.get("target_question") and item.get("generated_question")
        ]
        if rows:
            return rows, str(summary_path) + "::previews"
    return [], ""


def maybe_compute_bert_score(
    records: list[dict[str, Any]],
    model_type: str,
    batch_size: int,
    device: str,
) -> dict[str, Any]:
    try:
        from bert_score import score as bert_score
    except Exception as exc:
        return {"status": "missing_package", "error": str(exc)}

    predictions = [str(record.get("generated_question", "")) for record in records]
    references = [str(record.get("target_question", "")) for record in records]
    try:
        _precision, _recall, f1 = bert_score(
            predictions,
            references,
            model_type=model_type,
            lang="en",
            verbose=False,
            batch_size=batch_size,
            device=device,
            rescale_with_baseline=False,
        )
    except Exception as exc:
        return {"status": "failed", "model_type": model_type, "error": str(exc)}
    f1_values = [float(value) for value in f1.tolist()]
    for record, value in zip(records, f1_values):
        record.setdefault("metrics", {})["bert_f1"] = value
    return {
        "status": "ok",
        "model_type": model_type,
        "device": device,
        "mean_bert_f1": sum(f1_values) / len(f1_values) if f1_values else 0.0,
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    for record in records:
        record_metrics = generation_metrics(record)
        record.setdefault("metrics", {}).update(record_metrics)
    summary: dict[str, Any] = {"count": len(records), "corpus_bleu_4": corpus_bleu_4(records)}
    for key in ("bleu_4", "rouge_l_f1", "meteor", "bert_f1"):
        values = [
            float(record["metrics"][key])
            for record in records
            if isinstance(record.get("metrics", {}).get(key), (int, float))
        ]
        if values:
            summary[f"mean_{key}"] = sum(values) / len(values)
    by_difficulty: dict[str, dict[str, Any]] = {}
    for difficulty in sorted({str(record.get("difficulty", "UNKNOWN")) for record in records}):
        subset = [record for record in records if str(record.get("difficulty", "UNKNOWN")) == difficulty]
        item: dict[str, Any] = {"count": len(subset)}
        for key in ("bleu_4", "rouge_l_f1", "meteor", "bert_f1"):
            values = [
                float(record["metrics"][key])
                for record in subset
                if isinstance(record.get("metrics", {}).get(key), (int, float))
            ]
            if values:
                item[f"mean_{key}"] = sum(values) / len(values)
        by_difficulty[difficulty] = item
    summary["by_difficulty"] = by_difficulty
    return summary


def load_loss_points(run_dir: Path) -> list[dict[str, Any]]:
    trainer_state_path = run_dir / "trainer_state.json"
    if not trainer_state_path.is_file():
        return []
    state = json.loads(trainer_state_path.read_text(encoding="utf-8"))
    points: list[dict[str, Any]] = []
    for item in state.get("log_history", []):
        point = {key: item[key] for key in ("step", "epoch", "loss", "eval_loss") if key in item}
        if "loss" in point or "eval_loss" in point:
            points.append(point)
    return points


def resolve_run_dir(run_dir: Path) -> Path:
    if (run_dir / "trainer_state.json").is_file() or (run_dir / "generation_eval_trained_after_sft.jsonl").is_file():
        return run_dir
    nested = run_dir / run_dir.name
    if (nested / "trainer_state.json").is_file() or (nested / "generation_eval_trained_after_sft.jsonl").is_file():
        return nested
    return run_dir


def scale(value: float, in_min: float, in_max: float, out_min: float, out_max: float) -> float:
    if in_max == in_min:
        return (out_min + out_max) / 2
    return out_min + ((value - in_min) / (in_max - in_min)) * (out_max - out_min)


def save_loss_svg(points: list[dict[str, Any]], output_path: Path) -> bool:
    train_points = [(float(item["step"]), float(item["loss"])) for item in points if "step" in item and "loss" in item]
    eval_points = [
        (float(item["step"]), float(item["eval_loss"])) for item in points if "step" in item and "eval_loss" in item
    ]
    all_points = train_points + eval_points
    if not all_points:
        return False
    width = 980
    height = 540
    left = 72
    right = 24
    top = 36
    bottom = 64
    x_values = [point[0] for point in all_points]
    y_values = [point[1] for point in all_points]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    y_pad = max((y_max - y_min) * 0.08, 0.02)
    y_min -= y_pad
    y_max += y_pad

    def point_string(series: list[tuple[float, float]]) -> str:
        return " ".join(
            f"{scale(x, x_min, x_max, left, width - right):.2f},{scale(y, y_min, y_max, height - bottom, top):.2f}"
            for x, y in series
        )

    grid_lines = []
    labels = []
    for index in range(6):
        y_value = y_min + (y_max - y_min) * index / 5
        y = scale(y_value, y_min, y_max, height - bottom, top)
        grid_lines.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#e5e7eb"/>')
        labels.append(
            f'<text x="{left-10}" y="{y+4:.2f}" text-anchor="end" font-size="12" fill="#374151">{y_value:.3f}</text>'
        )
    for index in range(6):
        x_value = x_min + (x_max - x_min) * index / 5
        x = scale(x_value, x_min, x_max, left, width - right)
        grid_lines.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{height-bottom}" stroke="#f3f4f6"/>')
        labels.append(
            f'<text x="{x:.2f}" y="{height-bottom+24}" text-anchor="middle" font-size="12" fill="#374151">{x_value:.0f}</text>'
        )

    train_polyline = (
        f'<polyline points="{point_string(train_points)}" fill="none" stroke="#2563eb" stroke-width="2.4"/>'
        if train_points
        else ""
    )
    eval_polyline = (
        f'<polyline points="{point_string(eval_points)}" fill="none" stroke="#dc2626" stroke-width="2.4"/>'
        if eval_points
        else ""
    )
    eval_markers = "\n".join(
        f'<circle cx="{scale(x, x_min, x_max, left, width-right):.2f}" '
        f'cy="{scale(y, y_min, y_max, height-bottom, top):.2f}" r="4" fill="#dc2626"/>'
        for x, y in eval_points
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="white"/>
  <text x="{left}" y="24" font-size="20" font-weight="700" fill="#111827">Question Generation SFT Loss</text>
  {''.join(grid_lines)}
  <line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#111827"/>
  <line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#111827"/>
  {''.join(labels)}
  {train_polyline}
  {eval_polyline}
  {eval_markers}
  <rect x="{width-220}" y="38" width="178" height="58" rx="6" fill="#ffffff" stroke="#d1d5db"/>
  <line x1="{width-202}" y1="58" x2="{width-166}" y2="58" stroke="#2563eb" stroke-width="3"/>
  <text x="{width-154}" y="63" font-size="13" fill="#111827">train loss</text>
  <line x1="{width-202}" y1="82" x2="{width-166}" y2="82" stroke="#dc2626" stroke-width="3"/>
  <text x="{width-154}" y="87" font-size="13" fill="#111827">eval loss</text>
  <text x="{width/2}" y="{height-18}" text-anchor="middle" font-size="14" fill="#111827">Training step</text>
  <text x="20" y="{height/2}" text-anchor="middle" font-size="14" fill="#111827" transform="rotate(-90 20 {height/2})">Loss</text>
</svg>
"""
    output_path.write_text(svg, encoding="utf-8")
    return True


def write_metric_csv(records: list[dict[str, Any]], output_path: Path) -> None:
    fields = [
        "model_variant",
        "id",
        "source",
        "difficulty",
        "structural_difficulty",
        "difficulty_control",
        "question_type",
        "target_relation",
        "target_question",
        "generated_question",
        "bleu_4",
        "rouge_l_f1",
        "meteor",
        "bert_f1",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            metrics = record.get("metrics", {})
            writer.writerow(
                {
                    "model_variant": record.get("model_variant", ""),
                    "id": record.get("id", ""),
                    "source": record.get("source", ""),
                    "difficulty": record.get("difficulty", ""),
                    "structural_difficulty": record.get("structural_difficulty", ""),
                    "difficulty_control": record.get("difficulty_control", ""),
                    "question_type": record.get("question_type", ""),
                    "target_relation": record.get("target_relation", ""),
                    "target_question": record.get("target_question", ""),
                    "generated_question": record.get("generated_question", ""),
                    "bleu_4": metrics.get("bleu_4", ""),
                    "rouge_l_f1": metrics.get("rouge_l_f1", ""),
                    "meteor": metrics.get("meteor", ""),
                    "bert_f1": metrics.get("bert_f1", ""),
                }
            )


def print_summary(summary: dict[str, Any], source_path: str, loss_svg_path: Path | None) -> None:
    print("Generation eval source:", source_path or "not found")
    if loss_svg_path is not None:
        print("Loss chart:", loss_svg_path)
    print("Count:", summary.get("count", 0))
    for key, label in [
        ("corpus_bleu_4", "BLEU-4 corpus"),
        ("mean_bleu_4", "BLEU-4 mean"),
        ("mean_rouge_l_f1", "ROUGE-L"),
        ("mean_meteor", "METEOR"),
        ("mean_bert_f1", "BERT-F1"),
    ]:
        if key in summary:
            print(f"{label}: {summary[key]:.4f}")
    if summary.get("by_difficulty"):
        print("By difficulty:")
        for difficulty, values in summary["by_difficulty"].items():
            metric_text = ", ".join(
                f"{key.replace('mean_', '')}={value:.4f}"
                for key, value in values.items()
                if key.startswith("mean_") and isinstance(value, (int, float))
            )
            print(f"  {difficulty}: n={values.get('count', 0)} {metric_text}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, help="Modal output directory containing trainer_state.json.")
    parser.add_argument("--eval-jsonl", default="", help="Optional generation_eval_trained_after_sft.jsonl path.")
    parser.add_argument("--output-dir", default="", help="Directory for report files. Defaults to run-dir.")
    parser.add_argument("--compute-bert-score", action="store_true", help="Compute BERT-F1 locally if missing.")
    parser.add_argument("--bert-score-model-type", default="microsoft/deberta-large-mnli")
    parser.add_argument("--bert-score-batch-size", type=int, default=8)
    parser.add_argument("--bert-score-device", default="cpu")
    args = parser.parse_args()

    run_dir = resolve_run_dir(Path(args.run_dir))
    output_dir = Path(args.output_dir) if args.output_dir else run_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_jsonl = Path(args.eval_jsonl) if args.eval_jsonl else None
    if eval_jsonl is None:
        comparison_paths = [
            ("base_before_sft", run_dir / "generation_eval_base_before_sft.jsonl"),
            ("trained_after_sft", run_dir / "generation_eval_trained_after_sft.jsonl"),
        ]
        comparison_rows = [
            (label, path, load_jsonl(path))
            for label, path in comparison_paths
            if path.is_file()
        ]
        if len(comparison_rows) >= 2:
            comparison_summary: dict[str, Any] = {}
            for label, path, records in comparison_rows:
                if args.compute_bert_score and records:
                    bert_info = maybe_compute_bert_score(
                        records,
                        model_type=args.bert_score_model_type,
                        batch_size=args.bert_score_batch_size,
                        device=args.bert_score_device,
                    )
                else:
                    bert_info = {"status": "not_requested"}
                summary = summarize(records) if records else {"count": 0}
                summary["bert_score_compute"] = bert_info
                comparison_summary[label] = {
                    "records_path": str(path),
                    "summary": summary,
                }
                if records:
                    write_metric_csv(
                        records,
                        output_dir / f"question_generation_metric_report_{label}.csv",
                    )

            metrics_json_path = output_dir / "generation_eval_summary.json"
            metrics_json_path.write_text(
                json.dumps(comparison_summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            (output_dir / "question_generation_metric_report.json").write_text(
                json.dumps(comparison_summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            loss_points = load_loss_points(run_dir)
            loss_history_path = output_dir / "loss_history_for_report.json"
            loss_history_path.write_text(json.dumps(loss_points, indent=2, ensure_ascii=False), encoding="utf-8")
            loss_svg_path = output_dir / "loss_curve.svg"
            has_loss_chart = save_loss_svg(loss_points, loss_svg_path)

            for label, path, _records in comparison_rows:
                print()
                print(label)
                print_summary(
                    comparison_summary[label]["summary"],
                    str(path),
                    loss_svg_path if has_loss_chart else None,
                )
            print("Comparison JSON:", metrics_json_path)
            return

    records, source_path = load_generation_records(run_dir, eval_jsonl)
    if args.compute_bert_score and records:
        bert_info = maybe_compute_bert_score(
            records,
            model_type=args.bert_score_model_type,
            batch_size=args.bert_score_batch_size,
            device=args.bert_score_device,
        )
    else:
        bert_info = {"status": "not_requested"}

    summary = summarize(records) if records else {"count": 0}
    summary["bert_score_compute"] = bert_info

    metrics_json_path = output_dir / "question_generation_metric_report.json"
    metrics_csv_path = output_dir / "question_generation_metric_report.csv"
    metrics_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if records:
        write_metric_csv(records, metrics_csv_path)

    loss_points = load_loss_points(run_dir)
    loss_history_path = output_dir / "loss_history_for_report.json"
    loss_history_path.write_text(json.dumps(loss_points, indent=2, ensure_ascii=False), encoding="utf-8")
    loss_svg_path = output_dir / "loss_curve.svg"
    has_loss_chart = save_loss_svg(loss_points, loss_svg_path)

    print_summary(summary, source_path, loss_svg_path if has_loss_chart else None)
    print("Metrics JSON:", metrics_json_path)
    if records:
        print("Metrics CSV:", metrics_csv_path)


if __name__ == "__main__":
    main()
