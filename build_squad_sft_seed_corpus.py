from __future__ import annotations

import argparse
import json
from pathlib import Path
import random


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a SQuAD-only gold-QA seed corpus for graph-grounded question SFT."
    )
    parser.add_argument("--n-questions", type=int, default=1000)
    parser.add_argument("--split", default="train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=300)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--dataset-path", default="data/squad_hf")
    parser.add_argument("--output-dir", type=Path, default=Path("data/squad_sft_seed"))
    parser.add_argument(
        "--selection-mode",
        choices=("context_dense", "question_random"),
        default="context_dense",
        help=(
            "context_dense selects SQuAD paragraphs first and keeps multiple QA rows per "
            "paragraph, which is much faster for graph extraction. question_random keeps "
            "the historical QA-level random sampling."
        ),
    )
    parser.add_argument(
        "--target-contexts",
        type=int,
        default=None,
        help="Preferred number of SQuAD paragraphs for context_dense mode.",
    )
    parser.add_argument(
        "--min-qas-per-context",
        type=int,
        default=4,
        help="Minimum eligible QA rows required for a paragraph in context_dense mode.",
    )
    parser.add_argument(
        "--max-qas-per-context",
        type=int,
        default=10,
        help="Maximum QA rows kept from one paragraph in context_dense mode.",
    )
    parser.add_argument(
        "--strict-window-sentences",
        type=int,
        default=1,
        help="Sentence window around the answer sentence. 1 keeps nearby anchor context while staying focused.",
    )
    parser.add_argument(
        "--strict-min-question-overlap",
        type=float,
        default=0.20,
        help="Minimum content-token overlap between the gold question and cropped context.",
    )
    parser.add_argument(
        "--no-strict-sft-inputs",
        action="store_true",
        help="Keep full SQuAD contexts instead of answer-centered strict SFT windows.",
    )
    return parser.parse_args()


def build_context_dense_squad_bundle(args: argparse.Namespace) -> dict:
    from trainmcq_pipeline.qa_graph_alignment import group_squad_rows, normalize_space
    from trainmcq_pipeline.trial_dataset import (
        _find_answer_start,
        _load_split,
        answer_sentence_window,
        infer_squad_sampling_difficulty,
        strict_sft_input_quality,
    )

    dataset = _load_split("rajpurkar/squad", args.split, dataset_path=args.dataset_path)
    groups: dict[str, dict] = {}
    rejected = {}
    for index, raw in enumerate(dataset):
        context = normalize_space(raw.get("context", ""))
        question = normalize_space(raw.get("question", ""))
        answers = raw.get("answers", {}) or {}
        texts = answers.get("text") or []
        answer = normalize_space(texts[0] if texts else "")
        answer_start = _find_answer_start(context, answer)
        if not (
            args.min_chars <= len(context) <= args.max_chars
            and question
            and answer
            and answer_start is not None
        ):
            rejected["basic_filter"] = rejected.get("basic_filter", 0) + 1
            continue

        item = dict(raw)
        item.update({
            "context": context,
            "question": question,
            "answer": answer,
            "answer_start": answer_start,
            "answers": {"text": [answer], "answer_start": [answer_start]},
            "source": "squad",
            "squad_index": index,
            "sampling_difficulty": infer_squad_sampling_difficulty({
                **dict(raw),
                "context": context,
                "question": question,
                "answer": answer,
            }),
            "sampling_difficulty_source": "squad_pre_alignment_heuristic",
            "source_context": context,
            "source_answer_start": answer_start,
            "source_context_length": len(context),
        })

        if not args.no_strict_sft_inputs:
            window = answer_sentence_window(
                context,
                answer,
                answer_start,
                window_sentences=args.strict_window_sentences,
            )
            if not window:
                rejected["answer_window_missing"] = rejected.get("answer_window_missing", 0) + 1
                continue
            quality_row = dict(item)
            quality_row["context"] = window["context"]
            quality_row["answer_start"] = window["answer_start"]
            quality = strict_sft_input_quality(
                quality_row,
                min_question_overlap=args.strict_min_question_overlap,
            )
            item.update({
                "strict_sft_input": True,
                "strict_context_window_mode": "answer_sentence_window_filter_only",
                "strict_context_window_sentence_count": window["window_sentence_count"],
                "strict_input_quality_score": quality["question_context_overlap"],
                "strict_input_rejection_reasons": quality["reasons"],
            })
            if not quality["valid"]:
                for reason in quality["reasons"]:
                    rejected[reason] = rejected.get(reason, 0) + 1
                continue

        group = groups.setdefault(
            context,
            {
                "context": context,
                "title": normalize_space(raw.get("title", "")),
                "rows": [],
            },
        )
        group["rows"].append(item)

    min_qas = max(1, int(args.min_qas_per_context))
    max_qas = max(1, int(args.max_qas_per_context))
    rng = random.Random(args.seed)
    candidates = []
    for group in groups.values():
        rows = list(group["rows"])
        if len(rows) < min_qas:
            continue
        rng.shuffle(rows)
        candidates.append({**group, "rows": rows})
    candidates.sort(
        key=lambda group: (
            -min(len(group["rows"]), max_qas),
            group["title"].casefold(),
            group["context"][:80].casefold(),
        )
    )

    selected_groups = []
    capacity = 0
    target_contexts = int(args.target_contexts or 0)
    for group in candidates:
        selected_groups.append(group)
        capacity += min(len(group["rows"]), max_qas)
        if target_contexts and len(selected_groups) >= target_contexts:
            break
        if not target_contexts and capacity >= args.n_questions:
            break
    if capacity < args.n_questions:
        raise ValueError(
            "Context-dense SQuAD selection cannot satisfy "
            f"{args.n_questions} questions with capacity {capacity}. "
            "Increase --target-contexts/--max-qas-per-context or lower --min-qas-per-context."
        )

    selected_rows = []
    group_positions = {id(group): 0 for group in selected_groups}
    while len(selected_rows) < args.n_questions:
        progressed = False
        for group in selected_groups:
            position = group_positions[id(group)]
            if position >= min(len(group["rows"]), max_qas):
                continue
            selected_rows.append(group["rows"][position])
            group_positions[id(group)] = position + 1
            progressed = True
            if len(selected_rows) >= args.n_questions:
                break
        if not progressed:
            break
    if len(selected_rows) != args.n_questions:
        raise RuntimeError(f"Selected {len(selected_rows)} rows; expected {args.n_questions}.")

    contexts = group_squad_rows(selected_rows, source="squad")
    for text_id, context in enumerate(contexts):
        context["text_id"] = text_id
        context["qa_count"] = len(context.get("qas", []))

    difficulty_counts = {}
    for row in selected_rows:
        label = row.get("sampling_difficulty", "UNKNOWN")
        difficulty_counts[label] = difficulty_counts.get(label, 0) + 1

    summary = {
        "question_count": len(selected_rows),
        "context_count": len(contexts),
        "source_question_counts": {"squad": len(selected_rows), "hotpotqa": 0},
        "source_sampling_difficulty_counts": {"squad": difficulty_counts, "hotpotqa": {}},
        "sampling_difficulty_counts": difficulty_counts,
        "selection_mode": "context_dense",
        "target_contexts": target_contexts or len(contexts),
        "min_qas_per_context": min_qas,
        "max_qas_per_context": max_qas,
        "avg_qas_per_context": round(len(selected_rows) / max(len(contexts), 1), 4),
        "strict_sft_inputs": not args.no_strict_sft_inputs,
        "strict_context_used_for_filtering_only": not args.no_strict_sft_inputs,
        "strict_window_sentences": args.strict_window_sentences,
        "strict_min_question_overlap": args.strict_min_question_overlap,
        "source_context_counts": {"squad": len(contexts), "hotpotqa": 0},
        "seed": args.seed,
        "squad_split": args.split,
        "dataset_policy": "squad_only_context_dense",
        "difficulty_control": "disabled_downstream",
        "rejected_counts": rejected,
        "eligible_context_count_before_selection": len(candidates),
        "eligible_context_capacity_before_selection": sum(min(len(group["rows"]), max_qas) for group in candidates),
    }
    return {"questions": selected_rows, "contexts": contexts, "summary": summary}


def main() -> None:
    args = parse_args()
    if args.n_questions <= 0:
        raise ValueError("--n-questions must be positive.")

    from trainmcq_pipeline.trial_dataset import build_trial_question_set, write_trial_question_set

    if args.selection_mode == "context_dense":
        bundle = build_context_dense_squad_bundle(args)
    else:
        bundle = build_trial_question_set(
            squad_questions=args.n_questions,
            hotpotqa_questions=0,
            seed=args.seed,
            squad_split=args.split,
            squad_dataset_path=args.dataset_path,
            squad_min_chars=args.min_chars,
            squad_max_chars=args.max_chars,
            balance_by_difficulty=False,
            strict_sft_inputs=not args.no_strict_sft_inputs,
            strict_window_sentences=args.strict_window_sentences,
            strict_min_question_overlap=args.strict_min_question_overlap,
        )
    info = write_trial_question_set(bundle, args.output_dir)
    info["dataset_policy"] = bundle["summary"].get("dataset_policy", "squad_only")
    info["difficulty_control"] = "disabled_downstream"
    summary_path = Path(info["summary_json_path"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.update({
        "dataset_policy": info["dataset_policy"],
        "difficulty_control": info["difficulty_control"],
    })
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(info, indent=2, ensure_ascii=False))
    print()
    print("Next alignment/export command:")
    print(
        "python run_question_alignment_smoke.py "
        f"--sample-source trial --contexts-jsonl {info['contexts_jsonl_path']} "
        "--disable-difficulty-control --output-dir local_run_outputs/squad_graph_sft"
    )


if __name__ == "__main__":
    main()
