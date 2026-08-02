from __future__ import annotations

import argparse
import json
from pathlib import Path

from trainmcq_pipeline.trial_dataset import (
    build_trial_question_set,
    write_trial_question_set,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build answer-grounded SQuAD/HotpotQA seed contexts before graph extraction. "
            "HotpotQA keeps every supporting document."
        )
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--squad-questions", type=int, default=1000)
    parser.add_argument("--hotpotqa-questions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--squad-split", default="train")
    parser.add_argument("--hotpotqa-split", default="train")
    parser.add_argument("--squad-dataset-path", default="data/squad_hf")
    parser.add_argument("--hotpotqa-dataset-path", default="data/hotpotqa_hf")
    parser.add_argument("--hotpotqa-dataset-name", default="hotpotqa/hotpot_qa")
    parser.add_argument("--hotpotqa-config-name", default="distractor")
    parser.add_argument(
        "--exclude-questions-jsonl",
        type=Path,
        action="append",
        default=[],
        help=(
            "Question metadata JSONL whose QA IDs must not appear in the new seed. "
            "Repeat this option to build a held-out evaluation set."
        ),
    )
    parser.add_argument("--squad-min-chars", type=int, default=300)
    parser.add_argument("--squad-max-chars", type=int, default=1200)
    parser.add_argument("--hotpotqa-min-chars", type=int, default=120)
    parser.add_argument("--hotpotqa-max-chars", type=int, default=2500)
    parser.add_argument(
        "--balance-by-difficulty",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--allow-difficulty-backfill",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--strict-sft-inputs",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--require-answer-groundable",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Keep only QA rows with a question-independent answer/evidence "
            "dependency edge in the closed relation registry."
        ),
    )
    parser.add_argument(
        "--max-preflight-relation-share",
        type=float,
        default=0.25,
        help=(
            "Maximum share for one preflight relation within each source; "
            "set 0 to disable relation balancing."
        ),
    )
    parser.add_argument(
        "--hotpotqa-max-preflight-relation-share",
        type=float,
        default=0.0,
        help=(
            "HotpotQA-specific relation cap. The default disables a per-source "
            "cap because strict non-instance HotpotQA rows are scarce."
        ),
    )
    parser.add_argument(
        "--strict-window-sentences",
        type=int,
        default=1,
        help="SQuAD context window radius. HotpotQA always retains all supporting documents.",
    )
    parser.add_argument("--strict-min-question-overlap", type=float, default=0.20)
    return parser.parse_args()


def load_excluded_question_ids(paths: list[Path]) -> set[str]:
    excluded_ids: set[str] = set()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Exclusion JSONL not found: {path}")
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {path} at line {line_number}: {exc}"
                    ) from exc
                qa_id = str(row.get("id") or "").strip()
                if qa_id:
                    excluded_ids.add(qa_id)
    return excluded_ids


def main() -> int:
    args = parse_args()
    if args.squad_questions < 0 or args.hotpotqa_questions < 0:
        raise ValueError("Question counts must be non-negative.")
    if args.squad_questions + args.hotpotqa_questions <= 0:
        raise ValueError("At least one source question count must be positive.")
    if not 0.0 <= args.max_preflight_relation_share <= 1.0:
        raise ValueError("--max-preflight-relation-share must be between 0 and 1.")
    if not 0.0 <= args.hotpotqa_max_preflight_relation_share <= 1.0:
        raise ValueError(
            "--hotpotqa-max-preflight-relation-share must be between 0 and 1."
        )
    excluded_question_ids = load_excluded_question_ids(
        args.exclude_questions_jsonl
    )

    bundle = build_trial_question_set(
        squad_questions=args.squad_questions,
        hotpotqa_questions=args.hotpotqa_questions,
        seed=args.seed,
        squad_split=args.squad_split,
        hotpotqa_split=args.hotpotqa_split,
        squad_dataset_path=args.squad_dataset_path,
        hotpotqa_dataset_path=args.hotpotqa_dataset_path,
        hotpotqa_dataset_name=args.hotpotqa_dataset_name,
        hotpotqa_config_name=args.hotpotqa_config_name,
        squad_min_chars=args.squad_min_chars,
        squad_max_chars=args.squad_max_chars,
        hotpotqa_min_chars=args.hotpotqa_min_chars,
        hotpotqa_max_chars=args.hotpotqa_max_chars,
        hotpotqa_context_mode="supporting",
        require_hotpotqa_answer_in_context=True,
        include_hotpotqa_yes_no=False,
        balance_by_difficulty=args.balance_by_difficulty,
        allow_difficulty_backfill=args.allow_difficulty_backfill,
        strict_sft_inputs=args.strict_sft_inputs,
        require_answer_groundable=args.require_answer_groundable,
        max_preflight_relation_share=args.max_preflight_relation_share,
        hotpotqa_max_preflight_relation_share=(
            args.hotpotqa_max_preflight_relation_share
        ),
        strict_window_sentences=args.strict_window_sentences,
        strict_min_question_overlap=args.strict_min_question_overlap,
        excluded_question_ids=excluded_question_ids,
    )
    bundle["summary"]["excluded_question_id_count"] = len(
        excluded_question_ids
    )
    bundle["summary"]["exclusion_files"] = [
        str(path) for path in args.exclude_questions_jsonl
    ]
    paths = write_trial_question_set(bundle, args.output_dir)
    print(json.dumps(bundle["summary"], indent=2, ensure_ascii=False))
    print(json.dumps(paths, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
