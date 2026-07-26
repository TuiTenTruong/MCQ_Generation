from __future__ import annotations

import argparse

from trainmcq_pipeline.trial_dataset import build_trial_question_set, write_trial_question_set


DIFFICULTY_LABELS = ("EASY", "MEDIUM", "HARD")


def parse_difficulty_targets(value: str) -> dict[str, int]:
    aliases = {
        "EASY": "EASY",
        "DE": "EASY",
        "MEDIUM": "MEDIUM",
        "TRUNG_BINH": "MEDIUM",
        "TB": "MEDIUM",
        "HARD": "HARD",
        "KHO": "HARD",
    }
    output = {}
    for raw_part in str(value or "").split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "=" in part:
            label, count = part.split("=", 1)
        elif ":" in part:
            label, count = part.split(":", 1)
        else:
            raise argparse.ArgumentTypeError("difficulty targets must look like easy=10,medium=10,hard=10")
        key = aliases.get(label.strip().replace("-", "_").replace(" ", "_").upper())
        if key is None:
            raise argparse.ArgumentTypeError(f"unknown difficulty label: {label}")
        number = int(count)
        if number < 0:
            raise argparse.ArgumentTypeError("difficulty target counts must be non-negative")
        output[key] = output.get(key, 0) + number
    if not output:
        raise argparse.ArgumentTypeError("difficulty targets cannot be empty")
    return {label: int(output.get(label, 0)) for label in DIFFICULTY_LABELS}


def _validate_targets(name: str, targets: dict[str, int] | None, expected_total: int) -> None:
    if targets is None:
        return
    total = sum(int(value) for value in targets.values())
    if total != int(expected_total):
        raise ValueError(f"{name} difficulty targets sum to {total}, expected {expected_total}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the 10k balanced SQuAD + HotpotQA QA candidate set for Qwen question-generation SFT."
    )
    parser.add_argument("--squad-questions", type=int, default=5000)
    parser.add_argument("--hotpotqa-questions", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--squad-split", default="train")
    parser.add_argument("--hotpotqa-split", default="train")
    parser.add_argument("--squad-path", default="data/squad_hf")
    parser.add_argument("--hotpotqa-path", default="data/hotpotqa_hf")
    parser.add_argument("--hotpotqa-name", default="hotpotqa/hotpot_qa")
    parser.add_argument("--hotpotqa-config", default="distractor")
    parser.add_argument("--squad-min-chars", type=int, default=300)
    parser.add_argument("--squad-max-chars", type=int, default=1600)
    parser.add_argument("--hotpotqa-min-chars", type=int, default=120)
    parser.add_argument("--hotpotqa-max-chars", type=int, default=3000)
    parser.add_argument("--hotpotqa-context-mode", choices=("supporting", "full"), default="supporting")
    parser.add_argument("--allow-missing-hotpotqa-answer-span", action="store_true")
    parser.add_argument("--include-hotpotqa-yes-no", action="store_true")
    parser.add_argument(
        "--allow-difficulty-backfill",
        action="store_true",
        help="Fill a short difficulty bucket from surplus rows. Leave off for strict balance.",
    )
    parser.add_argument(
        "--squad-difficulty-targets",
        type=parse_difficulty_targets,
        default=None,
        help="Custom SQuAD targets, e.g. easy=11667,medium=13749,hard=9584.",
    )
    parser.add_argument(
        "--hotpotqa-difficulty-targets",
        type=parse_difficulty_targets,
        default=None,
        help="Custom HotpotQA targets, e.g. easy=5000,medium=2918,hard=7082.",
    )
    parser.add_argument(
        "--strict-sft-inputs",
        action="store_true",
        help="Crop each QA to an answer-sentence window and prefilter noisy SFT inputs.",
    )
    parser.add_argument("--strict-window-sentences", type=int, default=0)
    parser.add_argument("--strict-min-question-overlap", type=float, default=0.20)
    parser.add_argument("--output-dir", default="data/train_qwen_squad5k_hotpotqa5k_balanced")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _validate_targets("SQuAD", args.squad_difficulty_targets, args.squad_questions)
    _validate_targets("HotpotQA", args.hotpotqa_difficulty_targets, args.hotpotqa_questions)
    bundle = build_trial_question_set(
        squad_questions=args.squad_questions,
        hotpotqa_questions=args.hotpotqa_questions,
        seed=args.seed,
        squad_split=args.squad_split,
        hotpotqa_split=args.hotpotqa_split,
        squad_dataset_path=args.squad_path,
        hotpotqa_dataset_path=args.hotpotqa_path,
        hotpotqa_dataset_name=args.hotpotqa_name,
        hotpotqa_config_name=args.hotpotqa_config,
        squad_min_chars=args.squad_min_chars,
        squad_max_chars=args.squad_max_chars,
        hotpotqa_min_chars=args.hotpotqa_min_chars,
        hotpotqa_max_chars=args.hotpotqa_max_chars,
        hotpotqa_context_mode=args.hotpotqa_context_mode,
        require_hotpotqa_answer_in_context=not args.allow_missing_hotpotqa_answer_span,
        include_hotpotqa_yes_no=args.include_hotpotqa_yes_no,
        balance_by_difficulty=True,
        allow_difficulty_backfill=args.allow_difficulty_backfill,
        squad_difficulty_targets=args.squad_difficulty_targets,
        hotpotqa_difficulty_targets=args.hotpotqa_difficulty_targets,
        strict_sft_inputs=args.strict_sft_inputs,
        strict_window_sentences=args.strict_window_sentences,
        strict_min_question_overlap=args.strict_min_question_overlap,
    )
    info = write_trial_question_set(bundle, args.output_dir)
    print("Training question-set artifacts:")
    for key, value in info.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
