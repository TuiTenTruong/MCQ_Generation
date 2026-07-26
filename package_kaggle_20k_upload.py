from __future__ import annotations

import argparse
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ZIP = Path("data/kaggle_20k_newdata_upload.zip")
ROOT_FILES = (
    "RUN_20K_KAGGLE.txt",
    "build_kaggle_20k_seed_fast.py",
    "filter_question_sft_quality.py",
    "kaggle_run_200_test.py",
    "kaggle_run_2k_test.py",
    "kaggle_run_20k_shard.py",
    "merge_question_alignment_shards.py",
    "prepare_kaggle_qa_shards.py",
    "run_question_alignment_smoke.py",
)
DATA_DIRS = (
    Path("data/train_qwen_squad10k_hotpotqa10k_balanced_strict_20k_quality_final2"),
    Path("data/kaggle_qa_20k_5x4k_quality_final2"),
)
SKIP_PARTS = {"__pycache__", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


def iter_files(include_shard_zips: bool):
    for name in ROOT_FILES:
        path = ROOT / name
        if path.is_file():
            yield path

    pipeline_dir = ROOT / "trainmcq_pipeline"
    for path in sorted(pipeline_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if any(part in SKIP_PARTS for part in rel.parts):
            continue
        if path.suffix in SKIP_SUFFIXES:
            continue
        yield path

    for data_dir in DATA_DIRS:
        base = ROOT / data_dir
        if not base.is_dir():
            raise FileNotFoundError(f"Required data directory not found: {base}")
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT)
            if any(part in SKIP_PARTS for part in rel.parts):
                continue
            if path.suffix in SKIP_SUFFIXES:
                continue
            if "packages" in rel.parts and path.suffix == ".zip" and not include_shard_zips:
                continue
            yield path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package the 20k TrainMCQ Kaggle data/code upload with POSIX zip names."
    )
    parser.add_argument("--output-zip", type=Path, default=DEFAULT_OUTPUT_ZIP)
    parser.add_argument("--include-shard-zips", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_zip = args.output_zip
    if not output_zip.is_absolute():
        output_zip = ROOT / output_zip
    if output_zip.exists():
        raise FileExistsError(f"Output zip already exists: {output_zip}")
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in iter_files(include_shard_zips=args.include_shard_zips):
            arcname = path.relative_to(ROOT).as_posix()
            if "\\" in arcname:
                raise ValueError(f"Backslash in zip name: {arcname}")
            archive.write(path, arcname=arcname)
            count += 1
    print(f"Wrote {output_zip} with {count} files")


if __name__ == "__main__":
    main()
