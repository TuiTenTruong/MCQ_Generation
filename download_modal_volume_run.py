from __future__ import annotations

import argparse
import time
from pathlib import Path, PurePosixPath

import modal
from modal.volume import FileEntryType


DEFAULT_VOLUME_NAME = "trainmcq-qwen-sft-runs"


def list_entries_with_retry(
    volume: modal.Volume,
    remote_root: str,
    *,
    retries: int,
    retry_delay: float,
):
    for attempt in range(1, retries + 1):
        try:
            return volume.listdir(remote_root, recursive=True)
        except Exception as error:
            if attempt >= retries:
                raise
            print(f"list failed for {remote_root} ({attempt}/{retries}): {error}; retrying...")
            time.sleep(retry_delay)
    return []


def write_remote_file(
    volume: modal.Volume,
    remote_path: str,
    local_path: Path,
    *,
    force: bool,
    retries: int,
    retry_delay: float,
) -> None:
    if local_path.exists() and not force:
        raise FileExistsError(f"{local_path} already exists; pass --force to overwrite it.")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = local_path.with_name(local_path.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            with temp_path.open("wb") as handle:
                for chunk in volume.read_file(remote_path):
                    handle.write(chunk)
            temp_path.replace(local_path)
            return
        except Exception as error:
            if attempt >= retries:
                raise
            print(f"download failed for {remote_path} ({attempt}/{retries}): {error}; retrying...")
            time.sleep(retry_delay)


def download_run(
    volume_name: str,
    remote_path: str,
    local_dir: Path,
    *,
    force: bool,
    skip_existing: bool,
    retries: int,
    retry_delay: float,
) -> None:
    remote_root = remote_path.strip().strip("/")
    if not remote_root:
        raise ValueError("--remote-path must point to a run directory inside the Modal Volume.")

    volume = modal.Volume.from_name(volume_name, create_if_missing=False)
    entries = list_entries_with_retry(volume, remote_root, retries=retries, retry_delay=retry_delay)
    files = [entry for entry in entries if entry.type == FileEntryType.FILE]
    if not files:
        raise FileNotFoundError(f"No files found at Modal Volume path {volume_name}/{remote_root}")

    downloaded = 0
    skipped = 0
    for entry in files:
        relative_posix = PurePosixPath(entry.path).relative_to(PurePosixPath(remote_root))
        if str(relative_posix) in {"", "."}:
            continue
        relative = Path(*relative_posix.parts)
        destination = local_dir / relative
        if skip_existing and destination.is_file() and destination.stat().st_size == int(entry.size):
            skipped += 1
            print(f"skipped existing {destination}")
            continue
        write_remote_file(
            volume,
            entry.path,
            destination,
            force=force,
            retries=retries,
            retry_delay=retry_delay,
        )
        downloaded += 1
        print(f"downloaded {entry.path} -> {destination}")

    print(f"Downloaded {downloaded} files from Modal Volume {volume_name}/{remote_root}; skipped {skipped}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a TrainMCQ SFT run directory from a Modal Volume.")
    parser.add_argument("--remote-path", required=True, help="Run directory inside the Modal Volume.")
    parser.add_argument("--local-dir", required=True, help="Local destination directory.")
    parser.add_argument("--volume-name", default=DEFAULT_VOLUME_NAME)
    parser.add_argument("--force", action="store_true", help="Overwrite local files if they already exist.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip local files whose size matches Modal.")
    parser.add_argument("--retries", type=int, default=8)
    parser.add_argument("--retry-delay", type=float, default=10.0)
    args = parser.parse_args()

    download_run(
        volume_name=args.volume_name,
        remote_path=args.remote_path,
        local_dir=Path(args.local_dir),
        force=bool(args.force),
        skip_existing=bool(args.skip_existing),
        retries=max(1, int(args.retries)),
        retry_delay=max(0.0, float(args.retry_delay)),
    )


if __name__ == "__main__":
    main()
