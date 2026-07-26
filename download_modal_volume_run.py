from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath

import modal


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download one run folder from a Modal Volume.")
    parser.add_argument("--volume", default="trainmcq-qwen-sft-runs")
    parser.add_argument("--remote-path", required=True)
    parser.add_argument("--local-dir", required=True, type=Path)
    parser.add_argument("--env", default="")
    parser.add_argument("--force", action="store_true", help="Overwrite existing local files.")
    return parser.parse_args()


def entry_is_file(entry) -> bool:
    type_name = getattr(getattr(entry, "type", None), "name", "")
    if type_name:
        return type_name.upper() == "FILE"
    return "FILE" in str(getattr(entry, "type", "")).upper()


def relative_entry_path(remote_root: str, entry_path: str) -> Path:
    root = PurePosixPath(remote_root.strip("/"))
    path = PurePosixPath(entry_path.strip("/"))
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = PurePosixPath(path.name)
    return Path(*rel.parts)


def main() -> None:
    args = parse_args()
    remote_root = args.remote_path.strip("/") or "/"
    args.local_dir.mkdir(parents=True, exist_ok=True)

    kwargs = {}
    if args.env:
        kwargs["environment_name"] = args.env
    volume = modal.Volume.from_name(args.volume, **kwargs)

    entries = volume.listdir(remote_root, recursive=True)
    files = [entry for entry in entries if entry_is_file(entry)]
    if not files:
        print(f"No files found in volume={args.volume!r} remote_path={remote_root!r}")
        print("Entries returned:")
        for entry in entries:
            print(" ", getattr(entry, "path", entry), getattr(entry, "type", ""))
        raise SystemExit(1)

    print(f"Volume: {args.volume}")
    print(f"Remote path: {remote_root}")
    print(f"Local dir: {args.local_dir.resolve()}")
    print(f"Files: {len(files)}")

    for entry in files:
        entry_path = str(entry.path)
        local_path = args.local_dir / relative_entry_path(remote_root, entry_path)
        if local_path.exists() and not args.force:
            print(f"Skip existing: {local_path}")
            continue
        local_path.parent.mkdir(parents=True, exist_ok=True)
        size = getattr(entry, "size", "")
        print(f"Downloading {entry_path} -> {local_path} {size}")
        with local_path.open("wb") as file:
            volume.read_file_into_fileobj(entry_path, file)

    print("Done.")


if __name__ == "__main__":
    main()
