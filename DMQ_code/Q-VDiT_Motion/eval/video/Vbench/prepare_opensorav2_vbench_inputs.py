#!/usr/bin/env python3
"""Prepare OpenSora v2 generated VBench videos for VBench evaluation.

This converts a flat OpenSora v2 output directory containing files named like
``vbench_prompt_0000.mp4`` into the legacy ``generated_videos_opensora`` layout
expected by ``video_split.py``:

    vbench_prompt_0000.mp4 -> sample_0.mp4
    vbench_prompt_0001.mp4 -> sample_1.mp4
    ...

Only root-level ``vbench_prompt_*.mp4`` files are used. Other files such as
``t2v_samples_*.mp4``, ``*.txt``, and ``generated_condition/`` are ignored.

It also performs the ``video_split.py`` step in the same run, producing:

    processed_videos/subject_consistency/<prompt>.mp4
    processed_videos/overall_consistency/<prompt>.mp4
    processed_videos/scene/<prompt>.mp4
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
from pathlib import Path


DEFAULT_SOURCE_DIR = Path(
    "/root/user-data/cyf_data/Exp_data/ViDIT-Q/opensorav2_logs/qvdit_w4a6/generated_videos/video_256px"
)
DEFAULT_OUTPUT_DIR_NAME = "generated_videos_opensora"
DEFAULT_PROCESSED_DIR_NAME = "processed_videos"
DEFAULT_PROMPT_DIR = Path(
    "/root/user-data/cyf_data/DMQ_code/Q-VDiT_Motion/t2v/assets/texts/vbench_prompt"
)
DIMENSIONS = ("subject_consistency", "overall_consistency", "scene")
VBENCH_RE = re.compile(r"^vbench_prompt_(\d+)\.mp4$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert OpenSora v2 VBench videos from vbench_prompt_####.mp4 "
            "to sample_<index>.mp4 and processed_videos/<dimension>/<prompt>.mp4."
        )
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help=f"Directory containing vbench_prompt_####.mp4 files. Default: {DEFAULT_SOURCE_DIR}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Destination directory for sample_<index>.mp4 files. "
            "Default: infer from source-dir as <run_dir>/generated_videos_opensora, "
            "where source-dir is usually <run_dir>/generated_videos/video_256px."
        ),
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help=(
            "Destination directory for VBench-ready prompt-named videos. "
            "Default: infer from source-dir as <run_dir>/processed_videos."
        ),
    )
    parser.add_argument(
        "--prompt-dir",
        type=Path,
        default=DEFAULT_PROMPT_DIR,
        help=f"Directory containing VBench prompt txt files. Default: {DEFAULT_PROMPT_DIR}",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=251,
        help="Expected number of VBench videos. Default: 251.",
    )
    parser.add_argument(
        "--method",
        choices=("copy", "hardlink", "symlink"),
        default="copy",
        help="How to materialize files in output-dir. Default: copy.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing sample_*.mp4 files in output-dir.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=None,
        help=(
            "Path for the source-to-destination mapping TSV. "
            "Default: <output-dir>_manifest.tsv beside output-dir."
        ),
    )
    parser.add_argument(
        "--no-manifest",
        action="store_true",
        help="Do not write a source-to-destination mapping TSV.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print planned actions without writing files.",
    )
    return parser.parse_args()


def infer_run_dir(source_dir: Path) -> Path:
    if source_dir.name == "video_256px" and source_dir.parent.name == "generated_videos":
        return source_dir.parent.parent

    return source_dir.parent


def infer_output_dir(source_dir: Path, output_dir: Path | None) -> Path:
    if output_dir is not None:
        return output_dir

    return infer_run_dir(source_dir) / DEFAULT_OUTPUT_DIR_NAME


def infer_processed_dir(source_dir: Path, processed_dir: Path | None) -> Path:
    if processed_dir is not None:
        return processed_dir

    return infer_run_dir(source_dir) / DEFAULT_PROCESSED_DIR_NAME


def discover_vbench_videos(source_dir: Path) -> list[tuple[int, Path]]:
    if not source_dir.is_dir():
        raise FileNotFoundError(f"source-dir does not exist or is not a directory: {source_dir}")

    videos: list[tuple[int, Path]] = []
    ignored_mp4 = 0
    for path in source_dir.iterdir():
        if not path.is_file():
            continue
        match = VBENCH_RE.match(path.name)
        if match:
            videos.append((int(match.group(1)), path))
        elif path.suffix.lower() == ".mp4":
            ignored_mp4 += 1

    videos.sort(key=lambda item: item[0])
    print(f"Found {len(videos)} VBench mp4 files in {source_dir}")
    print(f"Ignored {ignored_mp4} non-VBench root-level mp4 files")
    return videos


def validate_indices(videos: list[tuple[int, Path]], expected_count: int) -> None:
    indices = [index for index, _ in videos]
    expected_indices = list(range(expected_count))

    if len(indices) != expected_count:
        raise ValueError(f"expected {expected_count} VBench videos, found {len(indices)}")

    if indices != expected_indices:
        missing = sorted(set(expected_indices) - set(indices))
        extra = sorted(set(indices) - set(expected_indices))
        duplicate = sorted({index for index in indices if indices.count(index) > 1})
        parts = []
        if missing:
            parts.append(f"missing={missing[:20]}")
        if extra:
            parts.append(f"extra={extra[:20]}")
        if duplicate:
            parts.append(f"duplicate={duplicate[:20]}")
        raise ValueError(
            f"VBench prompt indices are not exactly 0..{expected_count - 1}: " + ", ".join(parts)
        )


def prepare_output_dir(output_dir: Path, pattern: str, overwrite: bool, dry_run: bool, label: str) -> None:
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"output-dir exists but is not a directory: {output_dir}")

    existing = sorted(output_dir.glob(pattern)) if output_dir.exists() else []
    if existing and not overwrite:
        raise FileExistsError(
            f"{output_dir} already contains {len(existing)} {label} files; "
            "pass --overwrite to replace them"
        )

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)


def materialize(src: Path, dst: Path, method: str, overwrite: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            raise FileExistsError(f"destination already exists: {dst}")
        if dst.is_dir():
            raise IsADirectoryError(f"destination is a directory: {dst}")
        dst.unlink()

    if method == "copy":
        shutil.copy2(src, dst)
    elif method == "hardlink":
        os.link(src, dst)
    elif method == "symlink":
        os.symlink(src, dst)
    else:
        raise ValueError(f"unsupported method: {method}")


def read_prompt_names(prompt_dir: Path) -> dict[str, list[str]]:
    prompt_names: dict[str, list[str]] = {}
    for dimension in DIMENSIONS:
        txt_path = prompt_dir / f"{dimension}.txt"
        if not txt_path.is_file():
            raise FileNotFoundError(f"prompt file does not exist: {txt_path}")

        names = txt_path.read_text(encoding="utf-8").splitlines()
        if not names:
            raise ValueError(f"prompt file is empty: {txt_path}")

        prompt_names[dimension] = names

    return prompt_names


def build_processed_plan(
    videos: list[tuple[int, Path]], processed_dir: Path, prompt_names: dict[str, list[str]]
) -> list[tuple[str, Path, Path]]:
    plan: list[tuple[str, Path, Path]] = []
    offset = 0

    for dimension in DIMENSIONS:
        names = prompt_names[dimension]
        for i, prompt_name in enumerate(names):
            _, src = videos[offset + i]
            dst = processed_dir / dimension / f"{prompt_name}.mp4"
            plan.append((dimension, src, dst))
        offset += len(names)

    if offset != len(videos):
        raise ValueError(f"prompt files describe {offset} videos, but found {len(videos)} source videos")

    return plan


def prepare_processed_dirs(
    processed_dir: Path, prompt_names: dict[str, list[str]], overwrite: bool, dry_run: bool
) -> None:
    for dimension in DIMENSIONS:
        dimension_dir = processed_dir / dimension
        prepare_output_dir(dimension_dir, "*.mp4", overwrite, dry_run, f"{dimension} mp4")

        expected_count = len(prompt_names[dimension])
        print(f"{dimension}: {expected_count} videos")


def write_manifest(manifest: Path, rows: list[tuple[str, Path, Path]], method: str, overwrite: bool) -> None:
    if manifest.exists() and not overwrite:
        raise FileExistsError(f"manifest already exists: {manifest}")

    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8") as handle:
        handle.write("stage\tsrc\tdst\tmethod\n")
        for stage, src, dst in rows:
            handle.write(f"{stage}\t{src}\t{dst}\t{method}\n")


def main() -> None:
    args = parse_args()
    output_dir = infer_output_dir(args.source_dir, args.output_dir)
    processed_dir = infer_processed_dir(args.source_dir, args.processed_dir)
    videos = discover_vbench_videos(args.source_dir)
    prompt_names = read_prompt_names(args.prompt_dir)
    validate_indices(videos, args.expected_count)
    prompt_total = sum(len(names) for names in prompt_names.values())
    if prompt_total != args.expected_count:
        raise ValueError(f"prompt files describe {prompt_total} videos, expected {args.expected_count}")

    prepare_output_dir(output_dir, "sample_*.mp4", args.overwrite, args.dry_run, "sample_*.mp4")
    prepare_processed_dirs(processed_dir, prompt_names, args.overwrite, args.dry_run)

    sample_plan = [("sample", src, output_dir / f"sample_{index}.mp4") for index, src in videos]
    processed_plan = build_processed_plan(videos, processed_dir, prompt_names)

    print(f"Sample directory: {output_dir}")
    print(f"Processed directory: {processed_dir}")
    print(f"Method: {args.method}")
    print("First mappings:")
    for _, src, dst in sample_plan[:5]:
        print(f"  {src.name} -> {dst.name}")
    print("Last mappings:")
    for _, src, dst in sample_plan[-5:]:
        print(f"  {src.name} -> {dst.name}")

    if args.dry_run:
        print("Dry run finished; no files were written.")
        return

    for _, src, dst in sample_plan:
        materialize(src, dst, args.method, args.overwrite)

    for _, src, dst in processed_plan:
        materialize(src, dst, args.method, args.overwrite)

    manifest_path = args.manifest_path
    if manifest_path is None:
        manifest_path = infer_run_dir(args.source_dir) / "prepare_opensorav2_vbench_inputs_manifest.tsv"

    if not args.no_manifest:
        write_manifest(manifest_path, sample_plan + processed_plan, args.method, args.overwrite)

    print(f"Prepared {len(sample_plan)} sample videos.")
    print(f"Prepared {len(processed_plan)} processed videos.")
    if args.no_manifest:
        print("Manifest: disabled")
    else:
        print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
