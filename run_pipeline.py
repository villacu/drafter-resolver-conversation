#!/usr/bin/env python3
"""Run the Drafter-Resolver pipeline for one video or a JSON batch."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


DEFAULT_API_BASE_URL = "http://localhost:8002/v1"
DEFAULT_MODELS = {
    "vllm": "Qwen/Qwen3.5-27B",
    "gemini": "gemini-3-flash-preview",
}
DEFAULT_WINDOW_SIZE = 10
DEFAULT_TIME_PAD = 2.0
DEFAULT_THINKING_LEVEL = "low"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run transcription, feature extraction, drafter, and optionally the "
            "VLM resolver. Run this script from the speaker_roles_preproc env."
        )
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video_path", type=Path, help="Path to a single input video.")
    inputs.add_argument(
        "--samples_json",
        type=Path,
        help='JSON list of samples with "video_path" and "facecrop_path".',
    )
    parser.add_argument(
        "--facecrop_path",
        type=Path,
        help="Path to face crops for single-sample mode.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("output"),
        help="Directory for transcripts, features, drafter output, and bbox videos.",
    )
    parser.add_argument(
        "--resolver_output_dir",
        type=Path,
        default=Path("output_resolved"),
        help="Directory for resolved transcripts.",
    )
    parser.add_argument(
        "--skip-resolver",
        action="store_true",
        help="Run through the drafter stage only.",
    )
    parser.add_argument(
        "--make-bbox",
        action="store_true",
        help="Generate bbox video even when --skip-resolver is used.",
    )
    parser.add_argument(
        "--generate-visualization",
        "--generate_visualization",
        dest="generate_visualization",
        action="store_true",
        help=(
            "Render a visualized video after the final transcript is available. "
            "Uses resolved predictions unless --skip-resolver is set."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("vllm", "gemini"),
        default="vllm",
        help="Resolver API backend: 'vllm' (local server) or 'gemini' (Gemini Developer API).",
    )
    parser.add_argument(
        "--api_base_url",
        default=DEFAULT_API_BASE_URL,
        help="OpenAI-compatible API base URL for local vLLM.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Resolver model name (default depends on backend: "
            "vllm=Qwen/Qwen3.5-27B, gemini=gemini-3-flash-preview)."
        ),
    )
    parser.add_argument(
        "--chunk_delta",
        type=float,
        default=10.0,
        help="Seconds before/after each utterance passed to the vLLM resolver.",
    )
    parser.add_argument(
        "--window_size",
        type=int,
        default=DEFAULT_WINDOW_SIZE,
        help="Utterances per window for the Gemini resolver (default: %(default)s).",
    )
    parser.add_argument(
        "--time_pad",
        type=float,
        default=DEFAULT_TIME_PAD,
        help="Temporal padding in seconds for each Gemini window (default: %(default)s).",
    )
    parser.add_argument(
        "--thinking_level",
        choices=("minimal", "low", "medium", "high"),
        default=DEFAULT_THINKING_LEVEL,
        help="Gemini 3 thinking level (default: %(default)s).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without running them.",
    )
    args = parser.parse_args()

    if args.video_path is not None and args.facecrop_path is None:
        parser.error("--facecrop_path is required with --video_path")

    return args


def video_name(video_path):
    return video_path.stem.replace(" ", "_")


def load_samples(args):
    if args.video_path is not None:
        return [
            {
                "video_path": args.video_path,
                "facecrop_path": args.facecrop_path,
            }
        ]

    with args.samples_json.open("r") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError(f"{args.samples_json} must contain a JSON list.")

    samples = []
    for i, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Sample {i} must be an object.")
        if "video_path" not in item or "facecrop_path" not in item:
            raise ValueError(f'Sample {i} must include "video_path" and "facecrop_path".')
        samples.append(
            {
                "video_path": Path(item["video_path"]),
                "facecrop_path": Path(item["facecrop_path"]),
            }
        )
    return samples


def output_paths(sample, args):
    name = video_name(sample["video_path"])
    sample_output_dir = args.output_dir / name
    return {
        "transcript": args.output_dir / f"{name}_transcripts.json",
        "features": sample_output_dir / "pack_features.pickle",
        "drafted": sample_output_dir / f"{name}_drafted_transcripts.json",
        "bbox": sample_output_dir / f"{name}_bbox.mp4",
        "resolved": args.resolver_output_dir / name / f"{name}_resolved_transcripts.json",
        "visualization": sample_output_dir / f"{name}_visualized.mp4",
    }


def validate_sample(sample):
    video_path = sample["video_path"]
    facecrop_path = sample["facecrop_path"]
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not facecrop_path.is_dir():
        raise FileNotFoundError(f"Face crop directory not found: {facecrop_path}")


def run_command(cmd, dry_run):
    printable = " ".join(str(x) for x in cmd)
    print(f"+ {printable}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def run_sample(sample, args):
    validate_sample(sample)
    name = video_name(sample["video_path"])
    paths = output_paths(sample, args)
    run_bbox = (not args.skip_resolver) or args.make_bbox

    print(f"\n=== Processing {name} ===", flush=True)

    run_command(
        [
            sys.executable,
            "-m",
            "preprocessing.transcribe_video",
            "--video",
            str(sample["video_path"]),
            "--output_path",
            str(args.output_dir),
        ],
        args.dry_run,
    )
    run_command(
        [
            sys.executable,
            "-m",
            "preprocessing.generate_features_video",
            "--video_path",
            str(sample["video_path"]),
            "--transcript_path",
            str(paths["transcript"]),
            "--facecrop_path",
            str(sample["facecrop_path"]),
            "--output_dir",
            str(args.output_dir),
        ],
        args.dry_run,
    )
    run_command(
        [
            sys.executable,
            "-m",
            "drafter",
            "--features_path",
            str(paths["features"]),
            "--transcripts_path",
            str(paths["transcript"]),
            "--output_path",
            str(args.output_dir),
        ],
        args.dry_run,
    )

    if run_bbox:
        run_command(
            [
                sys.executable,
                "-m",
                "preprocessing.video_add_bbox",
                "--video",
                str(sample["video_path"]),
                "--faces",
                str(sample["facecrop_path"]),
                "--output_dir",
                str(args.output_dir),
            ],
            args.dry_run,
        )

    resolved_model = args.model or DEFAULT_MODELS[args.backend]

    if not args.skip_resolver:
        resolver_cmd = [
            sys.executable,
            "-m",
            "vlm_resolver_api",
            "--backend",
            args.backend,
            "--video_bbox_path",
            str(paths["bbox"]),
            "--drafter_output_path",
            str(paths["drafted"]),
            "--output",
            str(args.resolver_output_dir),
            "--model",
            resolved_model,
        ]
        if args.backend == "vllm":
            resolver_cmd.extend(["--chunk_delta", str(args.chunk_delta)])
            if args.api_base_url:
                resolver_cmd.extend(["--api_base_url", args.api_base_url])
        elif args.backend == "gemini":
            resolver_cmd.extend(
                [
                    "--facecrop_path",
                    str(sample["facecrop_path"]),
                    "--window_size",
                    str(args.window_size),
                    "--time_pad",
                    str(args.time_pad),
                    "--thinking_level",
                    args.thinking_level,
                ]
            )
        run_command(resolver_cmd, args.dry_run)

    if args.generate_visualization:
        preds_path = paths["drafted"] if args.skip_resolver else paths["resolved"]
        run_command(
            [
                sys.executable,
                "visualize_predictions.py",
                "--video",
                str(sample["video_path"]),
                "--preds",
                str(preds_path),
                "--facecrop_dir",
                str(sample["facecrop_path"]),
                "--output",
                str(paths["visualization"]),
            ],
            args.dry_run,
        )

    return {
        "name": name,
        "video_path": str(sample["video_path"]),
        "facecrop_path": str(sample["facecrop_path"]),
        "status": "dry_run" if args.dry_run else "ok",
        "resolver_skipped": bool(args.skip_resolver),
        "backend": None if args.skip_resolver else args.backend,
        "model": None if args.skip_resolver else resolved_model,
        "bbox_requested": bool(run_bbox),
        "visualization_requested": bool(args.generate_visualization),
        "outputs": {key: str(value) for key, value in paths.items()},
    }


def write_summary(summary, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "pipeline_run_summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote summary to {summary_path}", flush=True)


def main():
    args = parse_args()
    samples = load_samples(args)
    started = time.time()
    results = []
    had_failure = False

    for sample in samples:
        try:
            results.append(run_sample(sample, args))
        except Exception as exc:
            had_failure = True
            name = video_name(sample.get("video_path", Path(f"sample_{len(results) + 1}")))
            print(f"\n[ERROR] Failed processing {name}: {exc}", file=sys.stderr, flush=True)
            results.append(
                {
                    "name": name,
                    "video_path": str(sample.get("video_path", "")),
                    "facecrop_path": str(sample.get("facecrop_path", "")),
                    "status": "failed",
                    "error": str(exc),
                    "outputs": {
                        key: str(value)
                        for key, value in output_paths(sample, args).items()
                    }
                    if "video_path" in sample and "facecrop_path" in sample
                    else {},
                }
            )

            if args.video_path is not None:
                break

    summary = {
        "status": "failed" if had_failure else ("dry_run" if args.dry_run else "ok"),
        "dry_run": bool(args.dry_run),
        "sample_count": len(samples),
        "elapsed_sec": round(time.time() - started, 3),
        "results": results,
    }

    if not args.dry_run:
        write_summary(summary, args.output_dir)
    else:
        print("\nDry run complete; no summary file was written.", flush=True)

    return 1 if had_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
