"""
Resolver for Speaker Role Tagging with Vision (API version).

Supports two backends:
  1. Local vLLM server (--backend vllm) — per-utterance inference using a local
     OpenAI-compatible vLLM server (default: Qwen/Qwen3.5-27B).
  2. Gemini Developer API (--backend gemini) — windowed inference using Gemini
     3 Flash via the google-genai SDK (default: gemini-3-flash-preview,
     requires GEMINI_API in .env).

Usage:
  # Local vLLM server (start server first: vllm serve Qwen/Qwen3.5-27B --port 8002)
  python -m vlm_resolver_api --backend vllm \
      --video_bbox_path path/to/video_bbox.mp4 \
      --drafter_output_path path/to/drafted.json

  # Gemini Developer API (remote, no local 80GB GPU needed)
  python -m vlm_resolver_api --backend gemini \
      --video_bbox_path path/to/video_bbox.mp4 \
      --drafter_output_path path/to/drafted.json \
      --facecrop_path path/to/face_crops
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from tqdm.auto import tqdm

from utils.video_chunking_utils import (
    delete_clip,
    extract_window_clip,
    keep_utterances_in_window,
)
from vlm_resolver import (
    create_per_utterance_prompt_resolver,
    parse_model_response_from_preds,
)

VIDEO_CHUNK_DELTA = 10.0
DEFAULT_WINDOW_SIZE = 10
DEFAULT_TIME_PAD = 2.0
GEMINI_INLINE_MAX_BYTES = 18 * 1024 * 1024  # 18 MB safe margin below 20 MB inline limit
ALLOWED_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

DEFAULT_MODELS = {
    "vllm": "Qwen/Qwen3.5-27B",
    "gemini": "gemini-3-flash-preview",
}
DEFAULT_TEMPERATURES = {
    "vllm": 0.7,
    "gemini": 0.2,
}
DEFAULT_MAX_TOKENS = {
    "vllm": 512,
    "gemini": 4096,
}
DEFAULT_VLLM_URL = "http://localhost:8002/v1"
DEFAULT_GEMINI_THINKING_LEVEL = "low"
GEMINI_THINKING_LEVELS = ("minimal", "low", "medium", "high")


def _load_dotenv():
    env_path = Path(__file__).resolve().parent / ".env"
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path)
    except ImportError:
        pass


def build_client(backend, api_base_url=None):
    """Build an API client for the chosen backend ('vllm' or 'gemini')."""
    if backend == "vllm":
        from openai import OpenAI

        base_url = api_base_url or DEFAULT_VLLM_URL
        return OpenAI(base_url=base_url, api_key="EMPTY")

    if backend == "gemini":
        _load_dotenv()
        api_key = os.environ.get("GEMINI_API") or os.environ.get("GEMINI_API_KEY")
        if not api_key or api_key.strip().lower() in {"null", "none"}:
            print(
                "Error: GEMINI_API (or GEMINI_API_KEY) not set. "
                "Create a .env file (see .env.example).",
                file=sys.stderr,
            )
            sys.exit(1)
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ImportError(
                "google-genai is required for --backend gemini. "
                "Install it with: pip install google-genai"
            ) from exc
        return genai.Client(
            api_key=api_key.strip(),
            http_options=types.HttpOptions(api_version="v1beta"),
        )

    print(f"Error: unknown backend '{backend}'", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Local vLLM (OpenAI-compatible) per-utterance resolver
# ---------------------------------------------------------------------------


def api_inference(
    content,
    client,
    model,
    *,
    temperature=DEFAULT_TEMPERATURES["vllm"],
    max_tokens=DEFAULT_MAX_TOKENS["vllm"],
    max_retries=5,
):
    """Send a chat completion request to a local vLLM OpenAI-compatible server."""
    messages = [{"role": "user", "content": content}]

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            return response.choices[0].message.content
        except Exception as exc:
            error_str = str(exc)
            if any(code in error_str for code in ("429", "500", "502", "503", "504")):
                wait = 2**attempt
                print(
                    f"  Rate limited / server error (attempt {attempt + 1}/{max_retries}), "
                    f"retrying in {wait}s..."
                )
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Failed after {max_retries} retries")


def process_sample_per_utterance_api(
    predicted_trx,
    utterance_index,
    video_path,
    video_chunk_delta=VIDEO_CHUNK_DELTA,
):
    """Build OpenAI chat content list for a single utterance against local vLLM."""
    content = []

    target_utt = next(
        (u for u in predicted_trx if u["index"] == utterance_index),
        predicted_trx[utterance_index - 1],
    )
    T = (target_utt["start"] + target_utt["end"]) / 2.0
    delta = max(video_chunk_delta, target_utt["end"] - target_utt["start"])
    windowed_trx = keep_utterances_in_window(predicted_trx, T=T, delta=delta)

    utterance_prompt = create_per_utterance_prompt_resolver(windowed_trx, utterance_index)
    content.append({"type": "text", "text": utterance_prompt})

    video_url = f"file://{os.path.abspath(video_path)}"
    content.append({"type": "video_url", "video_url": {"url": video_url}})
    return content


def resolve_predictions_single_clip_vllm(
    preds,
    video_bbox_path,
    client,
    model,
    *,
    chunk_delta=VIDEO_CHUNK_DELTA,
    temperature=DEFAULT_TEMPERATURES["vllm"],
    max_tokens=DEFAULT_MAX_TOKENS["vllm"],
    temp_out="temp_output",
):
    """Resolve utterances one by one against a local vLLM server."""
    predictions_resolved = []

    for line in tqdm(preds, desc="Resolving utterances (vLLM)"):
        utterance_index = line["index"]
        T = (line["start"] + line["end"]) / 2.0
        delta = max(chunk_delta, line["end"] - line["start"])
        chunked_video_path = extract_window_clip(
            video_path=video_bbox_path,
            T=T,
            delta=delta,
            out_dir=temp_out,
            accurate=False,
        )
        try:
            content = process_sample_per_utterance_api(
                preds,
                utterance_index,
                chunked_video_path,
                video_chunk_delta=chunk_delta,
            )
            response = api_inference(
                content,
                client,
                model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            prediction = parse_model_response_from_preds(response, line)
            predictions_resolved.append(prediction)
        finally:
            delete_clip(chunked_video_path)

    return predictions_resolved


# ---------------------------------------------------------------------------
# Gemini Developer API windowed resolver
# ---------------------------------------------------------------------------


def extract_json_from_text(text):
    """Extract a JSON value from model output, tolerating code fences or prose."""
    if not isinstance(text, str):
        return text

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```\s*$", "", cleaned)
        cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch in ("[", "{"):
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                return obj
            except json.JSONDecodeError:
                continue

    raise ValueError("No valid JSON found in model response.")


def load_speaker_options(facecrop_path, preds):
    """Derive allowed speaker IDs from face crop filenames, falling back to drafted speakers."""
    options = []
    if facecrop_path is not None:
        crop_dir = Path(facecrop_path)
        if crop_dir.is_dir():
            options = sorted(
                p.stem
                for p in crop_dir.iterdir()
                if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
            )
    if not options:
        options = sorted({str(line["speaker"]) for line in preds if line.get("speaker")})
    return options


def make_non_overlapping_windows(
    drafter_predictions,
    window_size=DEFAULT_WINDOW_SIZE,
):
    lines = sorted(drafter_predictions, key=lambda item: item["index"])
    return [lines[start : start + window_size] for start in range(0, len(lines), window_size)]


def window_center_and_delta(
    window_lines,
    time_pad=DEFAULT_TIME_PAD,
):
    start = min(float(line["start"]) for line in window_lines)
    end = max(float(line["end"]) for line in window_lines)
    center = (start + end) / 2.0
    delta = max((end - start) / 2.0 + time_pad, time_pad)
    return center, delta


def shifted_window_lines(
    all_lines,
    target_indices,
    center,
    delta,
):
    shifted_context = keep_utterances_in_window(all_lines, T=center, delta=delta)
    return [line for line in shifted_context if line.get("index") in target_indices]


def create_window_prompt(window_lines, speaker_options):
    payload = {"lines": []}
    for line in window_lines:
        addressees = line.get("drafter_addressees", line.get("addressees", []))
        if not isinstance(addressees, list):
            addressees = []
        payload["lines"].append(
            {
                "index": line["index"],
                "text": line.get("text", ""),
                "start": round(float(line["start"]), 3),
                "end": round(float(line["end"]), 3),
                "drafter_speaker": line.get("speaker"),
                "drafter_addressees": addressees,
            }
        )

    speaker_options_text = (
        ", ".join(speaker_options) if speaker_options else "speaker IDs in the video"
    )
    return f"""You are analyzing a short video segment from a TV/movie conversation.

The video has visible face bounding boxes labeled with speaker IDs. You are also given subtitle lines from this same video segment. Times are relative to the provided video segment.

Your task is to clean the automatic role annotations for EVERY line in the JSON payload:
1. Speaker: choose who speaks the line. Keep the drafter_speaker unless the video, lip motion, turn-taking, or dialogue strongly contradicts it.
2. Addressees: choose who is directly addressed. Use gaze, body orientation, reactions, vocatives, second-person language, questions, imperatives, and adjacent replies.

Allowed speaker/addressee IDs: {speaker_options_text}

Input lines:
{json.dumps(payload, ensure_ascii=False, indent=2)}

Return ONLY valid JSON. It must be a JSON list with one object per input line, preserving each index:
[
  {{"index": 1, "speaker": "speaker 1", "addressees": ["speaker 2"]}},
  {{"index": 2, "speaker": "speaker 2", "addressees": []}}
]

Use [] when there is no direct addressee. Do not include explanations or markdown fences."""


def _normalize_addressees(addressees):
    if not isinstance(addressees, list):
        return []
    seen = set()
    normalized = []
    for addressee in addressees:
        if not isinstance(addressee, str):
            continue
        cleaned = addressee.strip()
        if not cleaned or cleaned.lower() == "none":
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            normalized.append(cleaned)
    return normalized


def parse_window_response(response_text, originals):
    try:
        parsed = extract_json_from_text(response_text)
        if not isinstance(parsed, list):
            raise ValueError("Model output must be a JSON list.")
    except Exception as exc:
        print(f"Error parsing Gemini response: {exc}", file=sys.stderr)
        print(f"Response was: {response_text}", file=sys.stderr)
        return {}

    original_indices = {int(line["index"]) for line in originals}
    predictions = {}
    for item in parsed:
        if not isinstance(item, dict):
            continue
        raw_idx = item.get("index")
        if isinstance(raw_idx, bool):
            continue
        if isinstance(raw_idx, str) and raw_idx.strip().isdigit():
            idx = int(raw_idx.strip())
        elif isinstance(raw_idx, int):
            idx = raw_idx
        else:
            continue
        if idx not in original_indices:
            continue

        speaker = item.get("speaker")
        if not isinstance(speaker, str) or not speaker.strip():
            continue
        predictions[idx] = {
            "speaker": speaker.strip(),
            "addressees": _normalize_addressees(item.get("addressees", [])),
        }
    return predictions


def format_prediction(original_line, predicted_roles):
    roles = predicted_roles or {}
    return {
        "index": original_line.get("index"),
        "text": original_line.get("text", ""),
        "start": original_line.get("start", 0.0),
        "end": original_line.get("end", 0.0),
        "speaker": roles.get("speaker", original_line.get("speaker", "unknown")),
        "addressees": roles.get("addressees", original_line.get("addressees", [])),
    }


def _wait_for_gemini_file_active(client, file_obj, timeout_sec=120.0):
    deadline = time.time() + timeout_sec
    current = file_obj
    while True:
        state = getattr(current, "state", None)
        state_name = getattr(state, "name", str(state or "")).upper()
        if state_name in ("", "ACTIVE"):
            return current
        if state_name == "FAILED":
            raise RuntimeError(f"Gemini Files API processing failed for {current.name}")
        if time.time() >= deadline:
            raise TimeoutError(f"Timed out waiting for Gemini file {current.name} to become ACTIVE")
        time.sleep(2.0)
        current = client.files.get(name=current.name)


def gemini_api_inference(
    video_path,
    prompt,
    client,
    model,
    *,
    temperature=DEFAULT_TEMPERATURES["gemini"],
    max_tokens=DEFAULT_MAX_TOKENS["gemini"],
    thinking_level=DEFAULT_GEMINI_THINKING_LEVEL,
    max_retries=5,
):
    """Run multimodal video+text inference via the Gemini Developer API."""
    from google.genai import types

    config_kwargs = {
        "temperature": temperature,
        "max_output_tokens": max_tokens,
        "response_mime_type": "application/json",
    }
    if thinking_level:
        config_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_level=thinking_level
        )
    config = types.GenerateContentConfig(**config_kwargs)

    file_size = os.path.getsize(video_path)
    uploaded_file = None
    try:
        if file_size <= GEMINI_INLINE_MAX_BYTES:
            with open(video_path, "rb") as f:
                video_bytes = f.read()
            video_part = types.Part.from_bytes(
                data=video_bytes,
                mime_type="video/mp4",
            )
        else:
            uploaded_file = client.files.upload(file=video_path)
            video_part = _wait_for_gemini_file_active(client, uploaded_file)

        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=[video_part, prompt],
                    config=config,
                )
                return response.text or ""
            except Exception as exc:
                error_str = str(exc)
                transient = (
                    "429",
                    "RESOURCE_EXHAUSTED",
                    "500",
                    "502",
                    "503",
                    "504",
                    "UNAVAILABLE",
                    "DEADLINE_EXCEEDED",
                )
                if any(token in error_str for token in transient):
                    wait = 2**attempt
                    print(
                        f"  Gemini API transient error (attempt {attempt + 1}/{max_retries}), "
                        f"retrying in {wait}s..."
                    )
                    time.sleep(wait)
                else:
                    raise
        raise RuntimeError(f"Gemini API failed after {max_retries} retries")
    finally:
        if uploaded_file is not None:
            try:
                client.files.delete(name=uploaded_file.name)
            except Exception:
                pass


def resolve_predictions_single_clip_gemini(
    preds,
    video_bbox_path,
    client,
    model,
    *,
    facecrop_path=None,
    window_size=DEFAULT_WINDOW_SIZE,
    time_pad=DEFAULT_TIME_PAD,
    temperature=DEFAULT_TEMPERATURES["gemini"],
    max_tokens=DEFAULT_MAX_TOKENS["gemini"],
    thinking_level=DEFAULT_GEMINI_THINKING_LEVEL,
    temp_out="temp_output",
):
    """Resolve utterances in non-overlapping windows via the Gemini Developer API."""
    if not preds:
        return []

    windows = make_non_overlapping_windows(preds, window_size=window_size)
    speaker_options = load_speaker_options(facecrop_path, preds)
    role_predictions = {}

    for raw_window_lines in tqdm(windows, desc="Resolving windows (Gemini)"):
        center, delta = window_center_and_delta(raw_window_lines, time_pad=time_pad)
        target_indices = {int(line["index"]) for line in raw_window_lines}
        prompt_lines = shifted_window_lines(preds, target_indices, center=center, delta=delta)
        prompt = create_window_prompt(prompt_lines, speaker_options=speaker_options)

        chunked_video_path = extract_window_clip(
            video_path=video_bbox_path,
            T=center,
            delta=delta,
            out_dir=temp_out,
            accurate=False,
        )
        try:
            response = gemini_api_inference(
                video_path=chunked_video_path,
                prompt=prompt,
                client=client,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                thinking_level=thinking_level,
            )
            role_predictions.update(parse_window_response(response, raw_window_lines))
        finally:
            delete_clip(chunked_video_path)

    return [format_prediction(line, role_predictions.get(int(line["index"]))) for line in preds]


# ---------------------------------------------------------------------------
# Unified dispatch & CLI
# ---------------------------------------------------------------------------


def resolve_predictions_single_clip(
    preds,
    video_bbox_path,
    client,
    model,
    *,
    backend="vllm",
    chunk_delta=VIDEO_CHUNK_DELTA,
    facecrop_path=None,
    window_size=DEFAULT_WINDOW_SIZE,
    time_pad=DEFAULT_TIME_PAD,
    temperature=None,
    max_tokens=None,
    thinking_level=DEFAULT_GEMINI_THINKING_LEVEL,
    temp_out="temp_output",
):
    resolved_temp = DEFAULT_TEMPERATURES[backend] if temperature is None else temperature
    resolved_max_tokens = DEFAULT_MAX_TOKENS[backend] if max_tokens is None else max_tokens

    if backend == "vllm":
        return resolve_predictions_single_clip_vllm(
            preds,
            video_bbox_path,
            client,
            model,
            chunk_delta=chunk_delta,
            temperature=resolved_temp,
            max_tokens=resolved_max_tokens,
            temp_out=temp_out,
        )
    if backend == "gemini":
        return resolve_predictions_single_clip_gemini(
            preds,
            video_bbox_path,
            client,
            model,
            facecrop_path=facecrop_path,
            window_size=window_size,
            time_pad=time_pad,
            temperature=resolved_temp,
            max_tokens=resolved_max_tokens,
            thinking_level=thinking_level,
            temp_out=temp_out,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return parsed


def non_negative_float(value):
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Resolver for Speaker Role Tagging with Vision (API-based)"
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["vllm", "gemini"],
        default="vllm",
        help="API backend: 'vllm' for local vLLM server, 'gemini' for Gemini Developer API (default: %(default)s)",
    )
    parser.add_argument(
        "--api_base_url",
        type=str,
        default=None,
        help="Override API base URL for local vLLM (default: http://localhost:8002/v1)",
    )
    parser.add_argument(
        "--video_bbox_path",
        type=str,
        required=True,
        help="Path to the bounding-box annotated video file",
    )
    parser.add_argument(
        "--drafter_output_path",
        type=str,
        required=True,
        help="Path to the drafter output JSON file",
    )
    parser.add_argument(
        "--facecrop_path",
        type=str,
        default=None,
        help="Optional directory of speaker face crops (used by Gemini backend for allowed speaker IDs)",
    )
    parser.add_argument(
        "--chunk_delta",
        type=float,
        default=VIDEO_CHUNK_DELTA,
        help="Seconds before/after each utterance for vLLM backend (default: %(default)s)",
    )
    parser.add_argument(
        "--window_size",
        type=positive_int,
        default=DEFAULT_WINDOW_SIZE,
        help="Utterances per non-overlapping window for Gemini backend (default: %(default)s)",
    )
    parser.add_argument(
        "--time_pad",
        type=non_negative_float,
        default=DEFAULT_TIME_PAD,
        help="Seconds of temporal padding on each side of a Gemini window (default: %(default)s)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (default: 0.7 for vllm, 0.2 for gemini)",
    )
    parser.add_argument(
        "--max_tokens",
        type=positive_int,
        default=None,
        help="Max output tokens (default: 512 for vllm, 4096 for gemini)",
    )
    parser.add_argument(
        "--thinking_level",
        type=str,
        choices=list(GEMINI_THINKING_LEVELS),
        default=DEFAULT_GEMINI_THINKING_LEVEL,
        help="Gemini 3 thinking level (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output_resolved",
        help="Output folder name (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Model name/ID (default depends on backend: "
            "vllm=Qwen/Qwen3.5-27B, gemini=gemini-3-flash-preview)"
        ),
    )
    return parser


def main():
    args = build_arg_parser().parse_args()

    model = args.model or DEFAULT_MODELS[args.backend]
    client = build_client(args.backend, api_base_url=args.api_base_url)
    print(f"Using backend: {args.backend}, model: {model}")

    name = Path(args.video_bbox_path).stem.replace("_bbox", "")
    with open(args.drafter_output_path, "r", encoding="utf-8") as f:
        preds = json.load(f)

    resolved_preds = resolve_predictions_single_clip(
        preds,
        args.video_bbox_path,
        client,
        model,
        backend=args.backend,
        chunk_delta=args.chunk_delta,
        facecrop_path=args.facecrop_path,
        window_size=args.window_size,
        time_pad=args.time_pad,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        thinking_level=args.thinking_level,
        temp_out="temp_output",
    )

    out_dir = Path(args.output) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{name}_resolved_transcripts.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(resolved_preds, f, indent=2, ensure_ascii=False)
    print(f"Resolved predictions for clip {name} saved to {out_file}")


if __name__ == "__main__":
    main()
