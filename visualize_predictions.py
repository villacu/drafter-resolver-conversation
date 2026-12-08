#!/usr/bin/env python3
"""
Visualize resolved speaker/addressee predictions as subtitles overlaid on the original video.

Appends a subtitle strip below each frame showing:
  - Face thumbnails: [speaker] -> [addressee1] [addressee2] ...
  - Spoken text next to the thumbnails

Usage:
  python visualize_predictions.py \
      --video assets/house1/house_s02e19_seg02_clip_11.mp4 \
      --preds output_resolved/house_s02e19_seg02_clip_11/house_s02e19_seg02_clip_11_resolved_transcripts.json \
      --facecrop_dir assets/house1/face_crops
"""

import os
import re
import json
import glob
import argparse
import tempfile
import subprocess
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# ── Layout constants ──────────────────────────────────────────────────────────
STRIP_H   = 120   # height of the subtitle strip in pixels
THUMB_H   = 90    # face thumbnail height
THUMB_PAD = 10    # padding between thumbnails and strip edges
ARROW_W   = 32    # horizontal space reserved for the "->" arrow
FONT      = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE_LABEL = 0.52
FONT_SCALE_TEXT  = 0.85
FONT_THICKNESS   = 1

# ── ffmpeg helpers ─────────────────────────────────────────────────────────────

try:
    import imageio_ffmpeg
    _FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    _FFMPEG = "ffmpeg"


def _mux_audio(video_noaudio, audio_src, output_path):
    """Copy video track + mux original audio into output_path."""
    def _run(cmd):
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    base_cmd = [_FFMPEG, "-y", "-i", video_noaudio, "-i", audio_src,
                "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy",
                "-shortest", "-movflags", "+faststart"]
    r = _run(base_cmd + ["-c:a", "copy", output_path])
    if r.returncode == 0:
        return
    r2 = _run(base_cmd + ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", output_path])
    if r2.returncode != 0:
        raise RuntimeError(f"ffmpeg audio mux failed: {r2.stderr.decode('utf-8', 'ignore')}")

# ── Speaker name normalization ─────────────────────────────────────────────────

def normalize_name(name):
    """
    Normalize speaker name to the canonical form used in face-crop filenames.
    e.g. 'Speaker_3', 'speaker 3', 'SPEAKER_3' -> 'speaker_3'
    """
    if not name:
        return ""
    s = name.strip().lower()
    s = re.sub(r"[\s_]+", "_", s)   # collapse spaces/underscores to single _
    return s


def display_name(name):
    """Human-readable label: 'speaker_3' -> 'Speaker 3'"""
    n = normalize_name(name).replace("_", " ")
    return n.title()

# ── Face crop loading ──────────────────────────────────────────────────────────

PLACEHOLDER_COLOR = (80, 80, 80)  # dark gray


def _make_placeholder(size):
    img = np.full((size, size, 3), PLACEHOLDER_COLOR, dtype=np.uint8)
    cv2.line(img, (4, 4), (size - 5, size - 5), (150, 150, 150), 2)
    cv2.line(img, (size - 5, 4), (4, size - 5), (150, 150, 150), 2)
    return img


def load_face_crops(facecrop_dir, thumb_h):
    """
    Load all face crop images from a directory.
    Keys are normalized speaker names (e.g. 'speaker_3').
    Values are BGR thumbnails resized to (thumb_h x thumb_h).
    """
    crops = {}
    allowed = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    for p in sorted(glob.glob(os.path.join(facecrop_dir, "*"))):
        if not p.lower().endswith(allowed):
            continue
        stem = os.path.splitext(os.path.basename(p))[0]
        key = normalize_name(stem)
        img = cv2.imread(p)
        if img is None:
            continue
        # Resize to square thumbnail
        img = cv2.resize(img, (thumb_h, thumb_h), interpolation=cv2.INTER_AREA)
        crops[key] = img
    return crops


def get_thumb(name, crops, thumb_h):
    key = normalize_name(name)
    if key in crops:
        return crops[key]
    return _make_placeholder(thumb_h)

# ── Deterministic per-speaker color ───────────────────────────────────────────

def speaker_color(name):
    h = abs(hash(normalize_name(name))) % 360
    s, v = 200, 220
    c = (s / 255.0) * (v / 255.0)
    x = c * (1 - abs(((h / 60.0) % 2) - 1))
    m = (v / 255.0) - c
    if   0   <= h < 60:  r_, g_, b_ = c, x, 0
    elif 60  <= h < 120: r_, g_, b_ = x, c, 0
    elif 120 <= h < 180: r_, g_, b_ = 0, c, x
    elif 180 <= h < 240: r_, g_, b_ = 0, x, c
    elif 240 <= h < 300: r_, g_, b_ = x, 0, c
    else:                r_, g_, b_ = c, 0, x
    return (int((b_ + m) * 255), int((g_ + m) * 255), int((r_ + m) * 255))

# ── Strip rendering ────────────────────────────────────────────────────────────

def _put_text_wrapped(img, text, x, y, max_w, font_scale, color, thickness=1):
    """Draw text, wrapping to a new line if it exceeds max_w."""
    words = text.split()
    line = ""
    line_h = int(cv2.getTextSize("A", FONT, font_scale, thickness)[0][1] * 1.6)
    for word in words:
        test = (line + " " + word).strip()
        (tw, _), _ = cv2.getTextSize(test, FONT, font_scale, thickness)
        if tw > max_w and line:
            cv2.putText(img, line, (x, y), FONT, font_scale, color, thickness, cv2.LINE_AA)
            y += line_h
            line = word
        else:
            line = test
    if line:
        cv2.putText(img, line, (x, y), FONT, font_scale, color, thickness, cv2.LINE_AA)


def build_strip(
    utterance,
    crops,
    strip_w,
    strip_h,
    thumb_h,
    thumb_pad,
):
    """Build the subtitle strip (numpy BGR image of shape [strip_h, strip_w, 3])."""
    strip = np.zeros((strip_h, strip_w, 3), dtype=np.uint8)

    if utterance is None:
        return strip

    speaker    = utterance.get("speaker", "")
    addressees = [a for a in utterance.get("addressees", []) if normalize_name(a) not in ("", "none")]
    text       = utterance.get("text", "").strip()

    thumb_w = thumb_h  # square thumbnails
    thumb_y = (strip_h - thumb_h) // 2  # vertically centered

    x_cursor = thumb_pad

    # ── Speaker thumbnail ──────────────────────────────────────────────────────
    spk_img   = get_thumb(speaker, crops, thumb_h)
    spk_color = speaker_color(speaker)

    # Colored border around speaker thumbnail
    border = 2
    cv2.rectangle(strip,
                  (x_cursor - border, thumb_y - border),
                  (x_cursor + thumb_w + border, thumb_y + thumb_h + border),
                  spk_color, border)
    strip[thumb_y:thumb_y + thumb_h, x_cursor:x_cursor + thumb_w] = spk_img

    x_cursor += thumb_w + thumb_pad

    # ── Arrow (only if there are addressees) ──────────────────────────────────
    if addressees:
        arrow_y = strip_h // 2
        cv2.arrowedLine(strip,
                        (x_cursor, arrow_y),
                        (x_cursor + ARROW_W, arrow_y),
                        (200, 200, 200), 2, tipLength=0.4)
        x_cursor += ARROW_W + thumb_pad

        # ── Addressee thumbnails ───────────────────────────────────────────────
        for addr in addressees:
            addr_img   = get_thumb(addr, crops, thumb_h)
            addr_color = speaker_color(addr)

            cv2.rectangle(strip,
                          (x_cursor - border, thumb_y - border),
                          (x_cursor + thumb_w + border, thumb_y + thumb_h + border),
                          addr_color, border)
            strip[thumb_y:thumb_y + thumb_h, x_cursor:x_cursor + thumb_w] = addr_img

            x_cursor += thumb_w + thumb_pad

    # ── Spoken text ───────────────────────────────────────────────────────────
    text_x    = x_cursor + thumb_pad
    text_y    = strip_h // 2 - 6
    max_text_w = strip_w - text_x - thumb_pad
    if max_text_w > 50 and text:
        _put_text_wrapped(strip, text, text_x, text_y, max_text_w,
                          FONT_SCALE_TEXT, (230, 230, 230), FONT_THICKNESS)

    return strip

# ── Main rendering pipeline ───────────────────────────────────────────────────

def render(video_path,
           preds,
           crops,
           output_path):

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_h  = height + STRIP_H
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name

    writer = cv2.VideoWriter(tmp_path, fourcc, fps, (width, out_h))

    try:
        frame_idx = 0
        for _ in tqdm(range(n_frames), desc="Rendering frames"):
            ok, frame = cap.read()
            if not ok:
                break

            t = frame_idx / fps

            # Find active utterance (first whose window covers t)
            active = None
            for utt in preds:
                if utt["start"] <= t < utt["end"]:
                    active = utt
                    break

            strip = build_strip(active, crops, width, STRIP_H, THUMB_H, THUMB_PAD)
            combined = np.vstack([frame, strip])
            writer.write(combined)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    # Mux original audio back in
    _mux_audio(tmp_path, video_path, output_path)
    os.remove(tmp_path)
    print(f"Saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize speaker/addressee predictions on video")
    parser.add_argument("--video", type=str, required=True, help="Path to the original video")
    parser.add_argument("--preds", type=str, required=True, help="Path to the resolved predictions JSON")
    parser.add_argument("--facecrop_dir", type=str, required=True, help="Directory containing face crop images (speaker_*.jpg)")
    parser.add_argument("--output", type=str, default=None, help="Output video path (default: <video_stem>_visualized.mp4)")
    args = parser.parse_args()

    if args.output is None:
        stem = Path(args.video).stem
        args.output = str(Path(args.video).parent / f"{stem}_visualized.mp4")

    with open(args.preds, "r") as f:
        preds = json.load(f)

    crops = load_face_crops(args.facecrop_dir, THUMB_H)
    print(f"Loaded {len(crops)} face crops: {sorted(crops.keys())}")

    render(args.video, preds, crops, args.output)


if __name__ == "__main__":
    main()
