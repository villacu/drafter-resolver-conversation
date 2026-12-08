#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
python tag_speakers.py input.mp4 ./faces --backend insightface --out annotated.mp4
"""

import os
import sys
import glob
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
import subprocess

# ---------------------- ffmpeg muxing (audio preservation) ----------------------

try:
    import imageio_ffmpeg  # provided by imageio-ffmpeg in your env list
    _FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    _FFMPEG_BIN = "ffmpeg"  # fallback to PATH

def mux_audio_ffmpeg(video_noaudio,
                     audio_src,
                     output_path,
                     audio_bitrate="192k",
                     faststart=True):
    """
    Copy video from `video_noaudio` and audio from `audio_src` into `output_path`.
    Tries audio stream-copy first; falls back to AAC re-encode if needed.
    """
    def _run(cmd):
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    cmd = [
        _FFMPEG_BIN, "-y",
        "-i", video_noaudio,
        "-i", audio_src,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "copy", "-c:a", "copy",
        "-shortest"
    ]
    if faststart:
        cmd += ["-movflags", "+faststart"]
    cmd += [output_path]
    r = _run(cmd)
    if r.returncode == 0:
        return

    # Fallback: re-encode audio to AAC (widely compatible)
    cmd2 = [
        _FFMPEG_BIN, "-y",
        "-i", video_noaudio,
        "-i", audio_src,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", audio_bitrate, "-ar", "48000",
        "-shortest"
    ]
    if faststart:
        cmd2 += ["-movflags", "+faststart"]
    cmd2 += [output_path]
    r2 = _run(cmd2)
    if r2.returncode != 0:
        err = r2.stderr.decode("utf-8", "ignore")
        raise RuntimeError(f"ffmpeg failed to mux audio.\n{err}")

# ---------------------- Shared utils ----------------------

def deterministic_color(name):
    h = abs(hash(name)) % 360
    s, v = 200, 220
    c = (s / 255.0) * (v / 255.0)
    x = c * (1 - abs(((h / 60.0) % 2) - 1))
    m = (v / 255.0) - c
    if 0 <= h < 60:
        r_, g_, b_ = c, x, 0
    elif 60 <= h < 120:
        r_, g_, b_ = x, c, 0
    elif 120 <= h < 180:
        r_, g_, b_ = 0, c, x
    elif 180 <= h < 240:
        r_, g_, b_ = 0, x, c
    elif 240 <= h < 300:
        r_, g_, b_ = x, 0, c
    else:
        r_, g_, b_ = c, 0, x
    r = int((r_ + m) * 255); g = int((g_ + m) * 255); b = int((b_ + m) * 255)
    return (b, g, r)

def draw_label(frame, text, x, y, color,
               font_scale=0.5, thickness=1, pad=3):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    y_label = max(0, y - th - baseline - 2 * pad)
    x_label = max(0, min(x, frame.shape[1] - tw - 2 * pad))
    cv2.rectangle(frame,
                  (x_label, y_label),
                  (x_label + tw + 2 * pad, y_label + th + baseline + 2 * pad),
                  color, thickness=-1)
    brightness = 0.299*color[2] + 0.587*color[1] + 0.114*color[0]
    text_color = (0,0,0) if brightness > 150 else (255,255,255)
    cv2.putText(frame, text, (x_label + pad, y_label + th + pad - 1),
                font, font_scale, text_color, thickness, lineType=cv2.LINE_AA)

def cosine_similarities(vec, mat):
    return mat @ vec  # (N, D) @ (D,) -> (N,)

# ---------------------- CLIP backend (as before) ----------------------

class ClipImageEmbedder:
    def __init__(self, device=None, model_name="ViT-B/32"):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._use_openai_clip = False
        try:
            import clip
            self.clip = clip
            self.model, self.preprocess = self.clip.load(model_name, device=self.device)
            self._use_openai_clip = True
        except Exception:
            import open_clip
            self.open_clip = open_clip
            self.model, _, self.preprocess = self.open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="laion2b_s34b_b79k"
            )
            self.model = self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def embed_pil(self, img):
        img_input = self.preprocess(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model.encode_image(img_input)
        features = features.float()
        features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return features.squeeze(0).cpu().numpy().astype(np.float32)

def build_haar_face_detector():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError("Failed to load OpenCV Haar cascade.")
    return face_cascade

def detect_faces_haar(gray, detector,
                      scale_factor=1.1, min_neighbors=5, min_size=40):
    faces = detector.detectMultiScale(gray, scaleFactor=scale_factor,
                                      minNeighbors=min_neighbors,
                                      minSize=(min_size, min_size),
                                      flags=cv2.CASCADE_SCALE_IMAGE)
    return [(int(x), int(y), int(w), int(h)) for (x,y,w,h) in faces]

# ---------------------- InsightFace backend ----------------------

class InsightFaceEngine:
    """
    Wraps insightface FaceAnalysis for detection + ArcFace embeddings.
    """
    def __init__(self, model_name="buffalo_l", det_size=(640, 640), cpu_only=False):
        try:
            from insightface.app import FaceAnalysis
        except Exception as e:
            raise RuntimeError(
                "insightface is not installed. Run: pip install insightface (and optionally onnxruntime-gpu)"
            ) from e

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if not cpu_only else ["CPUExecutionProvider"]
        self.app = FaceAnalysis(name=model_name, providers=providers)
        ctx_id = 0 if (not cpu_only and torch.cuda.is_available()) else -1
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)

    def get_faces(self, frame_bgr):
        return self.app.get(frame_bgr)

    def embed_pil(self, img):
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        faces = self.get_faces(bgr)
        if not faces:
            return None
        f = max(faces, key=lambda z: (z.bbox[2]-z.bbox[0])*(z.bbox[3]-z.bbox[1]))
        return f.normed_embedding.astype(np.float32)

# ---------------------- ID embedding loaders ----------------------

def load_id_embeddings_clip(faces_dir, embedder,
                            detect_face_in_id, haar_detector=None, face_margin=0.15):
    id_to_emb = {}
    id_to_color = {}
    allowed_ext = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
    files = sorted([p for p in glob.glob(os.path.join(faces_dir, "*")) if p.lower().endswith(allowed_ext)])
    if not files:
        raise FileNotFoundError(f"No facecrop images found in: {faces_dir}")
    for p in files:
        sid = os.path.splitext(os.path.basename(p))[0]
        pil_img = Image.open(p).convert("RGB")
        if detect_face_in_id:
            np_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(np_img, cv2.COLOR_BGR2GRAY)
            faces = detect_faces_haar(gray, haar_detector) if haar_detector is not None else []
            if faces:
                x,y,w,h = max(faces, key=lambda b: b[2]*b[3])
                H,W = np_img.shape[:2]
                mx,my = int(w*face_margin), int(h*face_margin)
                x0,y0 = max(0, x-mx), max(0, y-my)
                x1,y1 = min(W, x+w+mx), min(H, y+h+my)
                np_crop = np_img[y0:y1, x0:x1]
                pil_img = Image.fromarray(cv2.cvtColor(np_crop, cv2.COLOR_BGR2RGB))
        emb = embedder.embed_pil(pil_img)
        id_to_emb[sid] = emb
        id_to_color[sid] = deterministic_color(sid)
    return id_to_emb, id_to_color

def load_id_embeddings_insightface(faces_dir, engine):
    id_to_emb = {}
    id_to_color = {}
    allowed_ext = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
    files = sorted([p for p in glob.glob(os.path.join(faces_dir, "*")) if p.lower().endswith(allowed_ext)])
    if not files:
        raise FileNotFoundError(f"No facecrop images found in: {faces_dir}")
    for p in files:
        sid = os.path.splitext(os.path.basename(p))[0]
        pil_img = Image.open(p).convert("RGB")
        emb = engine.embed_pil(pil_img)
        if emb is None:
            print(f"[warn] No face detected in ID crop: {p} (skipping)")
            continue
        id_to_emb[sid] = emb
        id_to_color[sid] = deterministic_color(sid)
    if not id_to_emb:
        raise RuntimeError("No valid speaker ID embeddings could be computed with InsightFace.")
    return id_to_emb, id_to_color

# ---------------------- Main annotation ----------------------

def annotate_video_with_speakers(
    video_path,
    faces_dir,
    output_path,
    backend="insightface",
    similarity_threshold=None,
    min_face=40,  # CLIP+Haar only
    face_margin=0.15,  # CLIP+Haar only
    detector_scale=1.1,  # CLIP+Haar only
    detector_min_neighbors=5,  # CLIP+Haar only
    font_scale=0.55,
    box_thickness=2,
    label_thickness=1,
    reencode_fourcc="mp4v",
    detect_face_in_id=False,  # CLIP only
    # InsightFace-specific:
    insight_model="buffalo_l",
    insight_det_size=(640, 640),
    insight_ref_det_size=(160, 160),
    insight_min_det_score=0.30,
    insight_cpu_only=False,
    # Audio:
    preserve_audio=True,
    audio_bitrate="192k",
):
    """
    If backend='insightface':
      - Uses InsightFace for detection+embeddings; default threshold=0.38 if unspecified.
    If backend='clip':
      - Uses Haar cascade for detection + CLIP embeddings; default threshold=0.32 if unspecified.

    Audio:
      - By default, writes a temp video-only MP4 and then muxes original audio into `output_path`.
      - Disable by setting preserve_audio=False.
    """
    assert backend in {"clip", "insightface"}
    if similarity_threshold is None:
        similarity_threshold = 0.38 if backend == "insightface" else 0.32

    # 1) Prepare backends + precompute ID embeddings
    if backend == "insightface":
        engine = InsightFaceEngine(model_name=insight_model, det_size=insight_det_size, cpu_only=insight_cpu_only)
        ref_engine = InsightFaceEngine(model_name=insight_model, det_size=insight_ref_det_size, cpu_only=insight_cpu_only)
        id_to_emb, id_to_color = load_id_embeddings_insightface(faces_dir, ref_engine)
    else:
        clip_embedder = ClipImageEmbedder()
        haar = build_haar_face_detector()
        id_to_emb, id_to_color = load_id_embeddings_clip(
            faces_dir, clip_embedder, detect_face_in_id=detect_face_in_id, haar_detector=haar, face_margin=face_margin
        )

    speaker_ids = list(id_to_emb.keys())
    id_matrix = np.stack([id_to_emb[s] for s in speaker_ids], axis=0).astype(np.float32)

    # 2) Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else None

    # Prepare output writer (to a temporary no-audio file if we preserve audio)
    if preserve_audio:
        tmp_noaudio = os.path.splitext(output_path)[0] + ".__noaudio__.mp4"
        target_video_path = tmp_noaudio
    else:
        target_video_path = output_path

    fourcc = cv2.VideoWriter_fourcc(*reencode_fourcc)
    out = cv2.VideoWriter(target_video_path, fourcc, fps, (width, height))
    if not out.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for: {target_video_path}")

    # 3) Frame loop
    pbar = tqdm(total=total_frames, desc="Annotating", unit="frame") if total_frames else None
    with torch.no_grad():
        if backend == "clip":
            haar = build_haar_face_detector()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if backend == "insightface":
                faces = engine.get_faces(frame)  # bgr
                for f in faces:
                    if getattr(f, "det_score", 1.0) < insight_min_det_score:
                        continue
                    x0, y0, x1, y1 = [int(v) for v in f.bbox]
                    emb = f.normed_embedding.astype(np.float32)
                    sims = cosine_similarities(emb, id_matrix)
                    best_idx = int(np.argmax(sims))
                    best_sim = float(sims[best_idx])
                    if best_sim >= similarity_threshold:
                        sid = speaker_ids[best_idx]
                        color = id_to_color[sid]
                        cv2.rectangle(frame, (x0, y0), (x1, y1), color, thickness=box_thickness)
                        draw_label(frame, sid, x0, y0, color, font_scale=font_scale, thickness=label_thickness)

            else:  # backend == "clip"
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                dets = detect_faces_haar(gray, haar, scale_factor=detector_scale,
                                         min_neighbors=detector_min_neighbors, min_size=min_face)
                for (x, y, w, h) in dets:
                    # margin crop for embedding
                    H, W = frame.shape[:2]
                    mx, my = int(w*face_margin), int(h*face_margin)
                    x0, y0 = max(0, x-mx), max(0, y-my)
                    x1, y1 = min(W, x+w+mx), min(H, y+h+my)
                    crop_pil = Image.fromarray(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
                    emb = clip_embedder.embed_pil(crop_pil)
                    sims = cosine_similarities(emb, id_matrix)
                    best_idx = int(np.argmax(sims))
                    best_sim = float(sims[best_idx])
                    if best_sim >= similarity_threshold:
                        sid = speaker_ids[best_idx]
                        color = id_to_color[sid]
                        cv2.rectangle(frame, (x, y), (x+w, y+h), color, thickness=box_thickness)
                        draw_label(frame, sid, x, y, color, font_scale=font_scale, thickness=label_thickness)

            out.write(frame)
            if pbar: pbar.update(1)

    if pbar: pbar.close()
    cap.release()
    out.release()

    # 4) Audio mux (default on)
    if preserve_audio:
        try:
            mux_audio_ffmpeg(target_video_path, video_path, output_path, audio_bitrate=audio_bitrate)
            try:
                os.remove(target_video_path)
            except Exception:
                pass
            print(f"Done. Wrote (with audio): {output_path}")
        except Exception as e:
            print(f"[warn] Audio mux failed ({e}); keeping silent video at: {target_video_path}")
            print("You can try manual muxing with ffmpeg as a fallback.")
    else:
        print(f"Done. Wrote (video-only): {output_path}")

    print("Speakers & colors:")
    for sid in speaker_ids:
        print(f"  {sid}: BGR{tuple(int(v) for v in id_to_color[sid])}")

# ---------------------- CLI ----------------------

def parse_args():
    ap = argparse.ArgumentParser(description="Annotate a video with speaker IDs using CLIP or InsightFace.")
    ap.add_argument("--video", type=str, help="Path to input video .mp4")
    ap.add_argument("--faces", type=str, help="Path to directory of facecrops")
    ap.add_argument("--output_dir", type=str, default=None, help="Output annotated .mp4 path")
    ap.add_argument("--backend", type=str, choices=["clip", "insightface"], default="insightface",
                    help="Embedding/detection backend")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Cosine similarity threshold [0..1]. Default: 0.38 (insightface) / 0.32 (clip)")

    # Styling
    ap.add_argument("--font-scale", type=float, default=0.55)
    ap.add_argument("--box-thickness", type=int, default=2)
    ap.add_argument("--label-thickness", type=int, default=1)
    ap.add_argument("--fourcc", type=str, default="mp4v")

    # CLIP+Haar options
    ap.add_argument("--min-face", type=int, default=40)
    ap.add_argument("--face-margin", type=float, default=0.15)
    ap.add_argument("--detector-scale", type=float, default=1.1)
    ap.add_argument("--detector-min-neighbors", type=int, default=5)
    ap.add_argument("--retrim-id-crops", action="store_true",
                    help="Re-detect face in each ID crop when using CLIP backend")

    # InsightFace options
    ap.add_argument("--insight-model", type=str, default="buffalo_l", help="Model pack (e.g., buffalo_l, antelopev2)")
    ap.add_argument("--insight-det-size", type=int, nargs=2, default=(640, 640), metavar=("W", "H"),
                    help="Detector input size for video frames (higher catches smaller faces; slower)")
    ap.add_argument("--insight-ref-det-size", type=int, nargs=2, default=(160, 160), metavar=("W", "H"),
                    help="Detector input size for reference face crops (smaller is better for close-up crops)")
    ap.add_argument("--insight-min-det-score", type=float, default=0.30, help="Min detection confidence")
    ap.add_argument("--insight-cpu-only", action="store_true", help="Force CPUExecutionProvider")

    # Audio options
    ap.add_argument("--no-audio", action="store_false",
                    help="Do not copy audio from the source video (leave result silent)")
    ap.add_argument("--audio-bitrate", type=str, default="192k",
                    help="If audio re-encode is needed, bitrate for AAC (e.g., 128k, 192k)")

    return ap.parse_args()

def main():
    args = parse_args()
    # get name from video filename
    name = Path(args.video).stem.replace(' ', '_')
    #final output dir is output_dir/name/name.mp4 if output_dir is specified, else current dir
    if args.output_dir:
        final_out = os.path.join(args.output_dir, name, f"{name}_bbox.mp4")
        os.makedirs(os.path.dirname(final_out), exist_ok=True)
    else:
        final_out = f"{name}_annotated.mp4"

    annotate_video_with_speakers(
        video_path=args.video,
        faces_dir=args.faces,
        output_path=final_out,
        backend=args.backend,
        similarity_threshold=args.threshold,
        min_face=args.min_face,
        face_margin=args.face_margin,
        detector_scale=args.detector_scale,
        detector_min_neighbors=args.detector_min_neighbors,
        font_scale=args.font_scale,
        box_thickness=args.box_thickness,
        label_thickness=args.label_thickness,
        reencode_fourcc=args.fourcc,
        detect_face_in_id=args.retrim_id_crops,
        insight_model=args.insight_model,
        insight_det_size=tuple(args.insight_det_size),
        insight_ref_det_size=tuple(args.insight_ref_det_size),
        insight_min_det_score=args.insight_min_det_score,
        insight_cpu_only=args.insight_cpu_only,
        # preserve_audio=not args.no_audio,
        preserve_audio=True,
        audio_bitrate=args.audio_bitrate,
    )

if __name__ == "__main__":
    main()
