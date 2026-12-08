# -*- coding: utf-8 -*-
"""
Extract TitaNet-Large utterance speaker embeddings and per-utterance audio metrics
(SNR proxy, speech ratio, RMS, ZCR).
"""

import os
import math
import subprocess
from pathlib import Path

import numpy as np
import torch

try:
    import soundfile as sf
except Exception:  # pragma: no cover
    sf = None

try:
    from scipy.io import wavfile as scipy_wavfile
except Exception:  # pragma: no cover
    scipy_wavfile = None

import nemo.collections.asr as nemo_asr

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# ----------------------------- Helpers -----------------------------

def _which_ffmpeg():
    from shutil import which
    p = which("ffmpeg")
    if p is None:
        raise RuntimeError("ffmpeg not found on PATH; please install it to process audio/video.")
    return p


def _ensure_wav(input_path, target_sr=16000, mono=True):
    _which_ffmpeg()
    base = os.path.splitext(os.path.basename(input_path))[0]
    out_dir = os.path.join(os.path.dirname(input_path), f"{base}_audio_tmp")
    os.makedirs(out_dir, exist_ok=True)
    wav_path = os.path.join(out_dir, f"{base}_{target_sr}{'_mono' if mono else ''}.wav")

    if os.path.exists(wav_path) and os.path.getsize(wav_path) > 0:
        return wav_path

    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-vn",
        "-ac", "1" if mono else "2",
        "-ar", str(target_sr),
        "-hide_banner", "-loglevel", "error",
        wav_path
    ]
    subprocess.run(cmd, check=True)
    return wav_path


def _fmt_time(secs):
    ms = int(round((secs - math.floor(secs)) * 1000))
    h = int(secs // 3600)
    m = int((secs % 3600) // 60)
    s = int(secs % 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _safe_filename(stem):
    keep = "-_.()[]{} "
    return "".join(ch if ch.isalnum() or ch in keep else "_" for ch in stem).strip().strip(".")


def _l2norm(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v) + 1e-12)
    return v / n


def _zero_crossing_rate(x):
    if x.size <= 1:
        return 0.0
    s = np.sign(x)
    return float(np.count_nonzero(np.diff(s))) / float(x.size - 1)


def _read_wav_mono(path):
    """
    Read a WAV file as (sr, mono float32 in [-1,1]).
    """
    if sf is not None:
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        # data already float32 in [-1,1] from soundfile
        return sr, data.astype(np.float32)

    if scipy_wavfile is not None:
        sr, data = scipy_wavfile.read(path)
        data = np.asarray(data)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if np.issubdtype(data.dtype, np.integer):
            maxv = np.iinfo(data.dtype).max
            data = data.astype(np.float32) / float(maxv)
        else:
            data = data.astype(np.float32)
        return sr, data

    # Fallback: wave module
    import wave, struct
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        s = w.readframes(n)
        # assume 16-bit PCM
        data = np.array(struct.unpack("<" + "h" * (len(s) // 2), s), dtype=np.float32)
        if ch > 1:
            data = data.reshape(-1, ch).mean(axis=1)
        data = data / 32768.0
    return sr, data.astype(np.float32)


def _short_time_energy(x, frame, hop):
    if x.size < frame:
        return np.array([], dtype=np.float32)
    n_frames = 1 + (x.size - frame) // hop
    E = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = x[i*hop : i*hop + frame]
        E[i] = float(np.mean(seg * seg))
    return E


def _metrics_from_segment(
    seg_path,
    start,
    end,
    start_padded,
    end_padded,
    sr_expect=None,
):
    """
    Compute per-utterance metrics using the *segment* WAV (which spans [start_padded, end_padded]).
    The utterance spans [start, end] inside this segment, so the context for SNR is simply the
    left and right margins (padded regions).

    Returns dict with: snr_proxy_db, speech_ratio, rms, zcr, overlap_ratio (0.0 placeholder).
    """
    try:
        sr, x = _read_wav_mono(seg_path)
    except Exception:
        return {"snr_proxy_db": None, "speech_ratio": None, "rms": None, "zcr": None, "overlap_ratio": 0.0}

    # Map absolute times to segment-relative sample indices
    seg_dur = end_padded - start_padded
    if seg_dur <= 0:
        return {"snr_proxy_db": None, "speech_ratio": None, "rms": None, "zcr": None, "overlap_ratio": 0.0}

    # Compute indices relative to segment start
    s_rel = int(round((start - start_padded) * sr))
    e_rel = int(round((end   - start_padded) * sr))
    s_rel = max(0, min(len(x)-1, s_rel))
    e_rel = max(s_rel+1, min(len(x), e_rel))

    utt = x[s_rel:e_rel]
    left_ctx  = x[:s_rel]
    right_ctx = x[e_rel:]
    ctx = np.concatenate([left_ctx, right_ctx]) if (left_ctx.size + right_ctx.size) > 0 else np.array([], dtype=np.float32)

    # RMS on utterance
    rms = float(np.sqrt(np.mean(utt * utt) + 1e-12))

    # SNR proxy
    E_utt = float(np.mean(utt * utt) + 1e-12)
    if ctx.size > 0:
        E_ctx = float(np.mean(ctx * ctx) + 1e-12)
        snr_db = 10.0 * math.log10(E_utt / E_ctx)
    else:
        snr_db = None  # no padded context

    # Speech ratio via short-time energy over the utterance signal
    frame = int(round(0.025 * sr))  # 25 ms
    hop   = int(round(0.010 * sr))  # 10 ms
    ste = _short_time_energy(utt, frame, hop)
    if ste.size == 0:
        speech_ratio = None
    else:
        thr = float(np.median(ste) + 0.5 * np.std(ste))
        speech_ratio = float(np.mean(ste > thr))

    # ZCR on utterance
    zcr = _zero_crossing_rate(utt)

    return {
        "snr_proxy_db": None if snr_db is None else float(snr_db),
        "speech_ratio": None if speech_ratio is None else float(min(1.0, max(0.0, speech_ratio))),
        "rms": float(rms),
        "zcr": float(zcr),
        "overlap_ratio": 0.0,
    }


def _extract_utterance_wavs_from_wav(
    wav_file,
    transcripts,
    out_dir,
    pad_seconds=0.15,
    sr=16000,
    mono=True,
):
    _which_ffmpeg()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use ffprobe for duration
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", wav_file],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, text=True
        )
        duration = float(res.stdout.strip())
    except Exception:
        # Fallback: don't enforce duration, let ffmpeg trim
        duration = None

    rows = []
    for it in transcripts:
        idx = int(it.get("index"))
        start = float(it.get("start", 0.0))
        end = float(it.get("end", 0.0))
        text = it.get("text", "")
        spk = it.get("speaker", "")

        s0 = max(0.0, start - pad_seconds)
        e0 = end + pad_seconds if duration is None else min(duration, end + pad_seconds)
        if e0 <= s0:
            e0 = s0 + 0.05  # ensure non-empty

        base = f"utt_{idx:04d}_{_safe_filename(spk or 'spk')}_{_fmt_time(start)}_{_fmt_time(end)}"
        seg_path = str(Path(out_dir) / f"{base}.wav")

        cmd = [
            "ffmpeg", "-y",
            "-i", wav_file,
            "-ss", f"{s0:.3f}",
            "-to", f"{e0:.3f}",
            "-ac", "1" if mono else "2",
            "-ar", str(sr),
            "-hide_banner", "-loglevel", "error",
            seg_path
        ]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError:
            cmd2 = [
                "ffmpeg", "-y",
                "-ss", f"{s0:.3f}",
                "-to", f"{e0:.3f}",
                "-i", wav_file,
                "-ac", "1" if mono else "2",
                "-ar", str(sr),
                "-hide_banner", "-loglevel", "error",
                seg_path
            ]
            subprocess.run(cmd2, check=True)

        rows.append({
            "index": idx,
            "speaker": spk,
            "start": start,
            "end": end,
            "start_padded": s0,
            "end_padded": e0,
            "text": text,
            "wav_path": seg_path,
            "sample_rate": sr,
            "mono": mono,
        })

    rows.sort(key=lambda r: r["index"])
    return rows


# ----------------------- Main extractor -----------------------

class TitanetAudioExtractor:
    def __init__(
        self,
        model_name="nvidia/speakerverification_en_titanet_large",
        device=None,
        pad_seconds=0.15,
        sample_rate=16000,
        mono=True,
        out_dir_root=None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.speaker_model = nemo_asr.models.EncDecSpeakerLabelModel.from_pretrained(model_name)
        self.speaker_model.to(self.device)
        self.speaker_model.eval()

        self.pad_seconds = float(pad_seconds)
        self.sample_rate = int(sample_rate)
        self.mono = bool(mono)
        self.out_dir_root = out_dir_root

    @torch.no_grad()
    def get_features_from_wav(self, wav_file):
        emb = self.speaker_model.get_embedding(wav_file)
        if emb.ndim == 2 and emb.shape[0] == 1:
            emb = emb[0]
        emb = emb.detach().cpu().float().numpy()
        return _l2norm(emb)

    def run(self, video_path, transcripts):
        wav_path = _ensure_wav(video_path, target_sr=self.sample_rate, mono=self.mono)

        v_stem = Path(video_path).stem
        out_dir = (Path(self.out_dir_root) if self.out_dir_root else Path(os.path.dirname(video_path))) / f"utterances_{v_stem}"
        out_dir.mkdir(parents=True, exist_ok=True)

        segments = _extract_utterance_wavs_from_wav(
            wav_file=wav_path,
            transcripts=transcripts,
            out_dir=out_dir,
            pad_seconds=self.pad_seconds,
            sr=self.sample_rate,
            mono=self.mono,
        )

        windows = []
        utter_feats = {}

        for seg in segments:
            emb = self.get_features_from_wav(seg["wav_path"])
            windows.append({
                "index": seg["index"],
                "speaker": seg["speaker"],
                "text": seg["text"],
                "start": float(seg["start"]),
                "end": float(seg["end"]),
                "start_padded": float(seg["start_padded"]),
                "end_padded": float(seg["end_padded"]),
                "embedding": emb.astype(np.float32),
                "wav_path": seg["wav_path"],
                "sample_rate": int(seg["sample_rate"]),
                "mono": bool(seg["mono"]),
                "frame_hop_sec": None,
                "type": "utterance",
            })

            # Metrics from the segment using padded margins as context
            m = _metrics_from_segment(
                seg_path=seg["wav_path"],
                start=seg["start"],
                end=seg["end"],
                start_padded=seg["start_padded"],
                end_padded=seg["end_padded"],
                sr_expect=self.sample_rate,
            )
            utter_feats[int(seg["index"])] = m

        return {"windows": windows, "utterance_audio_feats": utter_feats}


def get_audio_extractor_pipeline(
    batch_size=128,
    model_name="nvidia/speakerverification_en_titanet_large",
    device=None,
    pad_seconds=0.15,
    sample_rate=16000,
    mono=True,
    out_dir_root=None,
):
    _ = batch_size  # kept for API parity
    return TitanetAudioExtractor(
        model_name=model_name,
        device=device,
        pad_seconds=pad_seconds,
        sample_rate=sample_rate,
        mono=mono,
        out_dir_root=out_dir_root,
    )
