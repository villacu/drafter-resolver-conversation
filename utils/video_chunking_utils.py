'''
Utility functions for video chunking.
'''

import os, subprocess, tempfile
from pathlib import Path

def extract_window_clip(
    video_path,
    T,
    delta,
    out_dir = None,
    accurate = False):
    start = max(0.0, T - delta)
    dur = 2.0 * delta

    if out_dir is None:
        out_dir = tempfile.gettempdir()
    os.makedirs(out_dir, exist_ok=True)

    out_path = str(Path(out_dir) / f"{Path(video_path).stem}_{start:.3f}_{dur:.3f}{'_acc' if accurate else ''}.mp4")
    if os.path.exists(out_path):
        return out_path  # simple cache

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-ss", f"{start:.3f}", "-i", video_path, "-t", f"{dur:.3f}"]

    if accurate:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-c:a", "aac", "-b:a", "128k"]
    else:
        cmd += ["-c", "copy", "-avoid_negative_ts", "1"]

    cmd += ["-movflags", "+faststart", out_path]

    subprocess.run(cmd, check=True)
    return out_path

def delete_clip(path):
    """To clean things after use."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass

def keep_utterances_in_window(utterances, T, delta):
    """
    Keep utterances overlapping [T-delta, T+delta], clip to the window,
    and shift times so window start is 0.0.
    """
    w0 = max(0.0, T - delta)
    w1 = T + delta

    out = []
    for u in utterances:
        if 'start' in u.keys() and 'end' in u.keys():
            s, e = float(u["start"]), float(u["end"])
        else:
            s, e = float(u["start_time"]), float(u["end_time"])

        # no overlap
        if e <= w0 or s >= w1:
            continue

        # clip to window then shift
        s2 = max(s, w0) - w0
        e2 = min(e, w1) - w0

        v = dict(u)
        if 'start' in u.keys() and 'end' in u.keys():
            v["start"] = s2
            v["end"] = e2
        else:
            v["start_time"] = s2
            v["end_time"] = e2
        out.append(v)

    return out