
import json, pickle, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def l2_normalize_np(x, axis=-1, eps=1e-12):
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + eps)

def _normalize_sid(s):
    """Normalize speaker IDs for robust equality ('speaker 3' == 'spk-3' -> 'speaker 3')."""
    if s is None:
        return None
    s = str(s).strip().lower().replace("_", " ").replace("-", " ")
    s = " ".join(s.split())
    import re
    m = re.search(r"(speaker|spk|s)\s*[:#-]*\s*(\d+)", s)
    if m:
        return f"speaker {int(m.group(2))}"
    return s

def _time_iou(a_start, a_end, b_start, b_end):
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter == 0.0:
        return 0.0
    dur_a = max(1e-6, a_end - a_start)
    dur_b = max(1e-6, b_end - b_start)
    return inter / max(1e-6, dur_a + dur_b - inter)

# tensorization
def tensorize_batch(batch_np, device):
    face   = torch.from_numpy(batch_np["face_emb"]).to(device)
    speech = torch.from_numpy(batch_np["speech_emb"]).to(device)
    labels = torch.from_numpy(batch_np["labels"]).to(device)
    amask  = batch_np.get("anchor_mask", None)
    if amask is not None: amask = torch.from_numpy(amask).to(device)

    # Defensive L2 (embeddings should already be normalized)
    face   = F.normalize(face, p=2, dim=1)
    speech = F.normalize(speech, p=2, dim=1)
    return face, speech, labels, amask