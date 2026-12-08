'''
Functions for assigning speakers to utterances by merging matrices.
'''

import os
import sys
import json
from pathlib import Path

from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Project imports
from utils.utils import load_json, load_pickle, _normalize_sid,l2_normalize_np
from utils.model import UtteranceEncoder
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# for logging
VERBOSE = True

# --------------------------- Helpers ---------------------------

def normalize_spk(spk):
    # normalize speaker tag returned by proto vote function to the one in the gt transcripts
    return spk.lower().replace('_',' ')
    
def list_clip_ids(root):
    ids = []
    for d in sorted(root.iterdir()):
        if d.is_dir() and (d / "pack_features.pickle").is_file():
            ids.append(d.name)
    return ids

# below version is the one used for training/eval - assumes a certain directoru structure
def load_pack_tx(feature_root, dataset_root, clip_id):
    pack = load_pickle(feature_root / clip_id / "pack_features.pickle")
    tx   = load_json(dataset_root / clip_id / "processed_transcripts.json")
    return pack, tx

# this version loads from a generic path
def load_pack_tx_and_feats(feature_path, transcript_path):
    pack = load_pickle(feature_path)
    tx   = load_json(transcript_path)
    return pack, tx

def l2norm_rows(X, eps = 1e-12):
    n = np.linalg.norm(X, axis=1, keepdims=True) + eps
    return X / n

## useful for exracting features 
def build_eval_batch_from_inference_elements(pack, transcripts):
    """
    Like build_eval_batch_from_transcripts but uses pack['inference_elements'],
    which are already 1:1 aligned with transcripts by line_index
    """
    elements = pack["inference_elements"]
    li_to_el = {el["line_index"]: el for el in elements}

    # infer face_dim
    face_dim = None
    for el in elements:
        femb = el.get("face", {}).get("embedding", None)
        if femb is not None:
            face_dim = int(np.array(femb).shape[-1]); break
    if face_dim is None:
        sproto = pack.get("prototypes", {}).get("S_proto", {})
        if not sproto:
            raise ValueError("Cannot infer face_dim (no faces and no S_proto).")
        face_dim = int(np.array(next(iter(sproto.values()))).shape[-1])

    face, speech, gt_S = [], [], []
    for t in transcripts:
        t_idx = t.get("index")
        el = li_to_el.get(t_idx)
        if el is None:
            raise ValueError(f"No inference element found for transcript index={t_idx}.")

        femb = el["face"].get("embedding", None)
        face.append(np.zeros((face_dim,), np.float32) if femb is None else l2_normalize_np(femb))

        semb = el.get("speech", {}).get("embedding", None)
        if semb is None:
            raise ValueError(f"Missing speech embedding for line_index={t_idx}.")
        speech.append(l2_normalize_np(semb))
        gt_S.append(_normalize_sid(t.get("speaker")))

    return {
        "face_emb":    np.stack(face).astype(np.float32),
        "speech_emb":  np.stack(speech).astype(np.float32),
        "gt_speakers": np.array(gt_S, dtype=object),
    }

# ============================================================
# cluster to face assignment
# ============================================================

def uniform_sample(lst, k):
    n = len(lst)
    if k == 1:
        return [lst[0]]
    return [lst[round(i * (n-1) / (k-1))] for i in range(k)]

def assign_query_set_label(Q, anchors_dict, **kwargs):
    per_query_speakers, _, _ = assign_queries_to_speakers(Q, anchors_dict, **kwargs)
    counts = Counter(per_query_speakers)
    best_speaker = counts.most_common(1)[0][0]
    return str(best_speaker), counts
    
def assign_queries_to_speakers(Q, anchors_dict, use_confidence=True, top_k=None):
    """
    Q: (Nq, D) array of already L2-normalized query embeddings
    anchors_dict: {
        'speaker_1': {
            'anchors': np.ndarray of shape (Na1, D), rows already L2-normalized,
            'detector_conf': list/array of length Na1
        },
        'speaker_2': {...},
        ...
    }

    use_confidence: if False, treats all anchors equally
    top_k: if not None, per-query speaker score is based on
           the top_k most similar anchors (after weighting),
           which can reduce noise from low-sim anchors.

    Returns:
        per_query_speakers: np.ndarray of shape (Nq,) with speaker names
        per_query_scores:  np.ndarray of shape (Nq, Ns) in speaker order
        speaker_list:      list of speaker names in the columns of per_query_scores
    """
    Q = np.asarray(Q, dtype=np.float32)
    Nq, D = Q.shape

    speakers = list(anchors_dict.keys())
    Ns = len(speakers)

    # scores[q_idx, s_idx]
    per_query_scores = np.zeros((Nq, Ns), dtype=np.float32)

    for s_idx, speaker in enumerate(speakers):
        data = anchors_dict[speaker]
        A = np.asarray(data["anchors"], dtype=np.float32)   # (Na, D)
        Na = A.shape[0]

        if use_confidence:
            conf = np.asarray(
                data.get("detector_conf", np.ones(Na, dtype=np.float32)),
                dtype=np.float32
            )
            if conf.ndim != 1 or conf.shape[0] != Na:
                raise ValueError(f"detector_conf for {speaker} has wrong shape")
            w = conf / (conf.sum() + 1e-12)  # normalize to sum to 1
        else:
            w = np.ones(Na, dtype=np.float32) / float(Na)

        # Similarities: (Nq, Na)
        S = Q @ A.T  # cosine sims because rows already L2-normalized

        # Apply confidence weights to anchors
        S_weighted = S * w[None, :]  # broadcast (Nq, Na) * (1, Na)

        if top_k is not None and top_k < Na:
            # Take top_k anchors per query before averaging
            # sort descending along axis 1
            idx = np.argpartition(-S_weighted, top_k, axis=1)[:, :top_k]
            top_vals = np.take_along_axis(S_weighted, idx, axis=1)
            per_query_scores[:, s_idx] = top_vals.mean(axis=1)
        else:
            # Average across all anchors for that speaker
            per_query_scores[:, s_idx] = S_weighted.mean(axis=1)

    # For each query embedding, pick the best speaker
    best_indices = np.argmax(per_query_scores, axis=1)
    per_query_speakers = np.array([speakers[i] for i in best_indices])

    return per_query_speakers, per_query_scores, speakers

def assign_clusters_proto_vote_multi_anchor(
    labels, 
    pack, 
    batch_np,
    subsample_anchors_k = None,
):
    
    """
    Map cluster -> S via prototype voting in face space, using *all* visible faces per utterance.
    """
    S_proto = pack["prototypes"]["S_proto"]
    if not S_proto:
        raise ValueError("S_proto is empty; cannot map clusters to provided IDs.")

    # get anchors (different shots of the same speaker)
    # process anchors
    anchors = {}
    for spk,embs in pack['speaker_anchors'].items():
        if embs:
            if subsample_anchors_k is not None:
                subsample_anchors_k = min(len(embs),subsample_anchors_k)
                anchors[spk] = {'anchors':np.stack(uniform_sample(embs,subsample_anchors_k)), 'detector_conf':[1.0 for _ in range(len(embs))]} 
            else:
                anchors[spk] = {'anchors':np.stack(embs), 'detector_conf':[1.0 for _ in range(len(embs))]} 
    
    # Cluster -> votes over S
    labels = np.asarray(labels)
    uniq_clusters = np.unique(labels)
    
    cluster_to_S = {}

    for c in uniq_clusters:
        rows = np.where(labels == c)[0]
        
        if not len(rows):
            cluster_to_S[int(c)] = "UNK"
            continue
        
        Q = batch_np["face_emb"][rows]  # already L2-normalized by build_eval_batch_from_inference_elements
        best_speaker, counts = assign_query_set_label(Q, anchors, use_confidence=False, top_k=None)
        cluster_to_S[int(c)] = best_speaker
    
    # Expand to utterance-level predictions
    pred_S = np.array([cluster_to_S[int(lbl)] for lbl in labels], dtype=object)
    return pred_S, None

def pairwise_cosine_distance(X):
    X = X.astype(np.float32, copy=False)
    X = l2norm_rows(X)
    S = np.matmul(X, X.T)
    np.clip(S, -1.0, 1.0, out=S)
    D = 1.0 - S
    np.fill_diagonal(D, 0.0)
    return D

def load_fusion_model(ckpt_path, batch):
    """Load the scalar-gated UtteranceEncoder from a checkpoint file."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Fusion checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    cfg = ckpt.get("cfg", {}) if isinstance(ckpt, dict) else {}
    model_cfg = cfg.get("model", {})

    face_dim   = int(batch["face_emb"].shape[1])
    speech_dim = int(batch["speech_emb"].shape[1])

    model = UtteranceEncoder(
        face_dim=face_dim,
        speech_dim=speech_dim,
        hidden=int(model_cfg.get("hidden", 256)),
        out_dim=int(model_cfg.get("out_dim", 256)),
        dropout=float(model_cfg.get("dropout", 0.1)),
    ).to(device)

    clean = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean, strict=True)
    model.eval()
    return model

def compute_fused_embeddings(model, batch):
    face   = torch.from_numpy(batch["face_emb"]).to(device)
    speech = torch.from_numpy(batch["speech_emb"]).to(device)
    face   = F.normalize(face, p=2, dim=1)
    speech = F.normalize(speech, p=2, dim=1)
    with torch.no_grad():
        fused, *_ = model(face, speech)
        fused = F.normalize(fused, p=2, dim=1).cpu().numpy()
    return fused

# utilities to serialize predictions in transcript shape << TODO clean this
def _extract_first(d, keys, default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default

def _guess_tx_indices(batch, tx, B):
    """Try to find a mapping from batch rows → transcript rows."""
    cand_keys = ["tx_indices", "tx_index", "tx_idx", "line_index", "line_idx", "utt_to_tx", "tx_ptr"]
    for k in cand_keys:
        if k in batch:
            arr = np.asarray(batch[k]).reshape(-1)
            if arr.shape[0] == B:
                arr = arr.astype(int)
                # 1-based → 0-based if needed
                if arr.max() >= len(tx):
                    arr0 = arr - 1
                    if (arr0 >= 0).all() and arr0.max() < len(tx):
                        arr = arr0
                return arr.tolist()
    if len(tx) == B:
        return list(range(B))
    return None

def _build_pred_transcript(tx, batch, pred_S):
    """Return a list of dicts [{index, text, start, end, speaker}, ...] with len == len(pred_S)."""
    B = len(pred_S)
    tx_idx = _guess_tx_indices(batch, tx, B)

    records = []
    if tx_idx is not None:
        for i, j in enumerate(tx_idx):
            row = tx[j]
            idx   = _extract_first(row, ["index", "line_index", "id"], j + 1)
            text  = _extract_first(row, ["text", "sentence", "utterance"], "")
            start = _extract_first(row, ["start", "start_time", "ts"], None)
            end   = _extract_first(row, ["end", "end_time", "te"], None)
            rec = {
                "index": int(idx),
                "text":  text,
                "start": float(start) if start is not None else None,
                "end":   float(end) if end is not None else None,
                "speaker": normalize_spk(str(pred_S[i])),
            }
            records.append(rec)
        return records

    # Fallback: try to pull per-utterance fields from batch itself
    def _first_array(keys):
        for k in keys:
            if k in batch:
                arr = batch[k]
                if isinstance(arr, (list, np.ndarray)) and len(arr) == B:
                    return arr
        return None

    texts  = _first_array(["texts", "text", "utter_texts", "utter_text", "lines"])
    starts = _first_array(["start", "starts", "start_sec", "start_time"])
    ends   = _first_array(["end", "ends", "end_sec", "end_time"])

    for i in range(B):
        rec = {
            "index": int(i + 1),
            "text":  str(texts[i]) if texts is not None else "",
            "start": float(starts[i]) if starts is not None else None,
            "end":   float(ends[i]) if ends is not None else None,
            "speaker": normalize_spk(str(pred_S[i])),
        }
        records.append(rec)
    return records

# ============================================================
# Distances -> local-scaled mutual-kNN affinity
# ============================================================

def _mutual_knn_mask_from_distances(D, k):
    N = D.shape[0]
    k = max(1, min(k, N - 1))
    idx_sorted = np.argsort(D, axis=1)         # ascending
    knn = idx_sorted[:, 1:k+1]                 # skip self
    mask = np.zeros((N, N), dtype=bool)
    mask[np.arange(N)[:, None], knn] = True
    return np.logical_and(mask, mask.T)        # mutual

def _self_tuned_affinity(D, knn=3, eps=1e-12):
    """
    Self-tuning (local-scale) Gaussian similarities + mutual-kNN sparsification.
    Returns a row-stochastic S (N,N).
    """
    N = D.shape[0]
    k_eff = max(1, min(knn, N - 1))

    idx_sorted = np.argsort(D, axis=1)
    kth_idx = idx_sorted[:, k_eff] # index of k-th neighbor
    sigma = D[np.arange(N), kth_idx] + eps # local scale per node
    denom = np.outer(sigma, sigma) + eps

    K = np.exp(-(D**2) / denom)
    np.fill_diagonal(K, 0.0)

    mask = _mutual_knn_mask_from_distances(D, k_eff)
    A = K * mask
    A = 0.5 * (A + A.T)

    rowsum = A.sum(axis=1, keepdims=True)
    dead = (rowsum[:, 0] == 0)
    if dead.any():
        A[dead, :] = 0.0
        A[dead, dead] = 1.0
        rowsum = A.sum(axis=1, keepdims=True)

    return A / np.maximum(rowsum, eps)

#### BELOW IS USED TO ABLATE THE EFFECT OF VIEWS (replace in build_laplacian_sum_affinity fcn)

def _untuned_affinity(D, eps=1e-12):
    S = 1.0 - D  # cosine similarity from cosine distance
    np.fill_diagonal(S, 0.0)
    S = np.maximum(S, 0.0)
    rowsum = S.sum(axis=1, keepdims=True)
    return S / np.maximum(rowsum, eps)

def build_laplacian_sum_affinity(D_list, knn=3):
    '''
    This function builds the laplacian for spectral clustering 
    by (1) converting each distance matrix into a self-tuned affinity matrix, 
    then (2) averaging those affinities across views, 
    and finally (3) computing the normalized laplacian and eigenvalues/vectors.

    '''
    if not D_list:
        raise ValueError("Provide at least one distance matrix.")
    N = D_list[0].shape[0]
    if any(D.shape != (N, N) for D in D_list):
        raise ValueError("All distance matrices must share shape (N,N).")

    # self-tuning step
    S_views = [_self_tuned_affinity(D, knn=knn) for D in D_list]
    # S_views = [_untuned_affinity(D) for D in D_list] # to ablate the effect of self-tuning/local scaling

    S = sum(S_views) / len(S_views)
    S = 0.5 * (S + S.T) # enforce symmetry

    d = S.sum(axis=1)
    inv_sqrt = np.zeros_like(d)
    inv_sqrt[d > 0] = 1.0 / np.sqrt(d[d > 0])
    # Normalized Laplacian: L = I - D^{-1/2} S D^{-1/2}
    L = np.eye(N) - (inv_sqrt[:, None] * S * inv_sqrt[None, :])

    # compute eigenvalues w/ smallest ones first
    w, v = np.linalg.eigh(L)
    order = np.argsort(w)
    return {"S": S, "L": L, "evals": w[order], "evecs": v[:, order]}

# ============================================================
# Spectral clustering + K selection metrics
# ============================================================

def _spectral_embed(evecs, k):
    X = evecs[:, :k]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms

def _kmeans_labels(X, k, random_state=0):
    return KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(X)


# ============================================================
# main funciton below
# ============================================================

def sweep_k_laplacian_sum(
    D_list,
    k_range=None,
    random_state=0, # for k-means reproducibility
):
    '''
    Self-tuning + spectral clustering.
    Sweeps over different number of clusters and knn (for self-tuning)
    The final optimal configuration is decided by silhouette score in the fused features Z.
    Returns a list of proposals with different (k, knn) configs:
    [
        {"labels": np.ndarray of shape (N,), "k": int, "knn": int},
        ...
    ]
    '''
    N = D_list[0].shape[0]
    minK, maxK = int(k_range[0]), int(k_range[1])
    minK = max(2, minK)
    maxK = min(N - 1, maxK)
    K_grid = list(range(minK, maxK + 1))
    proposals = []
    KNN_RANGE = (8, 9, 10, 11, 12, 13, 14, 15, 16) # possible values for k-nearest neighbor in self tuned affinity construction
    for knn in KNN_RANGE:
        # get fused affinity mtx
        fused = build_laplacian_sum_affinity(D_list, knn=knn)
        evecs = fused["evecs"]
        labels_list = []

        # iterate over number of clusters [k,2k]
        for i, K in enumerate(K_grid):
            X = _spectral_embed(evecs, K)
            labs = _kmeans_labels(X, K, random_state)
            labels_list.append(labs)
            proposals.append({
                "labels": labels_list[i],
                "k": int(K),
                "knn": int(knn),
            })

    return proposals 


def compute_global_accuracy_from_transcripts(pred_S, gt_S):
    pred_S = np.asarray([_normalize_sid(s) for s in pred_S], dtype=object)
    gt_S   = np.asarray([_normalize_sid(s) for s in gt_S], dtype=object)
    total = pred_S.shape[0]
    correct = int(np.sum(pred_S == gt_S))
    return float(correct), int(total), float(correct) / max(1, total)