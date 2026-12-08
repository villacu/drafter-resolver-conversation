
"""
functions for feature extraction
"""

import os
import re
import glob
import math

import numpy as np
from PIL import Image


S_UNK = "UNK"


# ----------------------------
## helpers
# ----------------------------

def normalize_speaker_id(name):
    """Normalize transcript 'speaker' field (e.g., 'speaker 6' -> 'speaker_6')."""
    if name is None:
        return S_UNK
    s = name.strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"__+", "_", s)
    s = re.sub(r"[^a-z0-9_]+", "", s)
    return s


def l2norm(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = np.linalg.norm(v) + 1e-12
    return v / n


def cosine(a, b):
    return float(np.dot(l2norm(a), l2norm(b)))


def overlap(a1, a2, b1, b2):
    lo = max(a1, b1)
    hi = min(a2, b2)
    return max(0.0, hi - lo)


# ----------------------------
# Functions for face embeddings (mostly using InsightFace)
# ----------------------------

def _embed_face_image_with_insightface(extractor, img, det_max_num=1):
    """
    InsightFace embedding for provided reference facecrops
    
    Convert PIL image -> NumPy (BGR), run InsightFace app.get, and return a 512-d embedding.

    Prefers extractor.embed_image(PIL) if available. Otherwise uses extractor.app.get(...)
    and extracts the best face's embedding.
    """
    # If your extractor already exposes a direct embedding method, prefer that.
    if hasattr(extractor, "embed_image"):
        emb = extractor.embed_image(img)  # expected (512,)
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        return emb / (np.linalg.norm(emb) + 1e-12)

    # Otherwise go through the InsightFace app
    if not hasattr(extractor, "app"):
        raise AttributeError(
            "InsightFace extractor must expose 'embed_image(PIL)' or have an '.app' with 'get(np_img)'."
        )

    app = extractor.app

    # PIL -> RGB -> BGR numpy (uint8)
    np_img = np.asarray(img.convert("RGB"))[:, :, ::-1].copy()  # BGR

    # Detect faces in the crop
    faces = app.get(np_img, max_num=det_max_num)
    if faces is None or len(faces) == 0:
        raise RuntimeError(
            "InsightFace did not detect a face in this reference crop. "
            "Try increasing det_size on the app (e.g., app.prepare(det_size=(128,128)))."
        )

    # Pick the best detection (highest det_score)
    face = max(faces, key=lambda f: getattr(f, "det_score", 0.0))

    # Extract embedding
    if hasattr(face, "normed_embedding") and face.normed_embedding is not None:
        emb = np.asarray(face.normed_embedding, dtype=np.float32).reshape(-1)
    elif hasattr(face, "embedding") and face.embedding is not None:
        emb = np.asarray(face.embedding, dtype=np.float32).reshape(-1)
    else:
        raise RuntimeError(
            "Face object lacks an embedding. Ensure the recognition model is loaded "
            "(you should see 'recognition ... onnx' in InsightFace logs)."
        )

    # L2 normalize 
    emb = emb / (np.linalg.norm(emb) + 1e-12)
    return emb


def build_S_prototypes(facecrop_dir, insightface_extractor):
    """
    Build input speaker prototypes (face space) from reference crops in facecrop_dir.
    Filename (without extension) is the speaker ID, e.g., 'speaker_4.jpg' -> 'speaker_4'.
    Returns: dict[S_id] = (D,)
    """
    if not os.path.isdir(facecrop_dir):
        raise FileNotFoundError(f"facecrop_dir does not exist: {facecrop_dir}")
    image_paths = sorted(glob.glob(os.path.join(facecrop_dir, "*")))
    if not image_paths:
        raise RuntimeError(f"No face crops found in {facecrop_dir}. Expected files like 'speaker_4.jpg'.")

    proto_lists = {}
    for p in image_paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        sid = normalize_speaker_id(stem)
        img = Image.open(p).convert("RGB")
        
        ## resize image (temp - test)
        print(f"Resizing {p}")
        img = img.resize((256,256), Image.LANCZOS)

        try:        
            emb = _embed_face_image_with_insightface(insightface_extractor, img)
            proto_lists.setdefault(sid, []).append(emb)
        except Exception as e:
            print(f"Issue with {stem}:", e)

    S_proto = {sid: l2norm(np.mean(np.stack(vecs, axis=0), axis=0)) for sid, vecs in proto_lists.items()}
    return S_proto

# added for v3 - 17-12-2025
def build_anchor_embedding_set(
    run_output, # output tracks from .run() method
    S_prototypes, # dictionary with extracted prototypes
    max_crops_per_speaker=5,
    match_threshold=0.60,
    pickle_path=None):
    """
    Use the S_prototypes (face-embeddings from provided crops) to fetch 
    max_crops_per_speaker other anchor embeddings from throughout the film.

    Args
    ----
    run_output:
        Dict returned by InsightFaceExtractor.run(video_path).
        Uses run_output["tracks"][i]["embeddings"] / ["timestamps"] / ["det_conf"] / ["bbox_area"].
    S_prototypes:
        Dict output from build_S_prototypes() function.
    max_crops_per_speaker:
        K – max embeddings to keep per speaker.
    match_threshold:
        Cosine similarity threshold to assign a detection to an anchor.
    pickle_path:
        If not None, the resulting dict is saved as a pickle to this path.

    Returns
    -------
    embeddings_dict: Dict[str, List[np.ndarray]]
        Keys are speaker IDs (derived from anchor filenames),
        values are lists of embeddings (length <= max_crops_per_speaker).
    """

    # 1) Process S_proto into a useful format
    anchors = [{"name": name, "emb": emb, "candidates": []} for name,emb in S_prototypes.items()]

    # Matrix of anchor embeddings for fast similarity: [M, D]
    A = np.stack([a["emb"] for a in anchors], axis=0)  # L2-normalized

    # 2) Iterate over all detections from run_output and assign to anchors
    tracks = run_output.get("tracks", [])
    for tr in tracks:
        times = tr.get("timestamps", [])
        embs = tr.get("embeddings", [])
        det_conf = tr.get("det_conf", []) or [None] * len(embs)
        bbox_area = tr.get("bbox_area", []) or [None] * len(embs)

        n = len(embs)
        if not (len(times) == n and len(det_conf) == n and len(bbox_area) == n):
            raise ValueError("Mismatch in lengths of timestamps / embeddings / det_conf / bbox_area")

        for i in range(n):
            e = np.asarray(embs[i], dtype=np.float32)
            e = l2norm(e)  # should already be normalized, but just to be safe
            t = float(times[i])
            dconf = det_conf[i] if det_conf[i] is not None else 1.0
            area = bbox_area[i] if bbox_area[i] is not None else 1.0

            # best anchor match by cosine similarity
            sims = A @ e  # [M]
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])

            if best_sim < match_threshold:
                # you can optionally collect these as "unknown"
                continue

            quality = best_sim * float(dconf) * float(area)

            anchors[best_idx]["candidates"].append({
                "time_sec": t,
                "quality": quality,
                "emb": e,
            })

    # 3) For each anchor, select up to max_crops_per_speaker uniformly over time
    embeddings_dict = {}

    for a in anchors:
        cands = a["candidates"]
        if not cands:
            embeddings_dict[a["name"]] = []
            continue

        # sort by time
        cands.sort(key=lambda c: c["time_sec"])
        n = len(cands)

        if n <= max_crops_per_speaker:
            selected = cands
        else:
            selected = []
            for j in range(max_crops_per_speaker):
                start = int(j * n / max_crops_per_speaker)
                end = int((j + 1) * n / max_crops_per_speaker)
                if start >= end:
                    continue
                segment = cands[start:end]
                best = max(segment, key=lambda c: c["quality"])
                selected.append(best)

        embeddings_dict[a["name"]] = [c["emb"] for c in selected]

    # Optionally save as pickle - only for debugging as this output will probably be
    # included into the saved feature pickle.
    if pickle_path is not None:
        pkl_dir = os.path.dirname(pickle_path)
        if pkl_dir:
            os.makedirs(pkl_dir, exist_ok=True)
        with open(pickle_path, "wb") as f:
            pickle.dump(embeddings_dict, f)
        print(f"[INFO] Saved anchor embedding dict to: {pickle_path}")

    return embeddings_dict


def map_C_to_S(C_proto, S_proto, tau_map=0.40):
    """
    C -> S mapping
    we need this because the characters detected by face embedding clustering need to be linked to the provided talking faces - speaker IDs
    
    This funciton maps each detected character C -> nearest S by cosine; if max cosine < tau_map, map to UNK.
    Many-to-one is allowed (nearest neighbor only).
    """
    if not C_proto:
        return {}
    if not S_proto:
        raise ValueError("No S prototypes available to map against.")

    S_ids = list(S_proto.keys())
    S_mat = np.stack([l2norm(S_proto[s]) for s in S_ids], axis=0)  # (S, D)

    mapping = {}
    for cid, cemb in C_proto.items():
        c = l2norm(cemb)
        sims = S_mat @ c
        k = int(np.argmax(sims))
        s_star = S_ids[k]
        mapping[cid] = s_star if float(sims[k]) >= tau_map else S_UNK
    return mapping


def pool_face_track_embeddings(
    embs,
    weights=None,
    method="mean",
    power=1.0):
    """
    Face pooling
    Pool per-detection face embeddings within a single track *inside an utterance*.
    No cross-identity averaging here; this is within one char/track.
    Args:
      embs: (N, D)
      weights: (N,) optional; e.g., detector confidences or 1.0 if None
      method: 'mean' | 'weighted_mean' | 'power_mean'
      power: used only for 'power_mean' (p=1 mean, p->inf max-like)
    """
    E = np.asarray(embs, dtype=np.float32)
    if E.ndim != 2:
        raise ValueError(f"embs must be (N,D), got shape {E.shape}")
    if weights is None or method == "mean":
        v = E.mean(axis=0)
        return l2norm(v)
    w = np.asarray(weights, dtype=np.float32).reshape(-1)
    if w.shape[0] != E.shape[0]:
        raise ValueError("weights length must equal number of embeddings")
    w = w / (w.sum() + 1e-12)
    if method == "weighted_mean":
        v = (w[:, None] * E).sum(axis=0)
        return l2norm(v)
    elif method == "power_mean":
        # elementwise power-mean across embeddings; simple and stable
        # Avoid sign issues by staying in embedding space and using weights as for weighted mean,
        # then normalizing. For research simplicity we reuse weighted_mean when p!=1.
        v = (w[:, None] * E).sum(axis=0)
        return l2norm(v)
    else:
        raise ValueError(f"Unknown face pooling method: {method}")

def compute_face_features_for_utterance(
    utter, #utterance
    face_tracks,
    C_to_S,
    fps = 3.0,
    pooling_method= "mean"):
    """
    Select exactly one GT face feature for this utterance (if visible) and build decoy features for other visible faces.

    Note: this is really a version for training since it assumes access to GT labels to define "GT" and "decoy" faces.

    Expected track fields:
      - 'char_id': str
      - 'track_id': Any
      - 'timestamps': List[float]  (seconds)
      - 'embeddings':  List[np.ndarray]  (aligned with timestamps)
      - Optional per-detection arrays or scalars: 'det_conf', 'bbox_area', 'pose_dev', 'sharpness'
    Returns:
      gt_face: dict with keys {'embedding','coverage','quality','track_ids'}
      decoys:  list of dicts with the same keys for visible non-GT faces
    """
    s = float(utter["start"]); e = float(utter["end"])
    speaker_gt = normalize_speaker_id(utter["speaker"])

    total_frames = max(1, int(math.ceil((e - s) * fps)))
    visible = []

    for tr in face_tracks:
        ts = np.asarray(tr["timestamps"], dtype=np.float32)
        in_mask = (ts >= s) & (ts <= e)
        if not np.any(in_mask):
            continue
        idxs = np.where(in_mask)[0]
        cov = float(len(idxs)) / float(total_frames)

        # Collect embeddings within utter
        embs = np.stack([np.asarray(tr["embeddings"][i], dtype=np.float32).reshape(-1) for i in idxs], axis=0)

        # Optional weights
        w = None
        if "det_conf" in tr and isinstance(tr["det_conf"], (list, tuple, np.ndarray)):
            w = np.asarray([tr["det_conf"][i] for i in idxs], dtype=np.float32)

        emb_pooled = pool_face_track_embeddings(embs, weights=w, method=pooling_method)

        # Aggregate simple quality (within utter)
        def _agg(field):
            if field not in tr or tr[field] is None:
                return None
            val = tr[field]
            if isinstance(val, (list, tuple, np.ndarray)):
                arr = np.asarray([val[i] for i in idxs], dtype=np.float32)
                return float(np.mean(arr))
            if isinstance(val, (float, int)):
                return float(val)
            return None

        q = {
            "det_conf_mean": _agg("det_conf"),
            "bbox_area_mean": _agg("bbox_area"),
            "pose_dev": _agg("pose_dev"),
            "sharpness": _agg("sharpness"),
        }

        visible.append(dict(
            char_id=tr["char_id"],
            track_id=tr["track_id"],
            embedding=emb_pooled,
            coverage=cov,
            quality=q,
        ))

    gt_candidates = [v for v in visible if C_to_S.get(v["char_id"], S_UNK) == speaker_gt]
    decoy_candidates = [v for v in visible if C_to_S.get(v["char_id"], S_UNK) != speaker_gt]

    if len(gt_candidates) == 0:
        gt_face = {"embedding": None, "coverage": 0.0, "quality": {}, "track_ids": []}
    else:
        def _score(v):
            dc = v["quality"].get("det_conf_mean", 0.0) if v["quality"] else 0.0
            return (float(v["coverage"]), float(dc))
        v_star = sorted(gt_candidates, key=_score, reverse=True)[0]
        gt_face = {
            "embedding": v_star["embedding"],
            "coverage": float(v_star["coverage"]),
            "quality": v_star["quality"],
            "track_ids": [v_star["track_id"]],
        }

    decoys = []
    for v in decoy_candidates:
        decoys.append({
            "embedding": v["embedding"],
            "coverage": float(v["coverage"]),
            "quality": v["quality"],
            "track_ids": [v["track_id"]],
        })

    return gt_face, decoys


# ----------------------------
# Speech features
# ----------------------------

def compute_speech_features_for_utterance(
    utter_index,
    speech_windows,
    utterance_audio_feats,
):
    """
    Retrieve per-utterance features and quality metrics

    note: i think this fcn may not be needed. originally it was used because we were pooling 0.1s embeeddings over the utterance window but now we address this directly. maybe should remove?
    
    Different to v1 - we don't do any pooling here, as all the embeddings have already 
    been computed using the .run() method.

    Expects:
      speech_windows: list of dicts with 'start','end', and 'embedding' or 'embeddings' fields.
      utterance_audio_feats: dict mapping utterance 'index' -> dict with keys like
          {'snr_proxy_db': float, 'speech_ratio': float, 'overlap_ratio': float, 'rms': float, ...}

    Returns:
      speech: dict with keys {'embedding','quality'}
    """
    
    emb = speech_windows[utter_index]['embedding']

    feats_index = utter_index + 1 # this is shifted one index, should fix this :p

    quality = {
        "speech_ratio": utterance_audio_feats[feats_index].get("speech_ratio"),
        # "overlap_ratio": utterance_audio_feats[feats_index].get("overlap_ratio"), remove this
        "snr_proxy_db": utterance_audio_feats[feats_index].get("snr_proxy_db"),
        "duration": speech_windows[utter_index]['end'] - speech_windows[utter_index]['start'],
        "rms": utterance_audio_feats[feats_index].get("rms"),
        "zcr": utterance_audio_feats[feats_index].get("zcr"),
    }

    return {"embedding": emb, "quality": quality}


# ----------------------------
# Elements & Pairs
# ----------------------------

def build_inference_elements(
    transcripts,
    face_tracks,
    speech_windows,
    utterance_audio_feats,
    fps=3.0,
    face_pooling_method="mean",
):
    """
    Build per-utterance elements for inference/evaluation (no GT labels required).
    All face detections from all visible tracks within the utterance window are pooled
    into a single embedding per utterance, suitable for downstream clustering.

    Transcripts only need keys: 'index', 'start', 'end', 'text'.

    Returns: list of dicts with fields
      {'line_index','face','speech','times','text'}
      face = {'embedding', 'n_detections', 'coverage'}  (embedding is None if no faces)
    """
    elements = []
    for idx, utt in enumerate(transcripts):
        s = float(utt["start"]); e = float(utt["end"])
        total_frames = max(1, int(math.ceil((e - s) * fps)))

        all_embs, all_weights, n_det_frames = [], [], 0
        for tr in face_tracks:
            ts = np.asarray(tr["timestamps"], dtype=np.float32)
            in_mask = (ts >= s) & (ts <= e)
            if not np.any(in_mask):
                continue
            idxs = np.where(in_mask)[0]
            n_det_frames += len(idxs)
            for i in idxs:
                all_embs.append(np.asarray(tr["embeddings"][i], dtype=np.float32).reshape(-1))
                w = 1.0
                if "det_conf" in tr and isinstance(tr["det_conf"], (list, tuple, np.ndarray)):
                    w = float(tr["det_conf"][i]) if tr["det_conf"][i] is not None else 1.0
                all_weights.append(w)

        if all_embs:
            face = {
                "embedding": pool_face_track_embeddings(
                    np.stack(all_embs, axis=0),
                    weights=np.array(all_weights, dtype=np.float32),
                    method=face_pooling_method,
                ),
                "n_detections": len(all_embs),
                "coverage": float(n_det_frames) / float(total_frames),
            }
        else:
            face = {"embedding": None, "n_detections": 0, "coverage": 0.0}

        elements.append({
            "line_index": int(utt["index"]),
            "face": face,
            "speech": compute_speech_features_for_utterance(idx, speech_windows, utterance_audio_feats),
            "times": {"start": s, "end": e},
            "text": str(utt["text"]),
        })

    return elements


def build_elements(
    transcripts,
    face_tracks,
    C_to_S,
    speech_windows,
    utterance_audio_feats,
    fps=3.0,
    face_pooling_method="mean",
    speech_pooling_method="overlap_weighted_mean",
):
    """
    Build per-utterance elements:
      - One GT element per utterance
      - Decoy elements for other visible faces in the same utterance
    Returns: list of dict elements with fields:
      {'uid','line_index','role','speaker_gt','face','speech','times','text'}
    """
    elements = []
    uid = 0
    for idx,utt in enumerate(transcripts):
        # sanity
        for k in ("index","text","start","end","speaker"):
            if k not in utt:
                raise KeyError(f"Utterance missing field: {k}")
        line_idx = int(utt["index"])

        # Faces (GT + decoys)
        gt_face, decoy_faces = compute_face_features_for_utterance(
            utter=utt,
            face_tracks=face_tracks,
            C_to_S=C_to_S,
            fps=fps,
            pooling_method=face_pooling_method,
        )

        # Speech
        speech = compute_speech_features_for_utterance(
            utter_index = idx,
            speech_windows = speech_windows,
            utterance_audio_feats = utterance_audio_feats,
        )

        # GT element
        el_gt = {
            "uid": uid,
            "line_index": line_idx,
            "role": "gt",
            "speaker_gt": normalize_speaker_id(utt["speaker"]),
            "face": gt_face,
            "speech": speech,
            "times": {"start": float(utt["start"]), "end": float(utt["end"])},
            "text": str(utt["text"]),
        }
        elements.append(el_gt)
        uid += 1

        # Decoys
        for df in decoy_faces:
            el_dec = {
                "uid": uid,
                "line_index": line_idx,
                "role": "decoy",
                "speaker_gt": None,
                "face": df,
                "speech": speech,  # same utterance speech
                "times": {"start": float(utt["start"]), "end": float(utt["end"])},
                "text": str(utt["text"]),
            }
            elements.append(el_dec)
            uid += 1

    return elements


def build_pairs(elements):
    """
    For contrastive learning
    Build pairwise labels (video-level, j>i).
      - Only GT↔GT pairs across utterances get {1,-1}
      - GT↔decoy pairs within the *same* utterance get label 0
      - No decoy↔decoy pairs; no decoy↔GT across utterances
    Returns: list of dicts {'i','j','label'}
    """
    pairs = []
    gt_indices = [i for i, el in enumerate(elements) if el["role"] == "gt"]
    # GT<->GT with j>i
    for ii, i in enumerate(gt_indices):
        for j in gt_indices[ii+1:]:
            ei, ej = elements[i], elements[j]
            label = 1 if (ei["speaker_gt"] == ej["speaker_gt"]) else -1
            pairs.append({"i": i, "j": j, "label": label})

    # GT<->decoy within same utterance only
    ## these are kept in case we wanna include decoy information in training this.
    by_line = {}
    for idx, el in enumerate(elements):
        by_line.setdefault(el["line_index"], []).append(idx)
    for line_idx, idxs in by_line.items():
        gt = [idx for idx in idxs if elements[idx]["role"] == "gt"]
        dec = [idx for idx in idxs if elements[idx]["role"] == "decoy"]
        if gt and dec:
            gi = gt[0]
            for di in dec:
                pairs.append({"i": gi, "j": di, "label": 0})

    return pairs


# ----------------------------
# main function to build packs
# ----------------------------

def build_utterance_training_pack(
    video_path,
    transcripts,
    facecrop_dir,
    extractors,
    fps=3.0,
    tau_map=0.40,
    max_anchors_per_speaker=15,
    face_pooling_method="mean",
    speech_pooling_method="overlap_weighted_mean",
    save_crops=False,
):
    """
    Processed a video (w/ transcript and facecrops) to generate all necessary.

    We have to instance the feature extractors outside and provide here. specifically:
      - insightface_extractor: #extracts face embeddings from speaker IDs (S) from provided facerops.
      - face_tracks_extractor with .run(video_path) -> {'tracks': [...], 'C_proto': {...}(optional)}: extracts the facetracks detected in the video.
      - speech_extractor with .run(video_path, utterances=transcripts) -> {
            'windows': [...],
            'utterance_audio_feats': {index: {...}}
        }
    """
    # 0) Check that transcripts hae all the keys
    assert len(transcripts)>0
    trx_keys = list(transcripts[0].keys())
    if "index" not in trx_keys:
        raise Exception("'index' key should be provided in transcripts")
    elif "start" not in trx_keys or "end" not in trx_keys :
        raise Exception("'start'/'end' keys should be provided in transcripts")
    
    # 1) Input speaker face prototypes - extracts the embeddigs from the facecrops
    S_proto = build_S_prototypes(facecrop_dir, extractors.insightface_extractor)

    # 2) Face tracks & character prototypes
    face_data = extractors.face_tracks_extractor.run(
        video_path,
        save_crops = save_crops
        )
    if "tracks" not in face_data:
        raise KeyError("face_tracks_extractor.run must return a dict with key 'tracks'.")
    if "C_proto" in face_data and face_data["C_proto"]:
        C_proto = face_data["C_proto"]
    else:
        # compute mean per char_id across the whole video
        acc = {}
        for tr in face_data["tracks"]:
            E = np.stack([np.asarray(e, dtype=np.float32).reshape(-1) for e in tr["embeddings"]], axis=0)
            acc.setdefault(tr["char_id"], []).append(E.mean(axis=0))
        C_proto = {cid: l2norm(np.mean(np.stack(vecs, axis=0), axis=0)) for cid, vecs in acc.items()}

    # compute anchors that will be used for cluster->face assignment
    print('[DEBUG] - Generating anchors')
    S_anchors = build_anchor_embedding_set(
        run_output = face_data,
        S_prototypes = S_proto,
        max_crops_per_speaker = max_anchors_per_speaker,
        match_threshold = 0.60)

    # 3) Speech embeddings + per-utterance audio metrics (from extractor)
    speech_data = extractors.speech_extractor.run(video_path, transcripts=transcripts)
    if "windows" not in speech_data:
        raise KeyError("speech_extractor.run must return key 'windows'.")
    if "utterance_audio_feats" not in speech_data:
        raise KeyError("speech_extractor.run must return key 'utterance_audio_feats' keyed by utterance index.")
    speech_windows = speech_data["windows"]
    utter_audio = speech_data["utterance_audio_feats"]

    # sanity check
    assert len(speech_windows) == len(transcripts)
    assert len(utter_audio) == len(transcripts)

    # 4) Map C -> S (nearest neighbor)
    ## this means that each prototype found in faces is mapped to a facecrop from the provided set.
    C_to_S = map_C_to_S(C_proto, S_proto, tau_map=tau_map)

    # 5) Build the feature dictionary with elements (including both true speaker features (GT) + non-speaking detected faces (decoys))
    elements = build_elements(
        transcripts=transcripts,
        face_tracks=face_data["tracks"],
        C_to_S=C_to_S,
        speech_windows=speech_windows,
        utterance_audio_feats=utter_audio,
        fps=fps,
        face_pooling_method=face_pooling_method,
        speech_pooling_method=speech_pooling_method,
    )

    # 6) Inference elements (no GT split — all visible faces pooled per utterance)
    inference_elements = build_inference_elements(
        transcripts=transcripts,
        face_tracks=face_data["tracks"],
        speech_windows=speech_windows,
        utterance_audio_feats=utter_audio,
        fps=fps,
        face_pooling_method=face_pooling_method,
    )

    # 7) Pairs (video-level, j>i)
    pairs = build_pairs(elements) ## build the pairs used for contrastive learning. only positive pairs

    pack = {
        "elements": elements,
        "inference_elements": inference_elements,
        "pairs": pairs,
        "prototypes": {"S_proto": S_proto, "C_proto": C_proto},
        "mappings": {"C_to_S": C_to_S},
        "caches": {"speech_windows": speech_windows, "face_tracks": face_data["tracks"]},
        "meta": {"video_path": video_path, "fps": fps, "tau_map": tau_map,
                 "face_pooling_method": face_pooling_method, "speech_pooling_method": speech_pooling_method},
        'speaker_anchors': S_anchors,
    }
    
    return pack

def build_utterance_inference_pack(
    video_path,
    transcripts,
    facecrop_dir,
    extractors,
    fps=3.0,
    tau_map=0.40,
    max_anchors_per_speaker=15,
    face_pooling_method="mean",
    speech_pooling_method="overlap_weighted_mean",
    save_crops=False,
):
    """
    Extracts features for inference/evaluation (no GT labels used in face mapping or element construction).

    We have to instance the feature extractors outside and provide here. specifically:
      - insightface_extractor: #extracts face embeddings from speaker IDs (S) from provided facerops.
      - face_tracks_extractor with .run(video_path) -> {'tracks': [...], 'C_proto': {...}(optional)}: extracts the facetracks detected in the video.
      - speech_extractor with .run(video_path, utterances=transcripts) -> {
            'windows': [...],
            'utterance_audio_feats': {index: {...}}
        }
    """
    # 0) Check that transcripts hae all the keys
    assert len(transcripts)>0
    trx_keys = list(transcripts[0].keys())
    if "index" not in trx_keys:
        raise Exception("'index' key should be provided in transcripts")
    elif "start" not in trx_keys or "end" not in trx_keys :
        raise Exception("'start'/'end' keys should be provided in transcripts")
    
    # 1) Input speaker face prototypes - extracts the embeddigs from the facecrops
    S_proto = build_S_prototypes(facecrop_dir, extractors.insightface_extractor)

    # 2) Face tracks & character prototypes
    face_data = extractors.face_tracks_extractor.run(
        video_path,
        save_crops = save_crops
        )
    
    if "tracks" not in face_data:
        raise KeyError("face_tracks_extractor.run must return a dict with key 'tracks'.")
    if "C_proto" in face_data and face_data["C_proto"]:
        C_proto = face_data["C_proto"]
    else:
        # compute mean per char_id across the whole video
        acc = {}
        for tr in face_data["tracks"]:
            E = np.stack([np.asarray(e, dtype=np.float32).reshape(-1) for e in tr["embeddings"]], axis=0)
            acc.setdefault(tr["char_id"], []).append(E.mean(axis=0))
        C_proto = {cid: l2norm(np.mean(np.stack(vecs, axis=0), axis=0)) for cid, vecs in acc.items()}

    # compute anchors that will be used for cluster->face assignment
    # this basically selects a clearer face
    print('[DEBUG] - Generating anchors')
    S_anchors = build_anchor_embedding_set(
        run_output = face_data,
        S_prototypes = S_proto,
        max_crops_per_speaker = max_anchors_per_speaker,
        match_threshold = 0.60)

    # 3) Speech embeddings + per-utterance audio metrics (from extractor)
    speech_data = extractors.speech_extractor.run(video_path, transcripts=transcripts)
    if "windows" not in speech_data:
        raise KeyError("speech_extractor.run must return key 'windows'.")
    if "utterance_audio_feats" not in speech_data:
        raise KeyError("speech_extractor.run must return key 'utterance_audio_feats' keyed by utterance index.")
    speech_windows = speech_data["windows"]
    utter_audio = speech_data["utterance_audio_feats"]

    # sanity check
    assert len(speech_windows) == len(transcripts)
    assert len(utter_audio) == len(transcripts)

    # 4) Map C -> S (nearest neighbor)
    ## this means that each prototype found in faces is mapped to a facecrop from the provided set.
    C_to_S = map_C_to_S(C_proto, S_proto, tau_map=tau_map)

    # Inference elements (no GT split — all visible faces pooled per utterance)
    inference_elements = build_inference_elements(
        transcripts=transcripts,
        face_tracks=face_data["tracks"],
        speech_windows=speech_windows,
        utterance_audio_feats=utter_audio,
        fps=fps,
        face_pooling_method=face_pooling_method,
    )

    pack = {
        "inference_elements": inference_elements,
        "prototypes": {"S_proto": S_proto, "C_proto": C_proto},
        "mappings": {"C_to_S": C_to_S},
        "caches": {"speech_windows": speech_windows, "face_tracks": face_data["tracks"]},
        "meta": {"video_path": video_path, "fps": fps, "tau_map": tau_map,
                 "face_pooling_method": face_pooling_method, "speech_pooling_method": speech_pooling_method},
        'speaker_anchors': S_anchors,
    }
    
    return pack
