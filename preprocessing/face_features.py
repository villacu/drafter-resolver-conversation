'''
All of the needed functions for face embedding extraction or deteciton.
Based on insightface. 
(https://github.com/deepinsight/insightface)
'''

import os
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# ---------- Utilities ----------

def l2norm(v, eps=1e-8):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)

def clamp_bbox(x1, y1, x2, y2, w, h, pad=0):
    x1 = max(0, int(x1) - pad)
    y1 = max(0, int(y1) - pad)
    x2 = min(w, int(x2) + pad)
    y2 = min(h, int(y2) + pad)
    return x1, y1, x2, y2

def connected_components_labels(embs, sim_thresh):
    """
    Graph connectivity on cosine >= sim_thresh. Returns 0..C-1 labels.
    O(N^2) in time and memory – accurate but can be heavy for very long videos.
    """
    if embs.shape[0] == 0:
        return np.empty((0,), dtype=int)
    # cosine sim because embeddings are normalized
    S = embs @ embs.T
    np.fill_diagonal(S, 1.0)
    adj = (S >= sim_thresh).astype(np.uint8)
    N = adj.shape[0]
    visited = np.zeros(N, dtype=bool)
    labels = -np.ones(N, dtype=int)
    cid = 0
    for i in range(N):
        if not visited[i]:
            stack = [i]
            visited[i] = True
            labels[i] = cid
            while stack:
                u = stack.pop()
                nbrs = np.where(adj[u] == 1)[0]
                for v in nbrs:
                    if not visited[v]:
                        visited[v] = True
                        labels[v] = cid
                        stack.append(v)
            cid += 1
    return labels

def greedy_online_labels(embs, sim_thresh):
    """
    Memory-light O(N*K) fallback: maintain centroids; assign to the nearest centroid
    if cosine >= sim_thresh, else make a new cluster. Centroids updated online.
    """
    if embs.shape[0] == 0:
        return np.empty((0,), dtype=int)
    C = []            # centroids
    counts = []       # points per cluster
    labels = np.empty((embs.shape[0],), dtype=int)
    for i, e in enumerate(embs):
        if len(C) == 0:
            C.append(e.copy())
            counts.append(1)
            labels[i] = 0
            continue
        sims = np.dot(np.stack(C, axis=0), e)
        j = int(np.argmax(sims))
        if sims[j] >= sim_thresh:
            # update centroid incrementally
            cj = C[j]
            nj = counts[j]
            C[j] = l2norm((cj * nj + e) / (nj + 1))
            counts[j] = nj + 1
            labels[i] = j
        else:
            C.append(e.copy())
            counts.append(1)
            labels[i] = len(C) - 1
    # Reindex to 0..K-1 (already is)
    return labels

def merge_consecutive_times(times, max_gap):
    """
    Merge sorted scalar times into [start,end] intervals when gaps <= max_gap.
    """
    if not times:
        return []
    times = sorted(times)
    intervals = []
    start = times[0]
    prev = times[0]
    for t in times[1:]:
        if t - prev <= max_gap:
            prev = t
        else:
            intervals.append([start, prev])
            start = t
            prev = t
    intervals.append([start, prev])
    return intervals

# ---------- Extractor ----------

class InsightFaceExtractor:
    """
    Face detector+recognizer using insightface.app.FaceAnalysis.

    Outputs everything needed for downstream coverage and confidence:
    - per-detection: time_sec, frame_idx, bbox, det_score, embedding, (optional) crop_path
    - per-character cluster: centroid embedding, cohesion stats, separation margin,
      temporal presence intervals, representative crop.
    """
    def __init__(self,
                 det_size=640,
                 sample_fps=3.0,
                 min_face_px=30,
                 crop_pad=8,
                 jpeg_quality=90,
                 cluster_sim_thresh=0.35,
                 min_detections_per_char=3,
                 clustering_mode="auto"  # "cc" | "greedy" | "auto"
                 ):
        self.det_size = det_size
        self.sample_fps = float(sample_fps)
        self.min_face_px = int(min_face_px)
        self.crop_pad = int(crop_pad)
        self.jpeg_quality = int(jpeg_quality)
        self.cluster_sim_thresh = float(cluster_sim_thresh)
        self.min_detections_per_char = int(min_detections_per_char)
        self.clustering_mode = clustering_mode

        print(f"Sample FPS: {self.sample_fps}")

        from insightface.app import FaceAnalysis
        # Try to pick the best onnxruntime provider available
        providers = []
        try:
            import onnxruntime as ort
            av = ort.get_available_providers()
            if "CUDAExecutionProvider" in av:
                providers.append("CUDAExecutionProvider")
        except Exception:
            pass
        providers.append("CPUExecutionProvider")
        self.app = FaceAnalysis(name="buffalo_l", providers=providers)
        # ctx_id is ignored for ORT providers; safe across CPU/GPU
        self.app.prepare(ctx_id=0, det_size=(self.det_size, self.det_size))

    def _should_process(self, frame_idx, every_n):
        # to ignore some frames
        return (frame_idx % every_n) == 0

    def process_video(self,
                      video_path,
                      out_dir,
                      save_crops=True,
                      keep_representative_only=False,
                      max_crops_per_char=None,
                      greedy_switch_N=10000,
                      presence_merge_gap_sec=None
                      ):
        """
        Args
        ----
        video_path: path to input video
        out_dir: directory where results (json + crops/) go
        save_crops: save per-detection crops
        keep_representative_only: if True, keep just 'representative.jpg' per character folder
        max_crops_per_char: optional cap on saved crops per character (ignored if keep_representative_only=True)
        greedy_switch_N: if number of detections exceeds this, switch to greedy clustering
        presence_merge_gap_sec: max gap to merge consecutive presence times into [start,end] intervals.
                                default: 1.5 * (1 / effective_fps)

        Returns
        -------
        results: dict (json-serializable)
        timestamps: np.ndarray shape [N] (per-detection time_sec aligned with detections)
        embeddings: np.ndarray shape [N, D] (per-detection normalized embeddings)
        """
        video_path = Path(video_path)
        out_dir = Path(out_dir)
        crops_root = out_dir / "crops"
        tmp_dir = crops_root / "_tmp"
        if save_crops:
            tmp_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        # choose sampling step
        if not actual_fps or actual_fps <= 0:
            actual_fps = self.sample_fps  # fallback to target fps
        step = max(1, int(round(actual_fps / max(self.sample_fps, 1e-6))))
        effective_fps = actual_fps / step
        if presence_merge_gap_sec is None:
            presence_merge_gap_sec = 1.5 * (1.0 / max(effective_fps, 1e-6))

        detections = []
        embeddings = []

        frame_idx = 0
        processed_frames = 0

        pbar = tqdm(total=total_frames, desc=f"Faces @ {video_path.name}", unit="fr")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if self._should_process(frame_idx, step):
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                faces = self.app.get(rgb)

                for fi, f in enumerate(faces):
                    bbox = getattr(f, "bbox", None)
                    if bbox is None and isinstance(f, dict):
                        bbox = f.get("bbox", None)
                    if bbox is None:
                        continue
                    x1, y1, x2, y2 = map(int, bbox)
                    bw, bh = x2 - x1, y2 - y1
                    if bw < self.min_face_px or bh < self.min_face_px:
                        continue

                    emb = getattr(f, "normed_embedding", None)
                    if emb is None:
                        emb = getattr(f, "embedding", None)
                        if emb is None and isinstance(f, dict):
                            emb = f.get("embedding", None)
                    if emb is None:
                        continue
                    emb = np.asarray(emb, dtype=np.float32)

                    # l2 norm on embeddings
                    emb = l2norm(emb)

                    det_score = getattr(f, "det_score", None)
                    if det_score is None and isinstance(f, dict):
                        det_score = f.get("det_score", None)
                    if det_score is not None:
                        det_score = float(det_score)

                    cx1, cy1, cx2, cy2 = clamp_bbox(x1, y1, x2, y2, w, h, pad=self.crop_pad)
                    crop_rel = None
                    if save_crops:
                        crop = frame[cy1:cy2, cx1:cx2]
                        crop_name = f"f{frame_idx:07d}_i{fi:02d}.jpg"
                        crop_path = tmp_dir / crop_name
                        cv2.imwrite(str(crop_path),
                                    crop,
                                    [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                        crop_rel = str(crop_path.relative_to(out_dir))

                    time_sec = frame_idx / actual_fps
                    detections.append({
                        "frame_idx": frame_idx,
                        "time_sec": round(float(time_sec), 6),
                        "bbox": [int(cx1), int(cy1), int(cx2), int(cy2)],
                        "det_score": det_score,
                        "tmp_crop_path": crop_rel,  # temp; rewritten after clustering
                    })
                    embeddings.append(emb)

                processed_frames += 1

            frame_idx += 1
            pbar.update(1)
        pbar.close()
        cap.release()

        # nothing detected
        if len(embeddings) == 0:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            empty = {
                "video_path": str(video_path),
                "video_meta": {
                    "width": width,
                    "height": height,
                    "actual_fps": actual_fps,
                    "sample_step": step,
                    "effective_fps": effective_fps,
                    "total_frames": total_frames,
                    "processed_frames": processed_frames,
                },
                "n_detections": 0,
                "n_clusters": 0,
                "characters": [],
                "detections": [],
                "pairwise_similarity": [],
                "cluster_sim_thresh": self.cluster_sim_thresh,
                "min_detections_per_char": self.min_detections_per_char,
            }
            return empty, np.empty((0,), dtype=np.float32), np.empty((0, 512), dtype=np.float32)

        # stack
        E = l2norm(np.stack(embeddings, axis=0).astype(np.float32))
        times = np.array([d["time_sec"] for d in detections], dtype=np.float32)

        # choose clustering routine
        mode = self.clustering_mode
        if mode == "auto":
            mode = "cc" if E.shape[0] <= greedy_switch_N else "greedy"
        if mode == "cc":
            labels = connected_components_labels(E, sim_thresh=self.cluster_sim_thresh)
        elif mode == "greedy":
            labels = greedy_online_labels(E, sim_thresh=self.cluster_sim_thresh)
        else:
            raise ValueError("clustering_mode must be one of {'auto','cc','greedy'}")

        # prune tiny clusters
        K_raw = int(labels.max()) + 1
        keep = []
        for k in range(K_raw):
            idxs = np.where(labels == k)[0]
            if idxs.size >= self.min_detections_per_char:
                keep.append(k)
        if len(keep) == 0:
            # nothing passes the min_detections filter; keep the largest cluster to avoid empty output
            largest = int(np.bincount(labels).argmax())
            keep = [largest]

        remap = {k: i for i, k in enumerate(keep)}
        keep_mask = np.array([lab in remap for lab in labels], dtype=bool)
        labels_kept = np.array([remap[lab] if lab in remap else -1 for lab in labels], dtype=int)

        # materialize kept detections (and move crops)
        kept_detections = []
        kept_embeddings = []
        kept_times = []
        K = len(keep)

        if save_crops:
            # ensure char folders
            for new_k in range(K):
                (crops_root / f"char_{new_k:02d}").mkdir(parents=True, exist_ok=True)

        # useful accumulators
        per_char_indices = [[] for _ in range(K)]
        for i, d in enumerate(detections):
            new_k = labels_kept[i]
            if new_k == -1:
                continue
            kept_times.append(times[i])
            kept_embeddings.append(E[i])
            # move or rewrite crop path
            crop_rel = d.get("tmp_crop_path", None)
            crop_out_rel = None
            if save_crops and crop_rel is not None:
                src = out_dir / crop_rel
                dst = crops_root / f"char_{new_k:02d}" / Path(crop_rel).name
                try:
                    shutil.move(str(src), str(dst))
                    crop_out_rel = str(dst.relative_to(out_dir))
                except Exception:
                    crop_out_rel = None
            kept = {
                "char_id": f"char_{new_k:02d}",
                "frame_idx": d["frame_idx"],
                "time_sec": d["time_sec"],
                "bbox": d["bbox"],
                "det_score": d["det_score"],
                "crop_path": crop_out_rel,
                "assign_sim": None  # filled after centroid computation
            }
            kept_detections.append(kept)
            per_char_indices[new_k].append(len(kept_detections) - 1)

        # remove tmp dir if any remains
        if (crops_root / "_tmp").exists():
            shutil.rmtree(crops_root / "_tmp", ignore_errors=True)

        kept_times = np.array(kept_times, dtype=np.float32)
        kept_embeddings = np.stack(kept_embeddings, axis=0) if kept_embeddings else np.empty((0, E.shape[1]), dtype=np.float32)

        # build prototypes & stats
        characters = []
        centroids = []
        for new_k in range(K):
            idxs = per_char_indices[new_k]
            if len(idxs) == 0:
                # shouldn't happen after pruning
                continue
            emb_mat = np.stack([kept_embeddings[i] for i in idxs], axis=0)
            centroid = l2norm(emb_mat.mean(axis=0))
            centroids.append(centroid)

        C = np.stack(centroids, axis=0) if centroids else np.empty((0, kept_embeddings.shape[1]))
        # per-detection assignment similarity to its centroid
        for new_k in range(K):
            idxs = per_char_indices[new_k]
            if not idxs:
                continue
            centroid = C[new_k]
            sims = np.dot(np.stack([kept_embeddings[i] for i in idxs], axis=0), centroid)
            for j_local, det_idx in enumerate(idxs):
                kept_detections[det_idx]["assign_sim"] = float(sims[j_local])

        # per-cluster cohesion & margins
        pairwise = []
        # precompute centroid sim matrix
        if K > 0:
            C_sim = C @ C.T
            np.fill_diagonal(C_sim, -np.inf)

        for new_k in range(K):
            idxs = per_char_indices[new_k]
            emb_mat = np.stack([kept_embeddings[i] for i in idxs], axis=0)
            centroid = C[new_k]
            sims_to_centroid = emb_mat @ centroid
            cohesion_mean = float(np.mean(sims_to_centroid))
            cohesion_std = float(np.std(sims_to_centroid))
            # det_score summary
            det_scores = [kept_detections[i]["det_score"] for i in idxs if kept_detections[i]["det_score"] is not None]
            det_mean = float(np.mean(det_scores)) if det_scores else None
            det_median = float(np.median(det_scores)) if det_scores else None

            # cluster separation: margin to nearest other centroid
            if K > 1:
                max_other = float(np.max(C_sim[new_k]))
                margin = float(np.dot(centroid, centroid) - max_other)  # 1 - nearest_other if normalized
                nearest_j = int(np.argmax(C_sim[new_k]))
            else:
                max_other, margin, nearest_j = None, None, None

            # representative: medoid (closest to centroid)
            rep_local = int(np.argmax(sims_to_centroid))
            rep_det_idx = idxs[rep_local]
            rep_crop = kept_detections[rep_det_idx].get("crop_path", None)
            rep_path = None
            if rep_crop is not None:
                rep_dir = crops_root / f"char_{new_k:02d}"
                rep_path = rep_dir / "representative.jpg"
                try:
                    # copy (not move) so original stays if we keep all crops
                    shutil.copyfile(out_dir / rep_crop, rep_path)
                except Exception:
                    rep_path = None

            # temporal presence intervals (merged)
            times_k = [kept_detections[i]["time_sec"] for i in idxs]
            intervals = merge_consecutive_times(times_k, max_gap=presence_merge_gap_sec)

            # throttle crops per char if requested and we kept all crops
            if (not keep_representative_only) and (max_crops_per_char is not None) and (rep_crop is not None):
                folder = crops_root / f"char_{new_k:02d}"
                files = sorted([p for p in folder.iterdir() if p.is_file() and p.name.endswith(".jpg")])
                if len(files) > max_crops_per_char:
                    # keep representative + first N-1 others by time
                    keep_set = set([rep_path]) if rep_path is not None else set()
                    for p in files:
                        if len(keep_set) >= max_crops_per_char:
                            if p != rep_path:
                                try:
                                    p.unlink()
                                except Exception:
                                    pass
                        else:
                            keep_set.add(p)

            characters.append({
                "id": f"char_{new_k:02d}",
                "n_detections": len(idxs),
                "centroid_embedding": C[new_k].tolist(),
                "cohesion_mean": round(cohesion_mean, 4),
                "cohesion_std": round(cohesion_std, 4),
                "avg_det_score": det_mean,
                "median_det_score": det_median,
                "nearest_centroid_sim": max_other,
                "centroid_margin_to_next": margin,  # larger is better
                "nearest_centroid_id": (f"char_{nearest_j:02d}" if nearest_j is not None else None),
                "presence_intervals_sec": intervals,
                "representative_crop": (str(rep_path.relative_to(out_dir)) if rep_path is not None else None),
            })

        # optional: keep only representative.jpg per char
        if save_crops and keep_representative_only:
            for c in characters:
                rep_rel = c.get("representative_crop", None)
                if rep_rel is None:
                    continue
                rep_abs = out_dir / rep_rel
                folder = rep_abs.parent
                for p in folder.iterdir():
                    if p.is_file() and p.name != "representative.jpg":
                        try:
                            p.unlink()
                        except Exception:
                            pass
                # also rewrite detection crop paths to representative
                for d in kept_detections:
                    if d["char_id"] == c["id"]:
                        d["crop_path"] = str(rep_abs.relative_to(out_dir))

        # pairwise centroid similarities (diagnostics)
        for i in range(K):
            for j in range(i + 1, K):
                sim = float(np.dot(C[i], C[j]))
                pairwise.append({
                    "char_i": f"char_{i:02d}",
                    "char_j": f"char_{j:02d}",
                    "cosine_similarity": round(sim, 4),
                })

        # build final result
        # (assign_sim: similarity of each detection to its centroid – a good per-det confidence)
        results = {
            "video_path": str(video_path),
            "video_meta": {
                "width": width,
                "height": height,
                "actual_fps": actual_fps,
                "sample_step": step,
                "effective_fps": effective_fps,
                "total_frames": total_frames,
                "processed_frames": processed_frames,
            },
            "cluster_sim_thresh": self.cluster_sim_thresh,
            "min_detections_per_char": self.min_detections_per_char,
            "clustering_mode": mode,
            "n_detections": int(len(kept_detections)),
            "n_clusters": int(K),
            "characters": characters,
            "detections": kept_detections,
            "pairwise_similarity": pairwise,
        }

        return results, kept_times, kept_embeddings

    def run(self, video_path, save_crops=False):
        """
        Returns the compact structure expected by pooling_pipeline_v2:
        {
            "tracks": [
            {
                "char_id": str,            # e.g., "char_00"
                "track_id": str,           # unique per character; here == char_id
                "timestamps": List[float], # seconds, sorted
                "embeddings": List[np.ndarray],  # L2-normalized face embeddings aligned with timestamps
                "det_conf": List[Optional[float]],  # detector scores (per detection) if available
                "bbox_area": List[Optional[float]], # normalized bbox area per detection in [0,1]
                # (optional keys like 'pose_dev', 'sharpness' can be added later if you compute them)
            },
            ...
            ],
            "C_proto": { "char_00": np.ndarray, ... }  # centroid embeddings (L2-normalized)
        }
        """
        from pathlib import Path
        video_path = Path(video_path)

        # Use a deterministic, local output dir (no disk bloat: we skip saving crops)
        out_dir = video_path.parent / f"{video_path.stem}_faces"

        results, kept_times, kept_embeddings = self.process_video(
            str(video_path),
            str(out_dir),
            save_crops=save_crops,                # keep lightweight; crops not needed downstream
            keep_representative_only=False,  # irrelevant since save_crops=False
        )

        # Build C_proto directly from the character centroids
        C_proto = {}
        for c in results.get("characters", []):
            cid = c["id"]                          # e.g., "char_00"
            centroid = np.asarray(c["centroid_embedding"], dtype=np.float32)
            C_proto[cid] = l2norm(centroid)

        # Group detections by character to form one "track" per character over the whole video
        W = results["video_meta"].get("width", None)
        H = results["video_meta"].get("height", None)
        area_denom = float(W * H) if (W and H) else None

        per_char = {}
        dets = results.get("detections", [])
        # kept_embeddings is index-aligned with detections
        for idx, d in enumerate(dets):
            cid = d["char_id"]  # "char_XX"
            entry = per_char.setdefault(
                cid,
                {
                    "char_id": cid,
                    "track_id": cid,         # one global track per character
                    "timestamps": [],
                    "embeddings": [],
                    "det_conf": [],
                    "bbox_area": [],
                },
            )
            # time & embed
            entry["timestamps"].append(float(d["time_sec"]))
            entry["embeddings"].append(kept_embeddings[idx].astype(np.float32))

            # detection confidence (if available)
            det_score = d.get("det_score", None)
            entry["det_conf"].append(None if det_score is None else float(det_score))

            # normalized bbox area (if width/height known)
            if area_denom:
                x1, y1, x2, y2 = d["bbox"]
                a = max(0, x2 - x1) * max(0, y2 - y1) / area_denom
                entry["bbox_area"].append(float(a))
            else:
                entry["bbox_area"].append(None)

        # Sort each track by time to guarantee monotonic timestamps
        for tr in per_char.values():
            order = np.argsort(tr["timestamps"])
            tr["timestamps"] = [tr["timestamps"][i] for i in order]
            tr["embeddings"] = [tr["embeddings"][i] for i in order]
            tr["det_conf"]   = [tr["det_conf"][i]   for i in order]
            tr["bbox_area"]  = [tr["bbox_area"][i]  for i in order]

        tracks = list(per_char.values())

        return {"tracks": tracks, "C_proto": C_proto}


# ---------- Convenience factory ----------

def get_face_extractor_pipeline(
    det_size=640,
    sample_fps=3.0,
    min_face_px=30,
    crop_pad=8,
    cluster_sim_thresh=0.45,
    min_detections_per_char=3,
    clustering_mode="auto",
):
    """
    Returns a configured face extractor. Keep the interface minimal to reduce
    downstream compatibility issues.
    """
    return InsightFaceExtractor(
        det_size=det_size,
        sample_fps=sample_fps,
        min_face_px=min_face_px,
        crop_pad=crop_pad,
        cluster_sim_thresh=cluster_sim_thresh,
        min_detections_per_char=min_detections_per_char,
        clustering_mode=clustering_mode,
    )
