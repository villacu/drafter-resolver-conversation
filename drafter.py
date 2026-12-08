'''
Drafter
Script to predict utterance roles through embedding merging & cluster-to-face assignment.
'''

from utils.merging_utils import *
from utils.merging_utils import _build_pred_transcript
import argparse
from pathlib import Path

DEFAULT_CKPT_PATH = "checkpoint/model_final.pt"

def assign_clusters_confidence_weighted(labels, pack, batch):
    """
    Assign each cluster to a speaker via confidence-weighted face-anchor voting.

    For each utterance i in cluster c:
        weight = max_s cos_sim(face_emb[i], anchor[s])  (its face-anchor confidence)
        weighted_vote[c][s] += weight * cos_sim(face_emb[i], anchor[s])

    The speaker with highest total weighted score wins the cluster.
    """
    speakers = []
    anchor_vecs = []
    for spk, embs in pack['speaker_anchors'].items():
        if embs:
            m = np.mean(np.stack(embs), axis=0)
            m = m / (np.linalg.norm(m) + 1e-12)
            speakers.append(spk)
            anchor_vecs.append(m)

    if not speakers:
        raise ValueError("No speaker anchors found in pack.")

    face_anchors = np.stack(anchor_vecs)  # (S, D_face)
    face_emb = batch["face_emb"]           # (B, D_face)

    sim = face_emb @ face_anchors.T  # (B, S_count)
    conf = np.max(sim, axis=1)       # (B,)

    labels = np.asarray(labels)
    cluster_to_spk = {}

    for c in np.unique(labels):
        rows = np.where(labels == c)[0]
        if len(rows) == 0:
            cluster_to_spk[int(c)] = "UNK"
            continue

        weights = conf[rows]
        sims_cluster = sim[rows]
        weighted_scores = (weights[:, None] * sims_cluster).sum(axis=0)

        best_spk_idx = int(np.argmax(weighted_scores))
        cluster_to_spk[int(c)] = normalize_spk(speakers[best_spk_idx])

    pred_S = np.array([cluster_to_spk[int(l)] for l in labels], dtype=object)
    return pred_S


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate features for a slice of the dataset."
    )
    parser.add_argument(
        "--features_path",
        type=str,
        default=None,
        help="Path to extracted inference feature pack (output of generate_features_video.py)",
    )

    parser.add_argument(
        "--transcripts_path",
        type=str,
        default=None,
        help="Path to generated timestamped transcripts (output of transcribe_video.py)",
    )

    parser.add_argument(
        "--output_path",
        type=str,
        default='output',
        help="Path for saving annotated transcripts",
    )

    parser.add_argument(
        "--ckpt_path",
        type=str,
        default=DEFAULT_CKPT_PATH,
        help="Path to the fusion model checkpoint",
    )

    return parser.parse_args()


def main():

    args = parse_args()

    features_path = Path(args.features_path)
    transcripts_path = Path(args.transcripts_path)

    # extracts clip name -- the name of the folder where features are located
    name = features_path.parent.stem

    # pack, tx = load_pack_tx(feature_root, dataset_root, cid)
    pack, tx = load_pack_tx_and_feats(features_path, transcripts_path)
    print('Loaded transcripts and features')

    # basically get the features from the training pack
    batch = build_eval_batch_from_inference_elements(pack, tx)

    B = int(batch["speech_emb"].shape[0])
    if B == 0:
        if VERBOSE:
            raise Exception("  (no utterances after alignment)")

    # Affinity matrices for face embedings and speech embeddings; these are used for the self-tuning step to generate proposals
    D_speech = pairwise_cosine_distance(batch["speech_emb"])
    D_face   = pairwise_cosine_distance(batch["face_emb"])

    # Affinity matrix for fused embeddings; this is the third view in the self-tuning step & also used for scoring proposals
    print(f"Loading fusion model from {args.ckpt_path}")
    model = load_fusion_model(args.ckpt_path, batch)
    model.eval()

    X_fused = compute_fused_embeddings(model, batch)
    D_fused = pairwise_cosine_distance(X_fused)

    D_list = [
        D_speech,
        D_face,
        D_fused,
    ]

    S_proto_cnt = len(list(pack.get('prototypes', {}).get('S_proto', {}).keys()))
    k_min = max(2, int(S_proto_cnt))
    k_range = [k_min, 2*k_min] # we sweep a larger range of number of clusters since we can assign many-to-one face

    # self-tuning step
    proposals = sweep_k_laplacian_sum(
        D_list=D_list,
        k_range=k_range,
    )

    prop_eval = []
    all_prop_scores = []

    # now we have a set of proposals with different clusterings; we need to assign them to speakers and rank them by silhouette score on fused features
    for p in proposals:
        labels = p["labels"]
        # confidence-weighted assignment instead of majority vote
        pred_S = assign_clusters_confidence_weighted(labels, pack, batch)
        # score by silhouette on fused embeddings
        try:
            sil_speech = float(silhouette_score(X_fused, labels, metric='cosine'))
        except Exception:
            sil_speech = -1.0
        prop_eval.append({"pred_S": list(map(str, pred_S)), "labels": labels, "score": sil_speech, **{k: v for k, v in p.items() if k != "score"}})
        all_prop_scores.append(sil_speech)

    # keep best silhouette score    
    prop_eval_sorted_by_score = sorted(prop_eval, key=lambda x: x["score"], reverse=True)
    top1 = prop_eval_sorted_by_score[0]
    # reconstruct transcript with assigned speakers
    top1_preds = _build_pred_transcript(tx, batch, top1["pred_S"])

    # save preds trx as json - create dir if not exists
    output_path = Path(args.output_path) / f"{name}/{name}_drafted_transcripts.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(top1_preds, open(output_path, 'w'), indent=2)
    print(f"Drafted transcript saved to {output_path}")



if __name__ == '__main__':
    main()
