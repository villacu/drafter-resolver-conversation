#!/usr/bin/env python3
"""
Extract audiovisual feature packs (InsightFace face tracks/anchors + TitaNet speech embeddings)
for a single video given its transcript and reference speaker face crops.

Usage:
  python -m preprocessing.generate_features_video \
    --video_path assets/house_s02e19_seg02_clip_11/house_s02e19_seg02_clip_11.mp4 \
    --transcript_path output/house_s02e19_seg02_clip_11_transcripts.json \
    --facecrop_path assets/house_s02e19_seg02_clip_11/face_crops \
    --output_dir output
"""

from pathlib import Path
import os
import json
import pickle
import argparse
from tqdm.auto import tqdm

from preprocessing.speaker_features import get_audio_extractor_pipeline
from preprocessing.face_features import get_face_extractor_pipeline
from preprocessing.feature_extraction import build_utterance_inference_pack

FACETRACK_DETECTOR_SIZE = 640 # larger since it scans the whole video
FACECROPS_DETECTOR_SIZE = 96 # smaller due to facecrop size

def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract audiovisual features for a video clip."
    )
    parser.add_argument(
        "--video_path",
        type=str,
        default=None,
        help="Path to video",
    )
    parser.add_argument(
        "--transcript_path",
        type=str,
        default=None,
        help="Path to transcript",
    )
    parser.add_argument(
        "--facecrop_path",
        type=str,
        default=None,
        help="Path to directory of reference speaker face crops",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output",
        help="Directory where per-sample outputs will be stored.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=3.0,
        help="Frame sampling rate for face detection.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    class Extractors:
        def __init__(self):
            self.face_tracks_extractor = get_face_extractor_pipeline(
                det_size = FACETRACK_DETECTOR_SIZE,
                sample_fps = args.fps, 
                min_face_px = 30, 
                crop_pad = 8,
                cluster_sim_thresh = 0.40,
                )
            self.insightface_extractor = get_face_extractor_pipeline(
                det_size = FACECROPS_DETECTOR_SIZE) ## should be a smaller det since these are just facecrops
            self.speech_extractor      = get_audio_extractor_pipeline()

    extractors = Extractors()

    # name is the video name without extension, used for naming the output directory
    name = Path(args.video_path).stem.replace(' ', '_')

    # create output dir if not exists
    output_directory = Path(args.output_dir)
    os.makedirs(output_directory, exist_ok=True)

    # generate output dir if it doesnt exist
    print(f"Processing {args.video_path} with transcript {args.transcript_path}")
    sample_output_directory = output_directory / name
    os.makedirs(sample_output_directory, exist_ok=True)

    with open(args.transcript_path,'r') as f:
        transcripts = json.load(f)

    # generate a 'pack' with all the needed features
    pack = build_utterance_inference_pack(
        video_path = args.video_path, 
        transcripts = transcripts, 
        facecrop_dir = args.facecrop_path, 
        extractors = extractors,
        fps = args.fps,
        tau_map = 0.10,
        face_pooling_method = "mean",
        speech_pooling_method = "overlap_weighted_mean",
        save_crops = False
    )


    with open(sample_output_directory / "pack_features.pickle", "wb") as f:
        pickle.dump(pack, f, pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main()
