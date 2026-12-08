# Drafter-Resolver for Conversation Structure Extraction

This repo tags a video transcript with speaker identities and addressees using the Drafter-Resolver framework from the paper **"Who Said What to Whom? Recovering Conversation Structure in Videos via Audiovisual and Language Grounding"**.

## Setup

The pipeline uses two conda environments because WhisperX/feature extraction and
vLLM require incompatible PyTorch stacks:

```bash
scripts/install_pipeline_envs.sh
```

- `speaker_roles_preproc`: transcription (WhisperX), feature extraction (InsightFace + TitaNet), Drafter, bbox video rendering, visualization, and API Resolver clients (`vllm` and `gemini`).
- `speaker_roles_vllm`: local `vllm serve` server (only needed when using `--backend vllm`).

## Run The Example

The Resolver supports two API backends:
1. **Local vLLM (`--backend vllm`, default)**: serves `Qwen/Qwen3.5-27B` locally via an OpenAI-compatible endpoint.
2. **Gemini Developer API (`--backend gemini`)**: uses Gemini 3 Flash (`gemini-3-flash-preview`, $\text{Resolver}_{\text{CSS}}$ in the paper) via the `google-genai` SDK with windowed inference — no local 80GB GPU required for the Resolver.

### Option 1: Local vLLM Resolver (Qwen3.5-27B)

Start the vLLM resolver server in one terminal with the `speaker_roles_vllm` conda environment:

```bash
conda activate speaker_roles_vllm

vllm serve Qwen/Qwen3.5-27B --port 8002 \
  --allowed-local-media-path /path/to/your/cloned/repo \
  --tensor-parallel-size 1
```

In another terminal, activate `speaker_roles_preproc` and run the pipeline:

```bash
conda activate speaker_roles_preproc

python run_pipeline.py \
  --video_path assets/house_s02e19_seg02_clip_11/house_s02e19_seg02_clip_11.mp4 \
  --facecrop_path assets/house_s02e19_seg02_clip_11/face_crops
```

### Option 2: Gemini 3 Flash Resolver (Gemini API)

Create a `.env` file in the repository root with your Gemini Developer API key (see `.env.example`):

```bash
cp .env.example .env
# Edit .env and set GEMINI_API=<your_api_key>
```

Then run the pipeline in `speaker_roles_preproc` with `--backend gemini`:

```bash
conda activate speaker_roles_preproc

python run_pipeline.py \
  --video_path assets/house_s02e19_seg02_clip_11/house_s02e19_seg02_clip_11.mp4 \
  --facecrop_path assets/house_s02e19_seg02_clip_11/face_crops \
  --backend gemini
```

Gemini runs non-overlapping windowed inference (defaults: `--model gemini-3-flash-preview`, `--window_size 10`, `--time_pad 2.0`, `--thinking_level low`). You can also invoke the Resolver standalone on an already drafted clip:

```bash
python -m vlm_resolver_api \
  --backend gemini \
  --video_bbox_path output/house_s02e19_seg02_clip_11/house_s02e19_seg02_clip_11_bbox.mp4 \
  --drafter_output_path output/house_s02e19_seg02_clip_11/house_s02e19_seg02_clip_11_drafted_transcripts.json \
  --facecrop_path assets/house_s02e19_seg02_clip_11/face_crops
```

### Batch Processing, Visualization, and Drafter-Only Mode

Run all bundled samples from a JSON file (works with either `--backend vllm` or `--backend gemini`):

```bash
conda run -n speaker_roles_preproc python run_pipeline.py \
  --samples_json assets/samples_to_process.json
```

Optionally generate a visualization video showing speaker/addressee thumbnails and subtitles:

```bash
conda activate speaker_roles_preproc

python run_pipeline.py \
  --samples_json assets/samples_to_process.json \
  --generate_visualization
```

Or skip the Resolver and stop after the Drafter (much faster, but predictions are noisier and do not include addressee estimation):

```bash
python run_pipeline.py \
  --video_path assets/house_s02e19_seg02_clip_11/house_s02e19_seg02_clip_11.mp4 \
  --facecrop_path assets/house_s02e19_seg02_clip_11/face_crops \
  --skip-resolver
```

## Outputs

For a video named `<name>.mp4`, the main outputs are:

- `output/<name>_transcripts.json` — WhisperX transcription
- `output/<name>/pack_features.pickle` — extracted audiovisual feature pack
- `output/<name>/<name>_drafted_transcripts.json` — Drafter speaker predictions
- `output/<name>/<name>_bbox.mp4` — video with labeled face bounding boxes (used by the Resolver)
- `output_resolved/<name>/<name>_resolved_transcripts.json` — Drafter-Resolver speaker and addressee predictions
- `output/<name>/<name>_visualized.mp4` — video with subtitles and visualized roles (when `--generate_visualization` is used)

## Hardware Requirements

- **Local vLLM Resolver (`--backend vllm`)**: requires a GPU with at least 80GB VRAM to serve the 27B-parameter `Qwen/Qwen3.5-27B` model.
- **Gemini API Resolver (`--backend gemini`)** or **Drafter-only (`--skip-resolver`)**: no 80GB GPU is needed; a standard GPU suffices for WhisperX, InsightFace, and TitaNet preprocessing.
